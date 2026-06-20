"""
Model loading utilities for ROCm-LLM-Forge.

Handles model discovery, conversion, and optimization
for AMD Instinct GPUs.
"""

import os
import json
import logging
from typing import Optional, Dict, Any, List
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class ModelInfo:
    """Information about a model."""
    name: str
    path: str
    model_type: str  # causal-lm, seq2seq, encoder-decoder
    num_params: int
    dtype: str
    architecture: str
    num_layers: int
    num_heads: int
    head_dim: int
    hidden_dim: int
    vocab_size: int
    max_seq_len: int
    supports_fp8: bool = True


class ModelLoader:
    """
    Model loader with ROCm optimization support.
    
    Features:
        - Automatic model detection and configuration
        - Weight conversion for optimal ROCm performance
        - Sharded loading for large models
        - SafeTensors support
    """
    
    # Known model configurations
    KNOWN_MODELS = {
        "meta-llama/Llama-3-8B-Instruct": {
            "num_params": 8_000_000_000,
            "num_layers": 32,
            "num_heads": 32,
            "head_dim": 128,
            "hidden_dim": 4096,
            "vocab_size": 128256,
            "max_seq_len": 8192,
        },
        "meta-llama/Llama-3-70B-Instruct": {
            "num_params": 70_000_000_000,
            "num_layers": 80,
            "num_heads": 64,
            "head_dim": 128,
            "hidden_dim": 8192,
            "vocab_size": 128256,
            "max_seq_len": 8192,
        },
        "meta-llama/Llama-3-405B-Instruct": {
            "num_params": 405_000_000_000,
            "num_layers": 126,
            "num_heads": 128,
            "head_dim": 128,
            "hidden_dim": 16384,
            "vocab_size": 128256,
            "max_seq_len": 8192,
        },
        "mistralai/Mixtral-8x7B-Instruct-v0.1": {
            "num_params": 46_700_000_000,
            "num_layers": 32,
            "num_heads": 32,
            "head_dim": 128,
            "hidden_dim": 4096,
            "vocab_size": 32000,
            "max_seq_len": 32768,
            "moe": True,
            "num_experts": 8,
            "num_experts_per_tok": 2,
        },
    }
    
    def __init__(self):
        self.loaded_models = {}
    
    def get_model_config(self, model_name: str) -> Optional[Dict]:
        """Get model configuration."""
        if model_name in self.KNOWN_MODELS:
            return self.KNOWN_MODELS[model_name]
        
        # Try to load from HuggingFace config
        try:
            from transformers import AutoConfig
            config = AutoConfig.from_pretrained(model_name)
            return {
                "num_params": sum(
                    p.numel() for p in config.hidden_size * config.num_hidden_layers * config.intermediate_size
                ) if hasattr(config, 'hidden_size') else 0,
                "num_layers": getattr(config, 'num_hidden_layers', 0),
                "num_heads": getattr(config, 'num_attention_heads', 0),
                "head_dim": getattr(config, 'hidden_size', 0) // getattr(config, 'num_attention_heads', 1),
                "hidden_dim": getattr(config, 'hidden_size', 0),
                "vocab_size": getattr(config, 'vocab_size', 0),
                "max_seq_len": getattr(config, 'max_position_embeddings', 4096),
            }
        except Exception as e:
            logger.warning(f"Could not load config for {model_name}: {e}")
            return None
    
    def estimate_memory(self, model_name: str, dtype: str = "fp16") -> Dict[str, float]:
        """Estimate GPU memory requirements."""
        config = self.get_model_config(model_name)
        if config is None:
            return {"error": "Could not determine model config"}
        
        bytes_per_param = {"fp16": 2, "fp32": 4, "fp8": 1, "int4": 0.5}
        bpp = bytes_per_param.get(dtype, 2)
        
        model_memory_gb = config["num_params"] * bpp / (1024**3)
        
        # KV-cache estimation
        kv_cache_per_token = (
            2 *  # K and V
            config["num_layers"] *
            config["num_heads"] *
            config["head_dim"] *
            bpp
        )
        
        return {
            "model_memory_gb": round(model_memory_gb, 2),
            "kv_cache_per_token_bytes": kv_cache_per_token,
            "kv_cache_4k_tokens_gb": round(kv_cache_per_token * 4096 / (1024**3), 2),
            "kv_cache_8k_tokens_gb": round(kv_cache_per_token * 8192 / (1024**3), 2),
            "total_4k_gb": round(model_memory_gb + kv_cache_per_token * 4096 / (1024**3), 2),
            "total_8k_gb": round(model_memory_gb + kv_cache_per_token * 8192 / (1024**3), 2),
            "fits_mi300x_192gb": model_memory_gb < 180,  # Leave room for KV-cache
        }
    
    def get_optimal_config(
        self,
        model_name: str,
        gpu_memory_gb: float = 192.0,
        target_batch_size: int = 32,
    ) -> Dict[str, Any]:
        """Recommend optimal inference configuration."""
        config = self.get_model_config(model_name)
        if config is None:
            return {"error": "Could not determine model config"}
        
        memory = self.estimate_memory(model_name)
        
        # Calculate max batch size
        kv_cache_per_token = memory.get("kv_cache_per_token_bytes", 0)
        available_memory = gpu_memory_gb * 1024**3 - memory["model_memory_gb"] * 1024**3
        
        max_batch = int(available_memory / (kv_cache_per_token * 4096))
        max_batch = min(max_batch, 256)  # Cap at reasonable limit
        
        return {
            "model": model_name,
            "recommended_batch_size": min(target_batch_size, max_batch),
            "max_batch_size": max_batch,
            "max_seq_len": min(config["max_seq_len"], 8192),
            "tensor_parallel_size": 1 if memory.get("fits_mi300x_192gb") else 2,
            "dtype": "fp16",
            "quantization": "fp8" if memory.get("fits_mi300x_192gb") else None,
        }
