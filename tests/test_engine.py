"""
Tests for ROCm-LLM-Forge engine.
"""

import pytest
from unittest.mock import MagicMock, patch


def test_inference_config_defaults():
    """Test default InferenceConfig values."""
    from rocm_llm_forge.engine import InferenceConfig
    
    config = InferenceConfig()
    assert config.model == "meta-llama/Llama-3-8B-Instruct"
    assert config.gpu_ids == [0]
    assert config.dtype == "fp16"
    assert config.max_model_len == 4096
    assert config.tensor_parallel_size == 1


def test_generation_request():
    """Test GenerationRequest dataclass."""
    from rocm_llm_forge.engine import GenerationRequest
    
    req = GenerationRequest(prompt="Hello", max_tokens=100)
    assert req.prompt == "Hello"
    assert req.max_tokens == 100
    assert req.temperature == 1.0


def test_generation_response():
    """Test GenerationResponse dataclass."""
    from rocm_llm_forge.engine import GenerationResponse
    
    resp = GenerationResponse(
        text="Hello world",
        prompt_tokens=5,
        completion_tokens=10,
        total_tokens=15,
    )
    assert resp.text == "Hello world"
    assert resp.total_tokens == 15
    assert resp.finish_reason == "stop"


def test_engine_creation():
    """Test ROCmLLMEngine creation."""
    from rocm_llm_forge.engine import ROCmLLMEngine, InferenceConfig
    
    config = InferenceConfig(model="test-model")
    engine = ROCmLLMEngine(config=config)
    
    assert engine.config.model == "test-model"
    assert not engine._initialized


def test_scheduler_creation():
    """Test scheduler initialization."""
    from rocm_llm_forge.scheduler import ContinuousBatchScheduler
    
    scheduler = ContinuousBatchScheduler(
        max_batch_size=32,
        max_tokens=4096,
    )
    
    assert scheduler.max_batch_size == 32
    assert scheduler.max_tokens == 4096
    assert scheduler.queue_size == 0


def test_scheduler_add_request():
    """Test adding requests to scheduler."""
    from rocm_llm_forge.scheduler import ContinuousBatchScheduler
    
    scheduler = ContinuousBatchScheduler(max_batch_size=10)
    
    req_id = scheduler.add_request(
        prompt_tokens=[1, 2, 3],
        max_tokens=100,
    )
    
    assert req_id.startswith("req-")
    assert scheduler.queue_size == 1


def test_paged_attention_config():
    """Test PagedAttentionConfig."""
    from rocm_llm_forge.attention import PagedAttentionConfig
    
    config = PagedAttentionConfig(
        block_size=16,
        num_heads=32,
        head_dim=128,
    )
    
    assert config.block_size == 16
    assert config.num_heads == 32


def test_tensor_parallel_config():
    """Test TensorParallelConfig."""
    from rocm_llm_forge.tensor_parallel import TensorParallelConfig
    
    config = TensorParallelConfig(
        tensor_parallel_size=4,
        gpu_ids=[0, 1, 2, 3],
    )
    
    assert config.tensor_parallel_size == 4
    assert len(config.gpu_ids) == 4


def test_quantization_config():
    """Test QuantizationConfig."""
    from rocm_llm_forge.quantization import QuantizationConfig
    
    config = QuantizationConfig(method="fp8")
    assert config.method == "fp8"
    assert config.group_size == 128


def test_metrics_collector():
    """Test MetricsCollector."""
    from rocm_llm_forge.monitoring import MetricsCollector, InferenceMetrics
    
    collector = MetricsCollector()
    
    # Record some metrics
    for i in range(10):
        metrics = InferenceMetrics(
            request_id=f"req-{i}",
            prompt_tokens=100,
            completion_tokens=50,
            total_tokens=150,
            latency_ms=100.0 + i,
            tokens_per_second=50.0,
        )
        collector.record(metrics)
    
    stats = collector.get_stats()
    assert stats["total_requests"] == 10
    assert stats["total_tokens"] == 1500
    assert stats["avg_latency_ms"] > 0


def test_model_loader_memory_estimate():
    """Test model memory estimation."""
    from rocm_llm_forge.model_loader import ModelLoader
    
    loader = ModelLoader()
    memory = loader.estimate_memory(
        "meta-llama/Llama-3-8B-Instruct",
        dtype="fp16",
    )
    
    assert "model_memory_gb" in memory
    assert "fits_mi300x_192gb" in memory
    assert memory["model_memory_gb"] > 0


def test_api_server_health():
    """Test API server health endpoint."""
    from rocm_llm_forge.api_server import create_app
    from rocm_llm_forge.engine import ROCmLLMEngine, InferenceConfig
    
    config = InferenceConfig(model="test-model")
    engine = ROCmLLMEngine(config=config)
    
    app = create_app(engine=engine)
    app.config["TESTING"] = True
    
    with app.test_client() as client:
        response = client.get("/health")
        assert response.status_code == 200
        data = response.get_json()
        assert data["status"] == "ok"
