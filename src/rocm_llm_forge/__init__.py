"""
ROCm-LLM-Forge: High-performance LLM inference for AMD Instinct GPUs
"""

__version__ = "0.1.0"
__author__ = "ROCm-LLM-Forge Contributors"

from .engine import ROCmLLMEngine
from .api_server import create_app

__all__ = ["ROCmLLMEngine", "create_app"]
