"""
Utility functions for ROCm-LLM-Forge.
"""

import os
import time
import logging
from typing import Optional, Dict, Any

logger = logging.getLogger(__name__)


def get_rocm_version() -> Optional[str]:
    """Get installed ROCm version."""
    try:
        import subprocess
        result = subprocess.run(
            ["rocm-smi", "--showproductname"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if result.returncode == 0:
            return result.stdout.strip()
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass
    return None


def get_gpu_info(gpu_id: int = 0) -> Dict[str, Any]:
    """Get AMD GPU information."""
    info = {
        "gpu_id": gpu_id,
        "name": "Unknown",
        "memory_total_gb": 0,
        "rocm_version": get_rocm_version(),
    }
    
    try:
        import torch
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(gpu_id)
            info.update({
                "name": props.name,
                "memory_total_gb": round(props.total_mem / 1e9, 2),
                "compute_capability": f"{props.major}.{props.minor}",
                "multi_processor_count": props.multi_processor_count,
            })
    except (ImportError, RuntimeError):
        pass
    
    return info


def check_rocm_availability() -> Dict[str, Any]:
    """Check ROCm availability and configuration."""
    result = {
        "rocm_available": False,
        "gpu_count": 0,
        "gpus": [],
    }
    
    try:
        import torch
        if torch.cuda.is_available():
            result["rocm_available"] = True
            result["gpu_count"] = torch.cuda.device_count()
            
            for i in range(result["gpu_count"]):
                info = get_gpu_info(i)
                result["gpus"].append(info)
    except ImportError:
        pass
    
    return result


def format_bytes(size_bytes: int) -> str:
    """Format bytes to human-readable string."""
    for unit in ['B', 'KB', 'MB', 'GB', 'TB']:
        if size_bytes < 1024.0:
            return f"{size_bytes:.2f} {unit}"
        size_bytes /= 1024.0
    return f"{size_bytes:.2f} PB"


def format_duration(seconds: float) -> str:
    """Format duration to human-readable string."""
    if seconds < 1:
        return f"{seconds * 1000:.1f}ms"
    elif seconds < 60:
        return f"{seconds:.2f}s"
    elif seconds < 3600:
        return f"{seconds / 60:.1f}m"
    else:
        return f"{seconds / 3600:.1f}h"


class Timer:
    """Context manager timer for measuring operations."""
    
    def __init__(self, name: str = "Operation"):
        self.name = name
        self.start_time = None
        self.elapsed = 0
    
    def __enter__(self):
        self.start_time = time.time()
        return self
    
    def __exit__(self, *args):
        self.elapsed = time.time() - self.start_time
        logger.debug(f"{self.name} completed in {format_duration(self.elapsed)}")
