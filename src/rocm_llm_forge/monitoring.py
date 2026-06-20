"""
Real-time monitoring and metrics for ROCm-LLM-Forge.

Provides Prometheus metrics and a live dashboard for monitoring
inference performance on AMD Instinct GPUs.
"""

import time
import json
import logging
import threading
from dataclasses import dataclass, field
from typing import Dict, List, Optional
from collections import deque

logger = logging.getLogger(__name__)


@dataclass
class InferenceMetrics:
    """Metrics for a single inference request."""
    request_id: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    latency_ms: float
    tokens_per_second: float
    timestamp: float = field(default_factory=time.time)
    model: str = ""
    gpu_id: int = 0


class MetricsCollector:
    """
    Collects and aggregates inference metrics.
    
    Features:
        - Per-request metrics
        - Sliding window statistics
        - Prometheus-compatible export
        - Real-time dashboard data
    """
    
    def __init__(self, window_size: int = 1000):
        self.window_size = window_size
        self.metrics: deque[InferenceMetrics] = deque(maxlen=window_size)
        self._lock = threading.Lock()
        
        # Counters
        self.total_requests = 0
        self.total_tokens = 0
        self.total_latency_ms = 0.0
        self.start_time = time.time()
        
        logger.info(f"MetricsCollector initialized (window_size={window_size})")
    
    def record(self, metrics: InferenceMetrics) -> None:
        """Record metrics for a single request."""
        with self._lock:
            self.metrics.append(metrics)
            self.total_requests += 1
            self.total_tokens += metrics.total_tokens
            self.total_latency_ms += metrics.latency_ms
    
    def get_throughput(self) -> float:
        """Get current throughput (tokens/sec) over the window."""
        with self._lock:
            if not self.metrics:
                return 0.0
            
            window_tokens = sum(m.total_tokens for m in self.metrics)
            window_time = (
                self.metrics[-1].timestamp - self.metrics[0].timestamp
            )
            
            if window_time <= 0:
                return 0.0
            
            return window_tokens / window_time
    
    def get_avg_latency(self) -> float:
        """Get average latency in milliseconds."""
        with self._lock:
            if not self.metrics:
                return 0.0
            return sum(m.latency_ms for m in self.metrics) / len(self.metrics)
    
    def get_avg_tokens_per_second(self) -> float:
        """Get average generation speed."""
        with self._lock:
            if not self.metrics:
                return 0.0
            return sum(m.tokens_per_second for m in self.metrics) / len(self.metrics)
    
    def get_percentile(self, percentile: float) -> float:
        """Get latency percentile."""
        with self._lock:
            if not self.metrics:
                return 0.0
            latencies = sorted(m.latency_ms for m in self.metrics)
            idx = int(len(latencies) * percentile / 100)
            return latencies[min(idx, len(latencies) - 1)]
    
    def get_stats(self) -> Dict:
        """Get comprehensive statistics."""
        with self._lock:
            uptime = time.time() - self.start_time
            
            return {
                "uptime_seconds": round(uptime, 1),
                "total_requests": self.total_requests,
                "total_tokens": self.total_tokens,
                "avg_latency_ms": round(self.get_avg_latency(), 2),
                "p50_latency_ms": round(self.get_percentile(50), 2),
                "p95_latency_ms": round(self.get_percentile(95), 2),
                "p99_latency_ms": round(self.get_percentile(99), 2),
                "throughput_tokens_per_sec": round(self.get_throughput(), 1),
                "avg_tokens_per_sec": round(self.get_avg_tokens_per_second(), 1),
                "requests_per_second": round(
                    self.total_requests / uptime if uptime > 0 else 0, 2
                ),
                "window_size": len(self.metrics),
            }
    
    def to_prometheus(self) -> str:
        """Export metrics in Prometheus format."""
        stats = self.get_stats()
        
        lines = [
            "# HELP rocm_llm_forge_requests_total Total inference requests",
            "# TYPE rocm_llm_forge_requests_total counter",
            f"rocm_llm_forge_requests_total {stats['total_requests']}",
            "",
            "# HELP rocm_llm_forge_tokens_total Total tokens processed",
            "# TYPE rocm_llm_forge_tokens_total counter",
            f"rocm_llm_forge_tokens_total {stats['total_tokens']}",
            "",
            "# HELP rocm_llm_forge_latency_seconds Inference latency",
            "# TYPE rocm_llm_forge_latency_seconds summary",
            f'rocm_llm_forge_latency_seconds{{quantile="0.5"}} {stats["p50_latency_ms"] / 1000}',
            f'rocm_llm_forge_latency_seconds{{quantile="0.95"}} {stats["p95_latency_ms"] / 1000}',
            f'rocm_llm_forge_latency_seconds{{quantile="0.99"}} {stats["p99_latency_ms"] / 1000}',
            "",
            "# HELP rocm_llm_forge_throughput_tokens_per_sec Current throughput",
            "# TYPE rocm_llm_forge_throughput_tokens_per_sec gauge",
            f"rocm_llm_forge_throughput_tokens_per_sec {stats['throughput_tokens_per_sec']}",
            "",
            "# HELP rocm_llm_forge_gpu_memory_used_bytes GPU memory usage",
            "# TYPE rocm_llm_forge_gpu_memory_used_bytes gauge",
            "# rocm_llm_forge_gpu_memory_used_bytes 0  # Populated at runtime",
        ]
        
        return "\n".join(lines)
    
    def to_dashboard_data(self) -> Dict:
        """Export data for real-time dashboard."""
        stats = self.get_stats()
        
        # Recent request history
        recent = list(self.metrics)[-50:]  # Last 50 requests
        history = [
            {
                "timestamp": m.timestamp,
                "tokens": m.total_tokens,
                "latency_ms": m.latency_ms,
                "tps": m.tokens_per_second,
            }
            for m in recent
        ]
        
        return {
            "stats": stats,
            "history": history,
            "model": recent[-1].model if recent else "",
        }


class GPUMonitor:
    """
    Monitors AMD GPU utilization and memory.
    
    Uses ROCm SMI for GPU metrics.
    """
    
    def __init__(self, gpu_ids: List[int]):
        self.gpu_ids = gpu_ids
        self._running = False
        self._thread = None
        self.gpu_stats: Dict[int, Dict] = {}
        
        logger.info(f"GPUMonitor initialized for GPUs: {gpu_ids}")
    
    def start(self, interval: float = 1.0) -> None:
        """Start monitoring in background thread."""
        self._running = True
        self._thread = threading.Thread(
            target=self._monitor_loop,
            args=(interval,),
            daemon=True,
        )
        self._thread.start()
    
    def stop(self) -> None:
        """Stop monitoring."""
        self._running = False
        if self._thread:
            self._thread.join(timeout=5)
    
    def _monitor_loop(self, interval: float) -> None:
        """Background monitoring loop."""
        while self._running:
            for gpu_id in self.gpu_ids:
                stats = self._query_gpu(gpu_id)
                if stats:
                    self.gpu_stats[gpu_id] = stats
            time.sleep(interval)
    
    def _query_gpu(self, gpu_id: int) -> Optional[Dict]:
        """Query GPU stats using ROCm SMI."""
        try:
            import subprocess
            result = subprocess.run(
                ["rocm-smi", "--showuse", "--json", "-d", str(gpu_id)],
                capture_output=True,
                text=True,
                timeout=5,
            )
            if result.returncode == 0:
                data = json.loads(result.stdout)
                return {
                    "gpu_id": gpu_id,
                    "utilization": data.get("gpu_use", 0),
                    "memory_used_mb": data.get("memory_used", 0),
                    "memory_total_mb": data.get("memory_total", 0),
                    "temperature_c": data.get("temperature", 0),
                    "power_w": data.get("power", 0),
                }
        except (subprocess.TimeoutExpired, json.JSONDecodeError, FileNotFoundError):
            pass
        
        return None
    
    def get_stats(self) -> Dict:
        """Get GPU statistics."""
        return self.gpu_stats
