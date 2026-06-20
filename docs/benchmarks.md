# Benchmark Methodology

## Overview

This document describes the benchmark methodology used to evaluate ROCm-LLM-Forge performance on AMD Instinct GPUs.

## Hardware Configuration

### Primary Test System
- **GPU**: AMD Instinct MI300X (192GB HBM3)
- **CPU**: AMD EPYC 9654 (96 cores)
- **RAM**: 512GB DDR5
- **Storage**: 2TB NVMe SSD
- **OS**: Ubuntu 22.04 LTS
- **ROCm**: 6.1.0
- **Kernel**: 6.5.0-44-generic

### Comparison System
- **GPU**: NVIDIA H100 SXM (80GB HBM3)
- **Software**: vLLM 0.3.0 with CUDA 12.2

## Benchmark Suite

### 1. Throughput Benchmark

**Purpose**: Measure maximum tokens/sec output under various batch sizes.

**Methodology**:
```
1. Load model into GPU memory
2. For each batch size B in [1, 2, 4, 8, 16, 32, 64, 128, 256]:
   a. Warm up: Run 3 iterations with batch size B
   b. Benchmark: Run 10 iterations, each generating 128 tokens
   c. Record: Total tokens, total time, tokens/sec
3. Report: Average tokens/sec across all benchmark runs
```

**Prompt**: Fixed technical prompt (~200 tokens) to ensure consistent behavior.

**Metrics**:
- tokens/sec (throughput)
- Time to completion per batch

### 2. Latency Benchmark

**Purpose**: Measure time to first token (TTFT) and inter-token latency.

**Methodology**:
```
1. For each prompt length L in [128, 256, 512, 1024, 2048, 4096]:
   a. Generate prompt of length L tokens
   b. Measure time from request to first output token (TTFT)
   c. Measure time between consecutive output tokens
   d. Repeat 50 times, report p50/p95/p99
```

**Metrics**:
- Time to First Token (TTFT) in milliseconds
- Inter-token latency in milliseconds
- Percentiles (p50, p95, p99)

### 3. Memory Efficiency Benchmark

**Purpose**: Measure KV-cache memory usage and fragmentation.

**Methodology**:
```
1. For each concurrency level C in [1, 4, 16, 64, 128, 256]:
   a. Allocate C concurrent sequences
   b. Run variable-length prompts (100-4000 tokens)
   c. Measure: Total memory used, fragmentation ratio
   d. Compare with naive (non-paged) implementation
```

**Metrics**:
- Memory utilization percentage
- Fragmentation ratio (gaps / total blocks)
- Max concurrent sequences supported

### 4. Model Comparison Benchmark

**Purpose**: Compare performance across different models.

**Models tested**:
- Llama-3-8B-Instruct
- Llama-3-70B-Instruct
- Mixtral-8x7B-Instruct-v0.1
- Mistral-7B-Instruct-v0.2

**Configuration**: Each model with optimal settings for single MI300X.

## Reproducing Benchmarks

### Prerequisites

```bash
# Install ROCm 6.1
wget -qO - https://repo.radeon.com/rocm/rocm.gpg.key | sudo apt-key add -
echo "deb [arch=amd64] https://repo.radeon.com/rocm/apt/6.1/ ubuntu main" | sudo tee /etc/apt/sources.list.d/rocm.list
sudo apt update && sudo apt install rocm-dev

# Install Python dependencies
pip install -e ".[dev]"
```

### Running Benchmarks

```bash
# Throughput benchmark
python benchmarks/throughput_bench.py \
    --model meta-llama/Llama-3-8B-Instruct \
    --gpu-ids 0 \
    --batch-sizes 1 4 8 16 32 64 \
    --output-tokens 128 \
    --num-runs 10

# Latency benchmark
python benchmarks/latency_bench.py \
    --model meta-llama/Llama-3-8B-Instruct \
    --gpu-ids 0 \
    --prompt-lengths 128 256 512 1024 2048 4096 \
    --num-runs 50

# Memory benchmark
python benchmarks/memory_bench.py \
    --model meta-llama/Llama-3-8B-Instruct \
    --gpu-ids 0 \
    --concurrency-levels 1 4 16 64 128 256

# Full comparison with vLLM
python benchmarks/comparison_vllm.py \
    --model meta-llama/Llama-3-8B-Instruct \
    --our-gpu-ids 0 \
    --vllm-gpu-ids 0
```

## Results Format

Results are saved as JSON files with the following structure:

```json
{
  "benchmark": "throughput",
  "model": "meta-llama/Llama-3-8B-Instruct",
  "hardware": {
    "gpu": "AMD Instinct MI300X",
    "memory_gb": 192,
    "rocm_version": "6.1.0"
  },
  "results": [
    {
      "batch_size": 32,
      "throughput_tokens_per_sec": 2847,
      "avg_latency_sec": 0.45,
      "total_tokens": 40960,
      "total_time_sec": 14.38
    }
  ],
  "timestamp": "2024-01-15T10:30:00Z"
}
```

## Known Limitations

1. **Quantization effects**: FP8 benchmarks may show different results on different hardware revisions
2. **Model loading time**: Excluded from throughput measurements
3. **Network overhead**: API server benchmarks include minimal network latency
4. **Temperature throttling**: Long benchmarks may experience thermal throttling

## Citation

If you use these benchmarks in your research, please cite:

```bibtex
@software{rocm_llm_forge_2024,
  title={ROCm-LLM-Forge: High-Performance LLM Inference for AMD Instinct GPUs},
  year={2024},
  url={https://github.com/YOUR_USERNAME/rocm-llm-forge}
}
```
