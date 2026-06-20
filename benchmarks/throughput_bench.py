#!/usr/bin/env python3
"""
Throughput benchmark for ROCm-LLM-Forge.
Measures tokens/sec across different batch sizes and models.
"""

import argparse
import json
import time
import sys

sys.path.insert(0, "../src")

from rocm_llm_forge import ROCmLLMEngine, InferenceConfig


def run_throughput_benchmark(
    model: str,
    gpu_ids: list,
    batch_sizes: list,
    output_tokens: int = 128,
    num_warmup: int = 3,
    num_runs: int = 10,
    dtype: str = "fp16",
):
    """Run throughput benchmark across different batch sizes."""
    
    config = InferenceConfig(
        model=model,
        gpu_ids=gpu_ids,
        dtype=dtype,
    )
    
    engine = ROCmLLMEngine(config=config)
    engine.initialize()
    
    prompt = (
        "You are a helpful assistant. Write a detailed technical article "
        "about the architecture of modern large language models, covering "
        "transformer attention mechanisms, positional encoding, and scaling laws. "
        "Include specific examples and mathematical formulations where appropriate."
    )
    
    results = {
        "model": model,
        "gpus": gpu_ids,
        "dtype": dtype,
        "output_tokens": output_tokens,
        "benchmarks": [],
    }
    
    print(f"\n{'='*60}")
    print(f"  ROCm-LLM-Forge Throughput Benchmark")
    print(f"  Model: {model}")
    print(f"  GPUs: {gpu_ids}")
    print(f"  Output tokens: {output_tokens}")
    print(f"{'='*60}\n")
    
    for batch_size in batch_sizes:
        print(f"  Batch size: {batch_size}...", end=" ", flush=True)
        
        # Warmup
        for _ in range(num_warmup):
            for _ in range(batch_size):
                engine.generate(prompt=prompt, max_tokens=10, temperature=0.0)
        
        # Benchmark
        total_tokens = 0
        total_time = 0
        latencies = []
        
        for run in range(num_runs):
            start = time.time()
            
            for _ in range(batch_size):
                response = engine.generate(
                    prompt=prompt,
                    max_tokens=output_tokens,
                    temperature=0.0,
                )
            
            elapsed = time.time() - start
            tokens = response.completion_tokens * batch_size
            
            total_tokens += tokens
            total_time += elapsed
            latencies.append(elapsed)
        
        throughput = total_tokens / total_time
        avg_latency = sum(latencies) / len(latencies)
        
        benchmark = {
            "batch_size": batch_size,
            "throughput_tokens_per_sec": round(throughput, 1),
            "avg_latency_sec": round(avg_latency, 3),
            "total_tokens": total_tokens,
            "total_time_sec": round(total_time, 2),
        }
        results["benchmarks"].append(benchmark)
        
        print(f"{throughput:.1f} tokens/sec (avg latency: {avg_latency:.2f}s)")
    
    print(f"\n{'='*60}")
    print(f"  Benchmark Complete")
    print(f"{'='*60}\n")
    
    # Save results
    output_file = f"throughput_results_{model.split('/')[-1].lower()}.json"
    with open(output_file, "w") as f:
        json.dump(results, f, indent=2)
    
    print(f"  Results saved to: {output_file}")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ROCm-LLM-Forge Throughput Benchmark")
    parser.add_argument("--model", default="meta-llama/Llama-3-8B-Instruct")
    parser.add_argument("--gpu-ids", type=int, nargs="+", default=[0])
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 4, 8, 16, 32])
    parser.add_argument("--output-tokens", type=int, default=128)
    parser.add_argument("--num-runs", type=int, default=10)
    parser.add_argument("--dtype", default="fp16", choices=["fp16", "bf16", "fp32"])
    
    args = parser.parse_args()
    
    run_throughput_benchmark(
        model=args.model,
        gpu_ids=args.gpu_ids,
        batch_sizes=args.batch_sizes,
        output_tokens=args.output_tokens,
        num_runs=args.num_runs,
        dtype=args.dtype,
    )
