#!/usr/bin/env python3
"""
Basic inference example for ROCm-LLM-Forge.
"""

from rocm_llm_forge import ROCmLLMEngine, InferenceConfig

# Configure engine for AMD Instinct MI300X
config = InferenceConfig(
    model="meta-llama/Llama-3-8B-Instruct",
    gpu_ids=[0],
    dtype="fp16",
    max_model_len=4096,
)

# Create and initialize engine
engine = ROCmLLMEngine(config=config)
engine.initialize()

# Simple text generation
print("=" * 50)
print("  ROCm-LLM-Forge Basic Inference Example")
print("=" * 50)

response = engine.generate(
    prompt="What are the advantages of AMD Instinct GPUs for AI inference?",
    max_tokens=256,
    temperature=0.7,
)

print(f"\nPrompt: What are the advantages of AMD Instinct GPUs for AI inference?\n")
print(f"Response:\n{response.text}\n")
print(f"Stats: {response.completion_tokens} tokens, "
      f"{response.usage.get('tokens_per_second', 0)} tokens/sec")

# Benchmark
print("\nRunning quick benchmark...")
results = engine.benchmark(num_tokens=64, num_runs=5)
print(f"Avg throughput: {results['avg_throughput']:.1f} tokens/sec")
print(f"Avg latency: {results['avg_latency']:.2f}s")
