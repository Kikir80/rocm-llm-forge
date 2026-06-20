#!/usr/bin/env python3
"""
ROCm-LLM-Forge CLI entry point.

Usage:
    python -m rocm_llm_forge serve --model meta-llama/Llama-3-8B-Instruct
    python -m rocm_llm_forge bench --model meta-llama/Llama-3-8B-Instruct
"""

import argparse
import json
import sys
import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)


def cmd_serve(args):
    """Start the API server."""
    from .api_server import serve
    
    serve(
        model=args.model,
        host=args.host,
        port=args.port,
        gpu_ids=args.gpu_ids,
        tensor_parallel=args.tensor_parallel,
        dtype=args.dtype,
    )


def cmd_bench(args):
    """Run benchmarks."""
    from .engine import ROCmLLMEngine, InferenceConfig
    
    config = InferenceConfig(
        model=args.model,
        gpu_ids=args.gpu_ids,
        dtype=args.dtype,
    )
    
    engine = ROCmLLMEngine(config=config)
    engine.initialize()
    
    results = engine.benchmark(
        num_tokens=args.output_tokens,
        num_runs=args.num_runs,
    )
    
    print(json.dumps(results, indent=2))
    
    if args.output:
        with open(args.output, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to: {args.output}")


def main():
    parser = argparse.ArgumentParser(
        prog="rocm-llm-forge",
        description="High-performance LLM inference for AMD Instinct GPUs",
    )
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # serve command
    serve_parser = subparsers.add_parser("serve", help="Start the API server")
    serve_parser.add_argument("--model", required=True, help="Model name or path")
    serve_parser.add_argument("--host", default="0.0.0.0", help="Bind host")
    serve_parser.add_argument("--port", type=int, default=8000, help="Bind port")
    serve_parser.add_argument("--gpu-ids", type=int, nargs="+", default=[0], help="GPU IDs")
    serve_parser.add_argument("--tensor-parallel", type=int, default=1, help="Tensor parallel size")
    serve_parser.add_argument("--dtype", default="fp16", choices=["fp16", "bf16", "fp32"])

    # bench command
    bench_parser = subparsers.add_parser("bench", help="Run benchmarks")
    bench_parser.add_argument("--model", required=True, help="Model name or path")
    bench_parser.add_argument("--gpu-ids", type=int, nargs="+", default=[0], help="GPU IDs")
    bench_parser.add_argument("--output-tokens", type=int, default=128, help="Tokens to generate")
    bench_parser.add_argument("--num-runs", type=int, default=10, help="Number of benchmark runs")
    bench_parser.add_argument("--dtype", default="fp16", choices=["fp16", "bf16", "fp32"])
    bench_parser.add_argument("--output", help="Save results to JSON file")

    args = parser.parse_args()

    if args.command == "serve":
        cmd_serve(args)
    elif args.command == "bench":
        cmd_bench(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
