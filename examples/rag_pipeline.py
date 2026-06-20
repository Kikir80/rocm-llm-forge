#!/usr/bin/env python3
"""
RAG (Retrieval-Augmented Generation) pipeline example.
Uses ROCm-LLM-Forge for fast inference on AMD Instinct GPUs.
"""

from rocm_llm_forge import ROCmLLMEngine, InferenceConfig

# Knowledge base (in production, use a vector database)
KNOWLEDGE_BASE = [
    {
        "id": 1,
        "title": "AMD Instinct MI300X",
        "content": "The AMD Instinct MI300X is a data center GPU with 192GB HBM3 memory "
                   "and 5.3 TB/s memory bandwidth. It features 2,610 TFLOPS of FP8 performance "
                   "and is designed for AI training and inference workloads.",
    },
    {
        "id": 2,
        "title": "ROCm Platform",
        "content": "ROCm (Radeon Open Compute) is AMD's open-source GPU compute platform. "
                   "It provides HIP programming language, libraries, and tools for "
                   "GPU-accelerated computing on AMD Instinct accelerators.",
    },
    {
        "id": 3,
        "title": "PagedAttention",
        "content": "PagedAttention is a memory management technique for LLM inference. "
                   "It uses block-level allocation for KV-cache, reducing memory "
                   "fragmentation by up to 60% compared to naive implementations.",
    },
]


def simple_retrieve(query: str, top_k: int = 2) -> list:
    """Simple keyword-based retrieval (in production, use embeddings)."""
    scored = []
    query_lower = query.lower()
    
    for doc in KNOWLEDGE_BASE:
        # Simple keyword scoring
        score = sum(
            1 for word in query_lower.split()
            if word in doc["content"].lower() or word in doc["title"].lower()
        )
        scored.append((score, doc))
    
    scored.sort(reverse=True)
    return [doc for _, doc in scored[:top_k]]


def rag_inference(query: str, engine) -> str:
    """Run RAG inference with context."""
    # Retrieve relevant documents
    docs = simple_retrieve(query, top_k=2)
    
    # Build context
    context = "\n\n".join([
        f"### {doc['title']}\n{doc['content']}"
        for doc in docs
    ])
    
    # Build prompt
    prompt = f"""You are a helpful assistant. Answer the question based on the provided context.

## Context
{context}

## Question
{query}

## Answer
"""
    
    # Generate
    response = engine.generate(
        prompt=prompt,
        max_tokens=256,
        temperature=0.3,
    )
    
    return response.text


def main():
    print("=" * 60)
    print("  ROCm-LLM-Forge RAG Pipeline Example")
    print("=" * 60)
    
    # Initialize engine
    config = InferenceConfig(
        model="meta-llama/Llama-3-8B-Instruct",
        gpu_ids=[0],
        dtype="fp16",
    )
    
    engine = ROCmLLMEngine(config=config)
    engine.initialize()
    
    # Test queries
    queries = [
        "What is the memory bandwidth of MI300X?",
        "How does ROCm support AI development?",
        "What are the benefits of PagedAttention?",
    ]
    
    for query in queries:
        print(f"\n{'─' * 60}")
        print(f"Q: {query}")
        print(f"{'─' * 60}")
        
        answer = rag_inference(query, engine)
        print(f"A: {answer}")
    
    print(f"\n{'=' * 60}")
    print("  RAG Pipeline Complete")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
