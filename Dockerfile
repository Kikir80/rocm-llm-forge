# ROCm-LLM-Forge Dockerfile
# Multi-stage build for optimized AMD Instinct GPU inference

# ============================================
# Stage 1: Build dependencies
# ============================================
FROM rocm/rocm-dev:6.1.0 AS builder

WORKDIR /build

# Install Python dependencies
RUN apt-get update && apt-get install -y \
    python3.10 \
    python3.10-dev \
    python3-pip \
    git \
    && rm -rf /var/lib/apt/lists/*

# Install PyTorch for ROCm
RUN pip3 install --no-cache-dir \
    torch torchvision torchaudio \
    --index-url https://download.pytorch.org/whl/rocm6.1

# Install inference dependencies
COPY requirements.txt .
RUN pip3 install --no-cache-dir -r requirements.txt

# ============================================
# Stage 2: Runtime image
# ============================================
FROM rocm/rocm-dev:6.1.0 AS runtime

# Set ROCm environment
ENV HSA_OVERRIDE_GFX_VERSION=11.0.0
ENV ROCm_LLAMA_PERF=1
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app

# Copy installed packages from builder
COPY --from=builder /usr/lib/python3 /usr/lib/python3
COPY --from=builder /usr/local/lib/python3.10 /usr/local/lib/python3.10
COPY --from=builder /usr/bin/python3* /usr/bin/

# Copy application code
COPY src/ /app/src/
COPY configs/ /app/configs/
COPY benchmarks/ /app/benchmarks/

# Install the package
RUN pip3 install --no-cache-dir -e .

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s \
    CMD curl -f http://localhost:8000/health || exit 1

EXPOSE 8000

# Default: start API server
CMD ["python3", "-m", "rocm_llm_forge", "serve", \
     "--model", "meta-llama/Llama-3-8B-Instruct", \
     "--host", "0.0.0.0", "--port", "8000"]
