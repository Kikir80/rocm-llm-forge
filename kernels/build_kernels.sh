#!/bin/bash
# Build HIP kernels for ROCm-LLM-Forge
#
# Requirements:
# - ROCm 6.0+ installed
# - hipcc compiler available
#
# Usage:
#   chmod +x build_kernels.sh
#   ./build_kernels.sh

set -e

echo "=========================================="
echo "  Building ROCm-LLM-Forge HIP Kernels"
echo "=========================================="

# Check ROCm installation
if ! command -v hipcc &> /dev/null; then
    echo "Error: hipcc not found. Please install ROCm 6.0+"
    echo "  See: https://rocm.docs.amd.com/"
    exit 1
fi

echo "ROCm version:"
hipcc --version

# Create build directory
BUILD_DIR="$(dirname "$0")/build"
mkdir -p "$BUILD_DIR"

# Compiler flags
CFLAGS="-O3 -std=c++17 -arch=gfx1100"  # MI300X target
INCLUDES="-I$(dirname "$0")/.."

echo ""
echo "Compiling kernels..."

# Build each kernel
for kernel in paged_attention_hip fused_attention_hip fp8_gemm_hip; do
    echo "  Building ${kernel}..."
    hipcc $CFLAGS $INCLUDES \
        -x hip "$(dirname "$0")/${kernel}.h" \
        -o "${BUILD_DIR}/${kernel}.so" \
        --shared
    
    if [ $? -eq 0 ]; then
        echo "  ✓ ${kernel}.so built successfully"
    else
        echo "  ✗ Failed to build ${kernel}"
        exit 1
    fi
done

echo ""
echo "=========================================="
echo "  Build Complete!"
echo "=========================================="
echo ""
echo "Built kernels:"
ls -la "$BUILD_DIR"/*.so
echo ""
echo "To use these kernels, set:"
echo "  export ROCM_LLAMA_KERNELS_PATH=$BUILD_DIR"
