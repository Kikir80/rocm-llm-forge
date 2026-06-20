/**
 * Fused Multi-Head Attention HIP Kernel
 * 
 * High-performance fused attention for AMD Instinct GPUs.
 * Combines Q/K/V projections with attention computation
 * for reduced memory traffic and improved latency.
 * 
 * Target: AMD Instinct MI300X (gfx1100) with ROCm 6.0+
 */

#ifndef FUSED_ATTENTION_HIP_H
#define FUSED_ATTENTION_HIP_H

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#define TILE_SIZE 64
#define WARP_SIZE 64

/**
 * Fused multi-head self-attention kernel
 * 
 * Computes Q = X @ W_q, K = X @ W_k, V = X @ W_v in fused manner,
 * then performs attention: output = softmax(Q @ K^T / sqrt(d)) @ V
 */
__global__ void fused_mha_kernel(
    const __half* __restrict__ input,      // [batch, seq_len, hidden_dim]
    const __half* __restrict__ weight_q,   // [hidden_dim, num_heads, head_dim]
    const __half* __restrict__ weight_k,
    const __half* __restrict__ weight_v,
    const __half* __restrict__ weight_o,   // [num_heads, head_dim, hidden_dim]
    __half* __restrict__ output,           // [batch, seq_len, hidden_dim]
    float* __restrict__ softmax_lse,       // [batch, num_heads, seq_len] log-sum-exp
    const int batch_size,
    const int seq_len,
    const int hidden_dim,
    const int num_heads,
    const int head_dim,
    const float scale
) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    
    const int batch_idx = bid / (seq_len * num_heads);
    const int remaining = bid % (seq_len * num_heads);
    const int seq_idx = remaining / num_heads;
    const int head_idx = remaining % num_heads;
    
    if (batch_idx >= batch_size) return;
    
    // Shared memory for tile computation
    __shared__ float s_query[TILE_SIZE][MAX_HEAD_DIM];
    __shared__ float s_key[TILE_SIZE][MAX_HEAD_DIM];
    __shared__ float s_value[TILE_SIZE][MAX_HEAD_DIM];
    __shared__ float s_scores[TILE_SIZE][TILE_SIZE];
    
    float local_max = -INFINITY;
    float local_sum = 0.0f;
    float output_acc[MAX_HEAD_DIM] = {0.0f};
    
    // Process K,V in tiles
    for (int kv_tile_start = 0; kv_tile_start < seq_len; kv_tile_start += TILE_SIZE) {
        const int kv_tile_end = min(kv_tile_start + TILE_SIZE, seq_len);
        
        // Load K tile into shared memory
        for (int i = tid; i < (kv_tile_end - kv_tile_start) * head_dim; i += blockDim.x) {
            int tile_offset = i / head_dim;
            int dim_offset = i % head_dim;
            int kv_idx = kv_tile_start + tile_offset;
            
            float k_val = 0.0f;
            // K = X @ W_k
            for (int d = 0; d < hidden_dim; d++) {
                float x_val = __half2float(input[
                    batch_idx * seq_len * hidden_dim +
                    seq_idx * hidden_dim + d
                ]);
                float w_val = __half2float(weight_k[
                    d * num_heads * head_dim +
                    head_idx * head_dim + dim_offset
                ]);
                k_val += x_val * w_val;
            }
            s_key[tile_offset][dim_offset] = k_val;
        }
        
        // Load V tile
        for (int i = tid; i < (kv_tile_end - kv_tile_start) * head_dim; i += blockDim.x) {
            int tile_offset = i / head_dim;
            int dim_offset = i % head_dim;
            int kv_idx = kv_tile_start + tile_offset;
            
            float v_val = 0.0f;
            for (int d = 0; d < hidden_dim; d++) {
                float x_val = __half2float(input[
                    batch_idx * seq_len * hidden_dim +
                    kv_idx * hidden_dim + d
                ]);
                float w_val = __half2float(weight_v[
                    d * num_heads * head_dim +
                    head_idx * head_dim + dim_offset
                ]);
                v_val += x_val * w_val;
            }
            s_value[tile_offset][dim_offset] = v_val;
        }
        
        __syncthreads();
        
        // Compute Q for current sequence position
        float q_vec[MAX_HEAD_DIM];
        for (int d = tid % head_dim; d < head_dim; d += WARP_SIZE) {
            float q_val = 0.0f;
            for (int dd = 0; dd < hidden_dim; dd++) {
                float x_val = __half2float(input[
                    batch_idx * seq_len * hidden_dim +
                    seq_idx * hidden_dim + dd
                ]);
                float w_val = __half2float(weight_q[
                    dd * num_heads * head_dim +
                    head_idx * head_dim + d
                ]);
                q_val += x_val * w_val;
            }
            q_vec[d] = q_val;
        }
        
        // Compute attention scores for this tile
        float tile_max = -INFINITY;
        float tile_sum = 0.0f;
        
        for (int kv_i = 0; kv_i < kv_tile_end - kv_tile_start; kv_i++) {
            float dot = 0.0f;
            for (int d = 0; d < head_dim; d++) {
                dot += q_vec[d] * s_key[kv_i][d];
            }
            dot *= scale;
            
            // Online softmax
            float new_max = fmaxf(tile_max, dot);
            tile_sum = tile_sum * __expf(tile_max - new_max) + __expf(dot - new_max);
            tile_max = new_max;
            
            s_scores[tid / WARP_SIZE][kv_i] = dot;
        }
        
        // Update global softmax
        float rescale = __expf(local_max - fmaxf(local_max, tile_max));
        local_sum = local_sum * rescale + tile_sum * __expf(tile_max - fmaxf(local_max, tile_max));
        local_max = fmaxf(local_max, tile_max);
        
        // Accumulate weighted values
        for (int d = 0; d < head_dim; d++) {
            float acc = 0.0f;
            for (int kv_i = 0; kv_i < kv_tile_end - kv_tile_start; kv_i++) {
                float weight = __expf(s_scores[tid / WARP_SIZE][kv_i] - local_max) / local_sum;
                acc += weight * s_value[kv_i][d];
            }
            output_acc[d] = output_acc[d] * rescale + acc;
        }
        
        __syncthreads();
    }
    
    // Store output (O = attention_output @ W_o)
    for (int d = tid % head_dim; d < hidden_dim; d += WARP_SIZE) {
        float out_val = 0.0f;
        for (int dd = 0; dd < head_dim; dd++) {
            out_val += output_acc[dd] * __half2float(weight_o[
                head_idx * head_dim * hidden_dim +
                dd * hidden_dim + d
            ]);
        }
        
        output[
            batch_idx * seq_len * hidden_dim +
            seq_idx * hidden_dim + d
        ] = __float2half(out_val);
    }
    
    // Store log-sum-exp for backward pass
    if (tid == 0) {
        softmax_lse[
            batch_idx * num_heads * seq_len +
            head_idx * seq_len + seq_idx
        ] = local_max + __logf(local_sum);
    }
}

// Kernel launcher
extern "C" {

hipError_t launch_fused_mha(
    const void* input,
    const void* weight_q,
    const void* weight_k,
    const void* weight_v,
    const void* weight_o,
    void* output,
    float* softmax_lse,
    int batch_size,
    int seq_len,
    int hidden_dim,
    int num_heads,
    int head_dim,
    float scale,
    hipStream_t stream
) {
    const int total = batch_size * seq_len * num_heads;
    const int threads = WARP_SIZE * 4;
    
    dim3 grid(total);
    dim3 block(threads);
    
    hipLaunchKernelGGL(
        (fused_mha_kernel),
        grid,
        block,
        0,
        stream,
        (const __half*)input,
        (const __half*)weight_q,
        (const __half*)weight_k,
        (const __half*)weight_v,
        (const __half*)weight_o,
        (__half*)output,
        softmax_lse,
        batch_size,
        seq_len,
        hidden_dim,
        num_heads,
        head_dim,
        scale
    );
    
    return hipGetLastError();
}

} // extern "C"

#endif // FUSED_ATTENTION_HIP_H
