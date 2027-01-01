// Decode specializations for the private CUDA backend. Keep the same
// Q8_1 conversion, dot helpers and reduction tree as quantize.cu / mmvq.cu.
static __global__ void budget_hc_up(const void * a, const float * x, const float * norm, float * dst) {
    x+=blockIdx.y*256;
    norm+=blockIdx.y*8192;
    dst+=blockIdx.y*2048;
    __shared__ block_q8_1 q[8];
    const int t = threadIdx.x, lane = t % 32;
    const float v = x[t];
    const float peak = warp_reduce_max<32>(fabsf(v));
    const float scale = peak / 127.0f;
    const int8_t value = peak == 0 ? 0 : roundf(v / scale);
    const int total = warp_reduce_sum<32, true>(int(value));
    q[t/32].qs[lane] = value;
    if (!lane) q[t/32].ds = make_half2(scale, scale * total);
    __syncthreads();

    // One Q4_K block per row. Pair two rows per warp, retaining the
    // reference's inactive lanes' +0 (including the sign of zero).
    __shared__ float gate[4][4];
    const int channel = t/64, col = (t/16)%4;
    const int row = channel*2048 + blockIdx.x*4 + col;
    float sum = vec_dot_q4_K_q8_1(a, q, row, 2*(lane%16));
    sum = __fadd_rn(sum, 0.0f);
    sum = warp_reduce_sum<16, true>(sum);
    if (lane%16 == 0) gate[channel][col] = sum;
    __syncthreads();
    if (t < 4) {
        const int i = blockIdx.x*4 + t;
        float mixed = 0;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const float w = 1.0f / (1.0f + expf(-gate[c][t]));
            mixed += norm[c*2048 + i] * w;
        }
        dst[i] = 0.25f * mixed;
    }
}

template<ggml_type T, int K>
static __global__ void budget_matvec(const void * a, const block_q8_1 * q, float * dst, float * inject) {
    if constexpr (K == 8192) {
        q+=blockIdx.y*256;
        dst+=blockIdx.y*256;
        inject+=blockIdx.y*4;
    }
    constexpr int lanes = ggml_cuda_type_traits<T>::qi / 2;
    constexpr int width = ggml_cuda_type_traits<T>::qk;
    constexpr int blocks = K / width;
    constexpr int threads = blocks*lanes < 128 ? blocks*lanes : 128;
    static_assert(threads % 32 == 0 && (blocks*lanes) % threads == 0);
    const int t = threadIdx.x % threads, lane = t % 32, warp = t / 32;
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) / threads;
    float sum = 0;
#pragma unroll
    for (int k = t/lanes; k < blocks; k += threads/lanes) {
        const int i = row * blocks + k;
        const int j = 2 * (t % lanes);
        const auto * y = q + k * (width/32);
        if constexpr (T == GGML_TYPE_Q4_K) sum += vec_dot_q4_K_q8_1(a,y,i,j);
        if constexpr (T == GGML_TYPE_Q5_K) sum += vec_dot_q5_K_q8_1(a,y,i,j);
        if constexpr (T == GGML_TYPE_Q6_K) sum += vec_dot_q6_K_q8_1(a,y,i,j);
        if constexpr (T == GGML_TYPE_Q8_0) sum += vec_dot_q8_0_q8_1(a,y,i,j);
    }
    if constexpr (threads == 128) {
        __shared__ float parts[3][32];
        if (warp) parts[warp-1][lane] = sum;
        __syncthreads();
        if (warp) return;
#pragma unroll
        for (int w = 0; w < 3; ++w) sum = __fadd_rn(sum, parts[w][lane]);
    } else {
        static_assert(threads == 64);
        __shared__ float other[2][32];
        if (warp) other[threadIdx.x/64][lane] = sum;
        __syncthreads();
        if (warp) return;
        sum = __fadd_rn(sum, other[threadIdx.x/64][lane]);
        sum = __fadd_rn(sum, 0.0f);
    }
    sum = warp_reduce_sum<32, true>(sum);
    if (!lane) {
        if constexpr (K == 8192) {
            float v = 0.25f * sum;
            if (row < 256) dst[row] = v / (1.0f + expf(-v));
            else inject[row-256] = v;
        } else {
            dst[row] = sum;
        }
    }
}

// Match ggml's 512 float4 lanes per stream. Quantize the scaled, rounded
// float values while they are still in registers. Each eight-lane group
// owns one Q8_1 block. The HC gate needs the full-precision values too.
static __global__ void budget_hc_norm(const float4 * x, const float4 * gamma,
                                      float eps, float4 * norm, block_q8_1 * q) {
    const int i = blockIdx.x*512 + threadIdx.x;
    const float4 a=x[i], m=gamma[i%2048];
    __shared__ float buf[32];
    float sum=a.x*a.x + a.y*a.y + a.z*a.z + a.w*a.w;
    sum=block_reduce<block_reduce_method::SUM,512>(sum,buf);
    const float r=rsqrtf(sum/2048 + eps);
    const float4 v=make_float4((r*a.x)*m.x,(r*a.y)*m.y,(r*a.z)*m.z,(r*a.w)*m.w);
    norm[i]=v;
    const float peak=warp_reduce_max<8>(fmaxf(fmaxf(fabsf(v.x),fabsf(v.y)),fmaxf(fabsf(v.z),fabsf(v.w))));
    const float scale=peak/127.f;
    const char4 z=peak==0 ? make_char4(0,0,0,0) :
        make_char4(roundf(v.x/scale),roundf(v.y/scale),roundf(v.z/scale),roundf(v.w/scale));
    reinterpret_cast<char4 *>(q[i/8].qs)[i%8]=z;
    int total=int(z.x)+z.y+z.z+z.w;
#pragma unroll
    for (int d=4;d;d/=2) total+=__shfl_xor_sync(0xffffffff,total,d,8);
    if (i%8==0) q[i/8].ds=make_half2(scale,scale*total);
}

// Four verification rows share one read of each channel projection.
// Keep each token's original lane assignments and FP32 reduction order.
static __global__ void budget_hc_down4(const void * a, const block_q8_1 * q, float * dst, float * inject) {
    const int row=blockIdx.x, t=threadIdx.x, lane=t%32, warp=t/32;
    float sum[4]={};
#pragma unroll
    for (int k=t/4;k<256;k+=32) {
#pragma unroll
        for (int i=0;i<4;i++)
            sum[i]+=vec_dot_q8_0_q8_1(a,q+i*256+k,row*256+k,2*(t%4));
    }
    __shared__ float parts[3][4][32];
    if (warp) {
#pragma unroll
        for (int i=0;i<4;i++) parts[warp-1][i][lane]=sum[i];
    }
    __syncthreads();
    if (warp) return;
#pragma unroll
    for (int i=0;i<4;i++) {
#pragma unroll
        for (int w=0;w<3;w++) sum[i]=__fadd_rn(sum[i],parts[w][i][lane]);
        const float v=0.25f*warp_reduce_sum<32,true>(sum[i]);
        if (!lane) {
            if (row<256) dst[256*i+row]=v/(1.f+expf(-v));
            else inject[4*i+row-256]=v;
        }
    }
}

static __global__ void budget_hc_up4(const void * a, const block_q8_1 * q, const float * norm, float * dst) {
    const int t=threadIdx.x, col=(t/16)%4, channel=t/64;
    const int row=channel*2048+blockIdx.x*4+col;
    __shared__ float gate[4][4][4];
#pragma unroll
    for (int i=0;i<4;i++) {
        float v=vec_dot_q4_K_q8_1(a,q+i*8,row,2*(t%16));
        v=warp_reduce_sum<16,true>(__fadd_rn(v,0.f));
        if (!(t%16)) gate[i][channel][col]=v;
    }
    __syncthreads();
    if (t<16) {
        const int i=t/4, j=blockIdx.x*4+t%4;
        float mixed=0;
#pragma unroll
        for (int c=0;c<4;c++) {
            const float w=1.f/(1.f+expf(-gate[i][c][t%4]));
            mixed+=norm[i*8192+c*2048+j]*w;
        }
        dst[i*2048+j]=0.25f*mixed;
    }
}

static bool budget_hc_supported(const ggml_tensor * op) {
    return (!op->src[3] || (op->src[3]->type == GGML_TYPE_F32 && ggml_nelements(op->src[3]) == 8192 &&
        ggml_is_contiguous(op->src[3]))) &&
        op->src[0]->type == GGML_TYPE_F32 && ggml_nelements(op->src[0]) == 8192*op->ne[1] &&
        op->src[1]->type == GGML_TYPE_Q8_0 && op->src[1]->ne[0] == 8192 && op->src[1]->ne[1] == 260 &&
        op->src[2]->type == GGML_TYPE_Q4_K && op->src[2]->ne[0] == 256 && op->src[2]->ne[1] == 8192 &&
        ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]) && ggml_is_contiguous(op->src[2]) &&
        op->type == GGML_TYPE_F32 && op->ne[0]==2052 && op->ne[1]<=8 && ggml_is_matrix(op);
}

static void budget_hc(ggml_backend_cuda_context & ctx, ggml_tensor * op) {
    auto stream = ctx.stream();
    auto * out = static_cast<float *>(op->data);
    auto * norm = static_cast<const float *>(op->src[0]->data);
    const int n=op->ne[1];
    ggml_cuda_pool_alloc<block_q8_1> q(ctx.pool(),256*n);
    ggml_cuda_pool_alloc<float> lo(ctx.pool(),256*n);
    ggml_cuda_pool_alloc<float> tmp(ctx.pool());
    if (op->src[3]) {
        float eps;
        memcpy(&eps,&op->op_params[GGML_INTERNAL_OP_PARAMS],sizeof(eps));
        norm=tmp.alloc(8192*n);
        budget_hc_norm<<<4*n,512,0,stream>>>((const float4 *)op->src[0]->data,
            (const float4 *)op->src[3]->data,eps,(float4 *)tmp.get(),q.get());
    } else {
        quantize_row_q8_1_cuda(norm,GGML_TYPE_F32,q.get(),8192,8192,0,0,8192,n,1,1,stream);
    }
    if (n==4 && budget_trial_active()) {
        budget_hc_down4<<<260,128,0,stream>>>(op->src[1]->data,q.get(),lo.get(),out+2048*n);
        quantize_row_q8_1_cuda(lo.get(),GGML_TYPE_F32,q.get(),256,256,0,0,256,n,1,1,stream);
        budget_hc_up4<<<512,256,0,stream>>>(op->src[2]->data,q.get(),norm,out);
        return;
    }
    budget_matvec<GGML_TYPE_Q8_0,8192><<<dim3(260,n),128,0,stream>>>(op->src[1]->data,q.get(),lo.get(),out+2048*n);
    budget_hc_up<<<dim3(512,n),256,0,stream>>>(op->src[2]->data,lo.get(),norm,out);
}

#include "head_hint.cuh"
bool budget_dense(ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, ggml_tensor *);
bool budget_dense(ggml_backend_cuda_context & ctx, const ggml_tensor * a,
                  const ggml_tensor * x, ggml_tensor * dst) {
    if (x->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
        !ggml_is_matrix(a) || !ggml_is_vector(x) || !ggml_is_vector(dst) ||
        !ggml_is_contiguous(a) || !ggml_is_contiguous(x) || !ggml_is_contiguous(dst) ||
        x->ne[0] != a->ne[0] || dst->ne[0] != a->ne[1]) return false;
    const auto k = a->ne[0], m = a->ne[1];
    auto stream = ctx.stream();
    auto * out = static_cast<float *>(dst->data);
    if (issue && a->type == GGML_TYPE_Q5_K && k == 2048 && m == 248320) {split_head(ctx,a,x,out); return true;}
    auto launch = [&](auto kernel, int rows) {
        ggml_cuda_pool_alloc<block_q8_1> q(ctx.pool(), k/32);
        quantize_row_q8_1_cuda(x->data, x->type, q.get(), k,k,0,0,k,1,1,1,stream);
        kernel<<<m/rows,128,0,stream>>>(a->data, q.get(), out, nullptr);
    };
    if (a->type == GGML_TYPE_Q8_0 && k == 512 && m == 2048) launch(budget_matvec<GGML_TYPE_Q8_0,512>,2);
    else if (a->type == GGML_TYPE_Q4_K && k == 2048 && m == 12288) launch(budget_matvec<GGML_TYPE_Q4_K,2048>,1);
    else if (a->type == GGML_TYPE_Q6_K && k == 2048 && (m == 8192 || m == 512)) launch(budget_matvec<GGML_TYPE_Q6_K,2048>,1);
    else if (a->type == GGML_TYPE_Q6_K && k == 4096 && m == 2048) launch(budget_matvec<GGML_TYPE_Q6_K,4096>,1);
    else return false;
    return true;
}

// Mirror every comparator of the 256-element descending bitonic network.
// A stable top-k or an index tie-break would change routes on equal scores.
static __device__ __forceinline__ void budget_order_value(float v, int * dst, float * weights) {
    __shared__ float values[256];
    __shared__ int ids[256];
    const int i = threadIdx.x;
    int id = i;
#pragma unroll
    for (int k = 2; k <= 256; k *= 2) {
#pragma unroll
        for (int j = k/2; j; j /= 2) {
            float other;
            int idx;
            if (j < 32) {
                other = __shfl_xor_sync(0xffffffff, v, j);
                idx = __shfl_xor_sync(0xffffffff, id, j);
            } else {
                values[i] = v;
                ids[i] = id;
                __syncthreads();
                other = values[i^j];
                idx = ids[i^j];
                __syncthreads();
            }
            const bool larger = bool(i & j) == bool(i & k);
            if (larger ? other > v : other < v) { v = other; id = idx; }
        }
    }
    if (i < 32) {
        // Match reduce_rows_f32_short: serial sum in sorted order.
        float sum = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) sum += __shfl_sync(0xffffffff, v, j);
        if (i < 8) {
            dst[i] = id;
            weights[i] = v / fmaxf(sum, 6.103515625e-5f);
        }
    }
}

static __global__ void budget_order(const float * x, int * dst, float * weights) {
    budget_order_value(x[threadIdx.x], dst, weights);
}

static bool budget_route_supported(const ggml_tensor * op) {
    return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
        ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]) &&
        ggml_nelements(op->src[0]) == 2048 && ggml_nelements(op->src[1]) == 256 &&
        op->type == GGML_TYPE_F32 && op->ne[0] == 2048 && ggml_is_vector(op);
}

static void budget_route(ggml_backend_cuda_context & ctx, ggml_tensor * op) {
    ggml_cuda_pool_alloc<int> ids(ctx.pool(),8);
    ggml_cuda_pool_alloc<float> w(ctx.pool(),8);
    budget_order<<<1,256,0,ctx.stream()>>>(static_cast<const float *>(op->src[1]->data),ids.get(),w.get());
    budget_experts(ctx,op,ids.get(),w.get());
}
