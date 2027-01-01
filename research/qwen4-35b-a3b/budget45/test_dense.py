"""Compare the actual fused CUDA router with the pinned ggml bitonic sort.

Run through mosaic_local_run.py. No model weights or responses are needed.
"""
import os
import unittest
from pathlib import Path
import subprocess as sp


@unittest.skipUnless(os.getenv('H2_OUTPUT_DIR'), 'run through scripts/mosaic_local_run.py')
def test_routes():
    out = Path(os.environ['H2_OUTPUT_DIR'])
    build = Path(os.getenv('MSC_BUILD', Path.home()/'Documents/Mosaic-Test/Qwen4-35B-A3B-RTX3060-MSC/build-msc'))
    ggml = build/'llama/ggml'
    ref = (ggml/'src/ggml-cuda/argsort.cu').read_text()
    ref = ref[ref.index('// Bitonic sort implementation'):ref.index('static int next_power_of_2')]
    custom = Path(__file__).with_name('dense.cuh').read_text()
    kernel = custom[custom.index('static __device__ __forceinline__ void budget_order_value'):custom.index('static bool budget_route_supported')]
    test = out/'routes.cu'
    test.write_text('#include <ggml.h>\n#include <cuda_runtime.h>\n#include <cstdio>\n#include <cstring>\n'
                    + ref + kernel + r'''
#define TRY(op) do { auto e=(op); if(e!=cudaSuccess){puts(cudaGetErrorString(e));return 2;} } while(0)
int main() {
    float *x, *w;
    int *all, *top;
    TRY(cudaMallocManaged(&x,256*sizeof(float)));
    TRY(cudaMallocManaged(&w,8*sizeof(float)));
    TRY(cudaMallocManaged(&all,256*sizeof(int)));
    TRY(cudaMallocManaged(&top,8*sizeof(int)));
    unsigned seed=723;
    for(int r=0; r<512; ++r) {
        for(int i=0; i<256; ++i) {
            seed=1664525u*seed+1013904223u;
            switch(r%8) {
                case 0: x[i]=0.0f; break;
                case 1: x[i]=1.f/256; break;
                case 2: x[i]=float((seed>>23)%3); break;
                case 3: x[i]=float(i); break;
                case 4: x[i]=float(255-i); break;
                case 5: x[i]=float(seed>>24)*1.e-12f; break;
                case 6: x[i]=float((i+r)%16); break;
                default: x[i]=float(seed>>8)/16777216.f;
            }
        }
        k_argsort_f32_i32<GGML_SORT_ORDER_DESC><<<1,256,256*sizeof(int)>>>(x,all,256,256);
        budget_order<<<1,256>>>(x,top,w);
        TRY(cudaDeviceSynchronize());
        float s=0;
        for(int j=0;j<8;++j) s+=x[all[j]];
        for(int j=0;j<8;++j) {
            float p=x[all[j]]/fmaxf(s,6.103515625e-5f);
            if (all[j]!=top[j] || memcmp(&p,w+j,sizeof(float))) {
                printf("row %d slot %d: %d %d %a %a\n",r,j,all[j],top[j],p,w[j]);
                return 1;
            }
        }
    }
    puts("512 CUDA route cases matched, including ties and the normalization floor");
    TRY(cudaFree(x)); TRY(cudaFree(w)); TRY(cudaFree(all)); TRY(cudaFree(top));
}
''')
    exe = out/'routes'
    sp.run(['/usr/local/cuda/bin/nvcc','-O3','-std=c++17','-arch=sm_86','-I'+str(ggml/'include'),
            test,'-o',exe],check=True)
    sp.run([exe],check=True)


if __name__ == '__main__':
    test_routes()
