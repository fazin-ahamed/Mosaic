#include "native_swap.h"

// Exclusive, non-overlapping RAM/device pairs. Consume each old value
// before writing its replacement. Use both directions of PCIe together.
static __global__ void exchange_packets(const NativeSwap *jobs) {
    const NativeSwap job=jobs[blockIdx.y];
    auto *a=reinterpret_cast<uint4 *>(job.ram);
    auto *b=reinterpret_cast<uint4 *>(job.gpu);
    for(unsigned i=blockIdx.x*blockDim.x+threadIdx.x;i<job.bytes/sizeof(uint4);i+=gridDim.x*blockDim.x){
        const uint4 incoming=a[i], outgoing=b[i];
        b[i]=incoming;
        a[i]=outgoing;
    }
}

cudaError_t native_swap(NativeSwap *scratch,const NativeSwap *list,int count) {
    if(!count) return cudaSuccess;
    auto rc=cudaMemcpy(scratch,list,sizeof(*list)*count,cudaMemcpyHostToDevice);
    if(rc!=cudaSuccess) return rc;
    exchange_packets<<<dim3(64,count),256>>>(scratch);
    return cudaGetLastError();
}
