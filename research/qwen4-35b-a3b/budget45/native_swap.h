#pragma once
#include <cuda_runtime.h>

struct NativeSwap {
    char *ram, *gpu;
    size_t bytes;
};
cudaError_t native_swap(NativeSwap *scratch,const NativeSwap *list,int count);
