#pragma once
#include <stddef.h>
#include <stdint.h>
typedef struct { const unsigned char *src; unsigned char *dst; size_t stride, dst_stride; } Plane;
#ifdef __cplusplus
extern "C"
#endif
void mosaic_fill_strided(const Plane *, const uint32_t *, size_t, size_t, size_t);
