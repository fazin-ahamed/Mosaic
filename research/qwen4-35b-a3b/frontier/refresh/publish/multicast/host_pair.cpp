// Built separately from nvcc. The CPU operates on the original 66-byte IQ2_XXS
// blocks and the target's already rounded Q8_1 activations.
#include <immintrin.h>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace {
struct Grid {
    long long words[32768];
    Grid() {
        static const uint32_t codes[384]=XXS_CODES;
        const int8_t levels[8]={8,25,43,0,-8,-25,-43,0};
        for (unsigned i=0;i<32768;i++) {
            const unsigned sel=codes[i&255] | codes[256+(i>>8)];
            for (int j=0;j<8;j++)
                reinterpret_cast<int8_t *>(words+i)[j]=levels[(sel>>(4*j))&7];
        }
    }
};

static const Grid grid;

static inline float scale(const unsigned char *p) {
    uint16_t bits;
    memcpy(&bits,p,2);
    return _cvtsh_ss(bits);
}

static inline int dot(const long long *grid,const unsigned char *w,const unsigned char *v) {
    uint32_t ids,signs;
    memcpy(&ids,w,4);
    memcpy(&signs,w+4,4);
    const __m128i rows=_mm_cvtepu8_epi32(_mm_cvtsi32_si128(ids));
    const __m128i masks=_mm_srlv_epi32(_mm_set1_epi32(signs),_mm_setr_epi32(0,7,14,21));
    const __m128i keys=_mm_or_si128(rows,_mm_slli_epi32(_mm_and_si128(masks,_mm_set1_epi32(127)),8));
    const __m256i weight=_mm256_i32gather_epi64(grid,keys,8);
    const __m256i x=_mm256_loadu_si256(reinterpret_cast<const __m256i *>(v+4));
    // Move sign onto bounded weights. abs(-128) is 128 in the unsigned operand.
    const __m256i pairs=_mm256_maddubs_epi16(_mm256_abs_epi8(x),_mm256_sign_epi8(weight,x));
    const __m256i partial=_mm256_madd_epi16(pairs,_mm256_set1_epi16(1));
    __m128i s=_mm_add_epi32(_mm256_castsi256_si128(partial),_mm256_extracti128_si256(partial,1));
    s=_mm_add_epi32(s,_mm_srli_si128(s,8));
    s=_mm_add_epi32(s,_mm_srli_si128(s,4));
    return _mm_cvtsi128_si32(s)*int((signs>>27)|1u)/8;
}

static float project(const long long *grid,const unsigned char *w,const unsigned char *v,const float *scales,bool gate) {
    float a[32]={};
    for(int k=0;k<8;k++) {
        const auto *b=w+k*66;
        const float d=scale(b);
        for(int j=0;j<8;j++) {
            const auto *x=v+(k*8+j)*36;
            const float f=d*scales[k*8+j];
            const float value=float(dot(grid,b+2+8*j,x));
            float &acc=a[(8*k+j)%32];
            acc=gate?std::fma(f,value,acc):acc+f*value;
        }
    }
    for(int step=16;step;step/=2)
        for(int i=0;i<step;i++)a[i]+=a[i+step];
    return a[0];
}
}

// One selected expert. Expand its 64 activation scales once for both projections.
extern "C" void mosaic_host_pair(const void *up,const void *gate,const void *q8,
                                 unsigned expert,float *pairs) {
    const auto *v=static_cast<const unsigned char *>(q8);
    float scales[64];
    for(int j=0;j<64;j++)scales[j]=scale(v+36*j);
    #pragma omp parallel for schedule(static) num_threads(4)
    for(int i=0;i<1024;i++) {
        const bool g=i>=512;
        const auto *w=static_cast<const unsigned char *>(g?gate:up);
        pairs[i]=project(grid.words,w+(expert*512+(i&511))*528,v,scales,g);
    }
}
