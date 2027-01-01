// Standalone differential harness. The generated header contains the pinned
// CUDA Q4_0 encoder from cpy-utils.cuh, without bringing in the full graph.
#include "palisade.cuh"
#include <cassert>
#include <cstdio>
#include <vector>
#include <cmath>
#include <cstring>
static constexpr int QK4_0=32;
struct block_q4_0 { half d; uint8_t qs[16]; };
#include "native-q4.cuh"
#define GPU(call) do { cudaError_t e_=(call); if(e_!=cudaSuccess) {fprintf(stderr,"%s at %d\n",cudaGetErrorString(e_),__LINE__); abort();} } while(0)

template<class T> T *managed(int64_t n) {
    T *p; GPU(cudaMallocManaged(&p,n*sizeof(T))); return p;
}
static __global__ void compare(const PalValue *in, float *values, half *h, float *pair, int n) {
    int r=blockIdx.x;
    if(r>=n) return;
    int j=threadIdx.x;
    if(j<64) {
        pal_vec<float,4>(in+r,values+256*r+4*j,4*j);
        pal_vec<half,4>(in+r,h+256*r+4*j,4*j);
    }
    float2 v;
    pal_pair(in,r,j,v);
    pair[r*256+j]=v.x;
    pair[r*256+j+128]=v.y;
}

static void check_readers(PalValue *in,int n) {
    auto a=managed<float>(n*256), b=managed<float>(n*256);
    auto h=managed<half>(n*256);
    compare<<<n,128>>>(in,a,h,b,n);
    GPU(cudaDeviceSynchronize());
    for(int r=0;r<n;r++) for(int i=0;i<256;i++) {
        int m=in[r].header[i/32], z=m>>11;
        uint16_t bits=(m&2047)<<4;
        half scale; memcpy(&scale,&bits,2);
        int v=in[r].codes[(i/32)*16+i%16];
        int j=256*r+i;
        float expected=float(scale)*float((i%32>=16?v>>4:v&15)-z);
        assert(a[j]==expected && b[j]==expected && float(h[j])==float(half(expected)));
    }
    GPU(cudaFree(a)); GPU(cudaFree(b)); GPU(cudaFree(h));
}
static __global__ void q4(const float *in, block_q4_0 *out) {
    int id=8*blockIdx.x+threadIdx.x;
    quantize_f32_q4_0_block(in+id*32,out+id);
}
static __global__ void limit_test() {
    assert(pal_header(0,0)==1 && pal_header(65504,31)==(0x7be|(31<<11)));
}

int main(int argc,char **argv) {
    assert(argc==3);
    int n=atoi(argv[1]);
    auto x=managed<float>(n*256);
    FILE *f=fopen(argv[2],"rb");
    assert(f && fread(x,sizeof(float)*256,n,f)==size_t(n));
    fclose(f);
    auto p=managed<PalValue>(n+1);
    auto index=managed<int64_t>(n);
    auto idx=managed<int>(n);
    auto bad=managed<int>(1);
    *bad=0;
    for(int i=0;i<n;i++) index[i]=idx[i]=n-i;
    memset(p,0x55,sizeof(PalValue));
    limit_test<<<1,1>>>();
    pal_set_rows<<<n,256>>>(x,256,index,p,n+1,bad);
    GPU(cudaDeviceSynchronize());
    assert(!*bad);
    check_readers(p+1,n);
    std::vector<PalValue> ordered(n);
    for(int i=0;i<n;i++) ordered[i]=p[n-i];
    f=fopen("packed.bin","wb"); assert(f && fwrite(ordered.data(),sizeof(PalValue),n,f)==size_t(n)); fclose(f);
    auto ref=managed<block_q4_0>(8*n);
    q4<<<n,8>>>(x,ref);
    GPU(cudaDeviceSynchronize());
    f=fopen("native-q4.bin","wb"); assert(f && fwrite(ref,144,n,f)==size_t(n)); fclose(f);

    // Change block widths and write non-consecutive destinations. Neither a
    // repeated write nor a short tail may change an untouched cache row.
    for(int width=1;width<=8;width++) {
        memset(p+1,0,n*sizeof(PalValue));
        for(int off=0;off<n;off+=width) {
            int count=std::min(width,n-off);
            pal_set_rows<<<count,256>>>(x+off*256,256,idx+off,p,n+1,bad);
        }
        GPU(cudaDeviceSynchronize());
        for(int i=0;i<n;i++) assert(!memcmp(&ordered[i],&p[n-i],144));
        for(int j=0;j<144;j++) assert(((unsigned char*)p)[j]==0x55);
        assert(!*bad);
    }
    // Test the actual two-head scatter with padding between source rows.
    constexpr int stride=544;
    auto padded=managed<float>(8*stride);
    auto dual=managed<PalValue>(18);
    assert(n>=16);
    for(int t=0;t<8;t++) {
        memcpy(padded+t*stride,x+t*512,512*sizeof(float));
        idx[t]=1+((3*t)%8);
    }
    for(int width=1;width<=8;width++) {
        memset(dual,0x55,18*sizeof(PalValue));
        pal_set_rows<<<dim3(width,2),256>>>(padded,stride,idx,dual,9,bad);
        GPU(cudaDeviceSynchronize());
        assert(!*bad);
        for(int t=0;t<8;t++) {
            const auto row=dual+2*idx[t];
            if(t<width) assert(!memcmp(&ordered[2*t],row,288));
            else for(int j=0;j<288;j++) assert(((unsigned char*)row)[j]==0x55);
        }
    }
    for(int invalid : {-1,n+1}) {
        *bad=0; idx[0]=invalid;
        pal_set_rows<<<1,256>>>(x,256,idx,p,n+1,bad);
        GPU(cudaDeviceSynchronize()); assert(*bad);
    }
    idx[0]=1;
    for(float v : {NAN,INFINITY,-INFINITY}) {
        *bad=0; x[31]=v;
        pal_set_rows<<<1,256>>>(x,256,idx,p,n+1,bad);
        GPU(cudaDeviceSynchronize()); assert(*bad);
    }

    // Every positive representable encoder scale and all 32 stored centers.
    int total=0x7be*32/8;
    auto table=managed<PalValue>(total);
    for(int i=0;i<total;i++) {
        for(int j=0;j<8;j++) {
            int k=8*i+j;
            table[i].header[j]=((k%32)<<11)|(1+k/32);
        }
        for(int j=0;j<128;j++) table[i].codes[j]=uint8_t((j%16)|((15-j%16)<<4));
    }
    check_readers(table,total);
    printf("%d groups checked with all scale/center combinations, writers 1..8, rejects OK\n",total*8);
}
