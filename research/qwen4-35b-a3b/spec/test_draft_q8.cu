#include "draft_q8.cuh"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
using B=__nv_bfloat16;
#define CHECK(expr) do { if(!(expr)){fprintf(stderr,"check failed at line %d\n",__LINE__);exit(1);} }while(0)

struct Sample {
    B *src;
    draft8::Matrix matrix;
    std::vector<int> q;
    std::vector<float> scale;
    Sample(int n,std::mt19937 &gen):q(n),scale(n/128) {
        std::vector<B> input(n);
        for(int i=0;i<n;i++) {
            int g=i/128;
            scale[g]=g%13 ? (g%3==0 ? .25f:.5f):0.f;
            float f=i%128==0 ? (g%2 ? 127.f:-127.f):float(int(gen()%505)-252)*.5f;
            input[i]=f*scale[g];
            q[i]=scale[g] ? int(nearbyintf(f)):0;
        }
        CHECK(!cudaMalloc(&src,n*sizeof(B)));
        CHECK(!cudaMalloc(&matrix.words,n));
        CHECK(!cudaMalloc(&matrix.scales,scale.size()*sizeof(float)));
        CHECK(!cudaMemcpy(src,input.data(),n*sizeof(B),cudaMemcpyHostToDevice));
        draft8::encode(src,matrix,n);
        std::vector<int8_t> bytes(n);
        std::vector<float> got(scale.size());
        CHECK(!cudaMemcpy(bytes.data(),matrix.words,n,cudaMemcpyDeviceToHost));
        CHECK(!cudaMemcpy(got.data(),matrix.scales,scale.size()*sizeof(float),cudaMemcpyDeviceToHost));
        CHECK(got==scale);
        for(int i=0;i<n;i++) CHECK(q[i]==bytes[(i/128)*128+(i%32)*4+(i%128)/32]);
    }
    ~Sample(){ cudaFree(src); cudaFree(matrix.words); cudaFree(matrix.scales); }
};
int main(){
    std::mt19937 gen(870);
    constexpr int columns=27;
    B *y;
    CHECK(!cudaMalloc(&y,8*columns*sizeof(B)));
    for(int width:{128,2048,6144}){
        Sample w(width*columns,gen),x(width*8,gen);
        for(int rows=1;rows<=8;rows++){
            CHECK(!draft8::multiply(w.matrix,x.matrix,y,rows,columns,width));
            B result[columns*8];
            CHECK(!cudaMemcpy(result,y,columns*rows*sizeof(B),cudaMemcpyDeviceToHost));
            for(int r=0;r<rows;r++) for(int c=0;c<columns;c++){
                double ref=0;
                for(int i=0;i<width;i++){
                    int a=c*width+i,b=r*width+i;
                    ref+=w.q[a]*x.q[b]*w.scale[a/128]*x.scale[b/128];
                }
                CHECK(float(result[r*columns+c])==float(B(float(ref))));
            }
        }
        CHECK(draft8::multiply(w.matrix,x.matrix,y,9,columns,width)<0);
    }
    CHECK(!cudaFree(y));
    puts("Q8 pack, integer dot and BF16 results passed for 24 shapes");
}
