#include "draft_top.cuh"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#define GPU(call) do { auto err=(call); if(err!=cudaSuccess) { \
    fprintf(stderr,"%d: %s\n",__LINE__,cudaGetErrorString(err)); return 1; } } while(0)

int main() {
    std::mt19937 rng(109);
    int tests=0;
    for(int width: {16,17,255,256,257,4095,4097,49152,65536,248320}) {
        constexpr int n=7;
        std::vector<float> input(n*width);
        for(int i=0;i<width;i++) {
            input[i]=float(int(rng()%131)-65);
            input[width+i]=i%2 ? -0.f : 0.f;
            input[2*width+i]=-float(i%256);
            input[3*width+i]=float(i);
            input[4*width+i]=float(int(rng()));
            input[5*width+i]=i<16 ? float(i) : NAN;
            input[6*width+i]=i%32 ? -INFINITY : float(i);
        }
        float *dev;
        DraftPick *a,*b;
        GPU(cudaMalloc(&dev,n*width*sizeof(float)));
        GPU(cudaMalloc(&a,n*draft_scratch(width)*sizeof(DraftPick)));
        GPU(cudaMalloc(&b,n*draft_scratch(draft_scratch(width))*sizeof(DraftPick)));
        GPU(cudaMemcpy(dev,input.data(),n*width*sizeof(float),cudaMemcpyHostToDevice));
        for(int rows: {1,2,3,4,5,6,7}) {
            DraftPick got[n*16];
            auto result=draft_top16(dev,a,b,rows,width);
            GPU(cudaMemcpy(got,result,rows*16*sizeof(DraftPick),cudaMemcpyDeviceToHost));
            for(int j=0;j<rows;j++) {
                std::vector<DraftPick> ref;
                for(int i=0;i<width;i++) {
                    float v=input[j*width+i];
                    if(v>-INFINITY) ref.push_back({v,i});
                }
                ref.resize(ref.size()+16,{-INFINITY,INT_MAX});
                std::partial_sort(ref.begin(),ref.begin()+16,ref.end(),[](DraftPick x,DraftPick y){
                    return x.score==y.score ? x.id<y.id : x.score>y.score;
                });
                for(int k=0;k<16;k++){
                    auto v=got[j*16+k];
                    assert(v.id==ref[k].id && v.score==ref[k].score &&
                           std::signbit(v.score)==std::signbit(ref[k].score));
                }
                tests++;
            }
        }
        GPU(cudaFree(dev)); GPU(cudaFree(a)); GPU(cudaFree(b));
    }
    printf("%d GPU rows matched reference IDs and scores\n",tests);
}
