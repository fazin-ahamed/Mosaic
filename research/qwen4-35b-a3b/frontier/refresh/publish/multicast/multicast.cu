// Bandwidth fixture only. Replay real routes over synthetic 256 KiB int8 tiles.
#include <cuda_runtime.h>
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <vector>
#include <string>
#define CK(x) do{auto e=(x); if(e!=cudaSuccess){fprintf(stderr,"%s: %s\n",#x,cudaGetErrorString(e));exit(1);}}while(0)
constexpr int N=65536, B=256;
struct Job {int expert; unsigned long long slots;};
__global__ void consume(const int* weights,const Job* jobs,int *out) {
    Job j=jobs[blockIdx.y];
    int index=blockIdx.x*B+threadIdx.x;
    int x=weights[j.expert*N+index];
    for(auto mask=j.slots;mask;mask&=mask-1){
        int s=__ffsll(mask)-1;
        out[s*N+index]=__dp4a(x,0x01010101*(1+s/8),0);
    }
}
int main(int argc,char**argv){
    assert(argc==2);
    std::ifstream in(argv[1]);
    static int routes[3][32][40][8];
    for(int p=0;p<3;p++)for(int t=0;t<32;t++)for(int l=0;l<40;l++){
        int a,b;std::string name,ids;
        assert(in>>a>>b>>name>>ids);
        assert(a==p&&b==t&&name=="ffn_moe_topk-"+std::to_string(l));
        std::replace(ids.begin(),ids.end(),',',' ');
        std::istringstream values(ids);
        for(auto &v:routes[p][t][l]) assert(values>>v && v>=0 && v<256);
    }
    int *h,*w,*out;Job *jobs;
    CK(cudaHostAlloc(&h,256*N*sizeof(int),cudaHostAllocMapped));
    for(unsigned i=0;i<256*N;i++)h[i]=i*2654435761u;
    CK(cudaHostGetDevicePointer(&w,h,0));
    CK(cudaMalloc(&out,64*N*sizeof(int)));CK(cudaMalloc(&jobs,128*sizeof(Job)));
    cudaEvent_t start,stop;CK(cudaEventCreate(&start));CK(cudaEventCreate(&stop));
    for(int width:{3,8}){
        double ms[2]={};int unique=0,packets=0;
        std::vector<int> ref(width*8*N),test(ref.size());
        for(int p=0;p<3;p++)for(int t=0;t+width<=32;t+=width)for(int l:{0,8,16}){
            Job table[128]{};int count=0;
            for(int s=0;s<width*8;s++){
                int e=routes[p][t+s/8][l][s%8];
                table[s]={e,1ull<<s};
                int k=0;while(k<count&&table[64+k].expert!=e)++k;
                if(k==count)table[64+count++]={e,0};
                table[64+k].slots|=1ull<<s;
            }
            CK(cudaMemcpy(jobs,table,sizeof(table),cudaMemcpyHostToDevice));
            auto launch=[&](int m){consume<<<dim3(N/B,m?count:width*8),B>>>(w,jobs+64*m,out);CK(cudaGetLastError());};
            for(int m:{0,1}){
                CK(cudaMemset(out,m?0x5a:0xa5,ref.size()*sizeof(int)));
                launch(m);CK(cudaMemcpy((m?test:ref).data(),out,ref.size()*sizeof(int),cudaMemcpyDeviceToHost));
            }
            assert(ref==test);
            for(int r=0;r<4;r++){
                int m=(r+packets)%2;
                CK(cudaEventRecord(start));launch(m);CK(cudaEventRecord(stop));CK(cudaEventSynchronize(stop));
                float elapsed;CK(cudaEventElapsedTime(&elapsed,start,stop));ms[m]+=elapsed;
            }
            unique+=count;++packets;
        }
        printf("width=%d packets=%d unique=%d slots=%d plain_us=%.2f grouped_us=%.2f ratio=%.3f\n",width,packets,unique,packets*width*8,500*ms[0]/packets,500*ms[1]/packets,ms[0]/ms[1]);
    }
    CK(cudaFreeHost(h));CK(cudaFree(out));CK(cudaFree(jobs));CK(cudaEventDestroy(start));CK(cudaEventDestroy(stop));
}
