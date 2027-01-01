// Compile against the generated file containing selectors from the pinned source.
#include <host_pair.cpp>
#include "pair_budget.h"
#include <cassert>
#include <random>
int main(){
    mosaic_pair_budget b;
    b.observe(true,true,20);
    b.observe(true,false,100);
    b.observe(true,false,101);
    assert(b.active() && b.jobs==3 && b.late==2 && b.cpu_us==221);
    b.observe(true,true,50);
    assert(!b.active());
    b={};
    for(int i=0;i<8;i++)b.observe(false,false,0);
    assert(!b.active() && !b.jobs);
    std::mt19937 rng(42);
    for(int n=0;n<4096;n++){
        unsigned char w[8],x[36];
        for(auto &b:w)b=rng();
        for(auto &b:x)b=n%3?rng():128;
        uint32_t bits;
        memcpy(&bits,w+4,4);
        int sum=0;
        for(int k=0;k<4;k++){
            const int key=w[k]+256*((bits>>(7*k))&127);
            const auto *a=reinterpret_cast<const int8_t *>(grid.words+key);
            for(int j=0;j<8;j++)sum+=int(a[j])*int(int8_t(x[4+8*k+j]));
        }
        assert(dot(grid.words,w,x)==sum*int((bits>>27)|1)/8);
    }
}
