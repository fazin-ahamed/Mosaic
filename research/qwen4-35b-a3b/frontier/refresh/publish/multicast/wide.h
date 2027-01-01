#include <chrono>
// One stream, MTP2 vs MTP3, stratified by the second proposal's logit margin.
struct mosaic_width {
    using clock=std::chrono::steady_clock;
    clock::time_point start;
    struct stats { double tokens=0,ms=0; int n=0; };
    stats history[3][2];
    int bin=-1,arm=0;
    const bool enabled=std::getenv("MOSAIC_WIDE")!=nullptr;
    void begin(){bin=-1;if(enabled)start=clock::now();}
    bool stop(float margin){
        bin=(margin>=1.5f)+(margin>=4.f);
        auto &a=history[bin][0], &b=history[bin][1];
        const int n=a.n+b.n;
        if(n<8 || n%16<2)arm=n%2;
        else arm=b.tokens*a.ms>a.tokens*b.ms;
        return arm==0;
    }
    void observe(int accepted){
        if(bin<0)return;
        double ms=std::chrono::duration<double,std::milli>(clock::now()-start).count();
        auto &s=history[bin][arm];
        if(ms>0 && ms<1000){
            s.tokens=.95*s.tokens+1+accepted;
            s.ms=.95*s.ms+ms;
            s.n++;
        }
        bin=-1;
    }
    ~mosaic_width(){
        if(enabled)for(int i=0;i<3;i++)
            std::fprintf(stderr,"Mosaic width bin %d MTP2 %d MTP3 %d\n",i,history[i][0].n,history[i][1].n);
    }
};
