// One IQ2_XS down slot on the CPU. Match the CUDA integer divisions and XOR tree.
static void mosaic_cpu_down(const block_iq2_xs *w,const block_q8_1 *v,float *out){
    static const uint32_t codes[640]=XS_CODES;
    static const int grid[8]={8,25,43,0,-8,-25,-43,0};
    for(int row=0;row<2048;row++){
        float a[16];
        for(int lane=0;lane<16;lane++){
            const auto &b=w[2*row+lane/8];
            const int i=lane%8;
            int sums[2]={};
            for(int k=0;k<4;k++){
                unsigned code=b.qs[4*i+k];
                unsigned sel=codes[code&511] | codes[512+(code>>9)];
                for(int j=0;j<8;j++)
                    sums[k/2]+=grid[(sel>>(4*j))&7]*int(v[lane].qs[8*k+j]);
            }
            const int s=b.scales[i];
            const int dot=(sums[0]*(s&15)+sums[1]*(s>>4)+(sums[0]+sums[1])/2)/4;
            a[lane]=(__half2float(b.d)*__low2float(v[lane].ds))*float(dot);
        }
        for(int step=8;step;step/=2)for(int j=0;j<step;j++)a[j]+=a[j+step];
        out[row]=a[0];
    }
}
