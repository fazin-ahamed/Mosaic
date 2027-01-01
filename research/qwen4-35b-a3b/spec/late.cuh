// One row of CTAs per token, one stripe per CTA. A duplicate across
// rows always belongs to its lowest slot. Each owner stages once.
static __global__ void ff_missing(int layer, const block_q8_1 *x, float *h,
                                  const Expert *table, const int *ids,
                                  Trial info, char *buf, Expert *slots) {
    const int rows=gridDim.y, tile=blockIdx.x, lane=threadIdx.x;
    unsigned pending=ids[16*rows+blockIdx.y];
    while (pending) {
        const int owner=blockIdx.y*8+__ffs(pending)-1;
        pending&=pending-1;
        const int id=ids[owner];
        unsigned peers=__ballot_sync(0xffffffff,lane<8*rows && ids[lane]==id);
        if (__ffs(peers)-1!=owner) continue;
        Expert e=table[id];
        if (!e.gate) __trap();
        ff_trial_stripe(info,e,buf,owner,tile,layer);
        while (peers) {
            const int slot=__ffs(peers)-1;
            peers&=peers-1;
            if (!tile && !lane && !threadIdx.y) slots[slot]=e;
            budget_gu_row<true>(&e,nullptr,x,h,slot,tile*8+threadIdx.y);
            // budget_gu_row uses CTA-local selector scratch.
            __syncthreads();
        }
    }
}
