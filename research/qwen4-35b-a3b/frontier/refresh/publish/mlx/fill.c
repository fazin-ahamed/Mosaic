// Synchronous fork/join. Every destination slot belongs to exactly one miss.
#include <stdint.h>
#include <string.h>
#ifdef __APPLE__
#include <dispatch/dispatch.h>
#endif
#include "routes/plane.h"
typedef struct { const Plane *planes; const uint32_t *jobs; size_t first, width; } Batch;
static void copy_projection(void *ctx, size_t task) {
    const Batch *b=ctx;
    const uint32_t *job=b->jobs+2*(task/b->width);
    const Plane *p=b->planes+3*(b->first+task%b->width);
    for(int i=0;i<3;i++,p++)
        memcpy(p->dst+job[1]*p->dst_stride,p->src+job[0]*p->stride,p->stride);
}
void mosaic_fill_strided(const Plane *planes,const uint32_t *jobs,size_t count,size_t first,size_t width) {
    Batch batch={planes,jobs,first,width};
#ifdef __APPLE__
    dispatch_apply_f(count*width,DISPATCH_APPLY_AUTO,&batch,copy_projection);
#else
    for(size_t i=0;i<count*width;i++)copy_projection(&batch,i);
#endif
}

// One 72-byte affine Q4 row. Leave all numerical work to MLX.
typedef struct { const uint8_t *w, *s, *b; size_t rows; } Head;
typedef struct { int64_t tag; uint8_t w[64], s[4], b[4]; } Entry;
_Static_assert(sizeof(Entry)==80, "Mismatch with Python row cache");
int mosaic_lookup_lru(const Head *heads, Entry *cache, uint8_t *next, const int64_t *ids, size_t count,
                  uint8_t *w, uint8_t *s, uint8_t *b) {
    for (size_t i=0; i<count; ++i) {
        const size_t h=i%16;
        const Head *p=heads+h;
        const int64_t id=ids[i];
        if (id<0 || (uint64_t)id>=p->rows) return -1;
        // Keep payloads in place. Only a victim byte changes on an alternate hit.
        const size_t set=128*h+(id&127);
        Entry *pair=cache+2*set;
        const unsigned way=pair[0].tag==id+1 ? 0 : pair[1].tag==id+1 ? 1 : next[set];
        next[set]=1-way;
        Entry *e=pair+way;
        if (e->tag!=id+1) {
            memcpy(e->w,p->w+64*id,64);
            memcpy(e->s,p->s+4*id,4);
            memcpy(e->b,p->b+4*id,4);
            e->tag=id+1;
        }
        memcpy(w+64*i,e->w,64);
        memcpy(s+4*i,e->s,4);
        memcpy(b+4*i,e->b,4);
    }
    return 0;
}
