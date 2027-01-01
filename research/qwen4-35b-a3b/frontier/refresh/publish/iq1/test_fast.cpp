// Portable tests of the admission policy and the single-lane shader body.
// The Mac build also dispatches the compiled original and new Metal kernels.
#include "MosaicAdmission.hpp"
#include "metal/abi/Sampling.h"
#include <bit>
#include <cassert>
#include <cstring>
#include <iostream>
#include <numeric>
#include <random>
#if defined(__APPLE__) && defined(__OBJC__)
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#define TEST_METAL 1
#endif
using namespace splash::model;
using std::min;
using std::popcount;
using uint = uint32_t;
using ushort = uint16_t;
constexpr uint N = SPLASH_TARGET_VERIFY_ROWS;
struct Score { float x, y; };
struct Input {
  uint tree_tokens[N];
  SplashTreeRow trees[N];
  Score scores[N];
  uint sizes[1];
  VerifyRowsParams params;
};
struct Output {
  uint tokens[N];
  SplashTreeRow tree[N];
  SplashLaneRows lane_rows[1];
};

// Independently count the selected rows by ranking scores. Traverse children
// in the original proposal order to compute the expected preorder.
Output reference(const Input &x) {
  Output out{};
  uint rank[N];
  std::iota(rank, rank + N, 0);
  std::stable_sort(rank+1, rank+x.sizes[0], [&](uint i,uint j) {return x.scores[i].y > x.scores[j].y;});
  uint count=1;
  while (count < min({x.params.rows,x.params.lane_cap,x.sizes[0]}) && x.scores[rank[count]].y >= x.params.floor) ++count;
  uint next=0;
  auto visit = [&](auto &&self, uint row, ushort parent, uint mask, ushort depth)->void {
    const ushort i=next++;
    mask |= 1u << i;
    out.tokens[i]=x.tree_tokens[row];
    out.tree[i]={mask,parent,depth};
    for(uint child=row+1;child<count;++child)
      if(x.trees[child].parent==row) self(self,child,i,mask,depth+1);
  };
  visit(visit,0,SPLASH_TREE_ROOT,0,0);
  assert(next==count);
  for(uint i=count;i<x.params.rows;++i) {
    out.tokens[i]=x.tree_tokens[0];
    out.tree[i]={0,SPLASH_TREE_ROOT,0};
  }
  out.lane_rows[0]={0,count};
  return out;
}

// Execute the same code with serial SIMD collectives. The first pass gathers
// each thread's rank for the second pass's shuffles.
Output portable(const Input &x) {
  const auto &[tree_tokens,trees,scores,sizes,params]=x;
  Output result{};
  auto &[tokens,tree,lane_rows]=result;
  uint places[N]{};
  auto simd_sum=[&](uint) {
    uint total=0;
    for(uint i=1;i<sizes[0];++i) total+=scores[i].y>=params.floor;
    return total;
  };
  for(int pass=0;pass<2;++pass) for(uint index=0;index<N;++index) {
    uint calls=0;
    const uint active=min({params.rows,params.lane_cap,1u+simd_sum(0)});
    auto simd_shuffle=[&](uint v, ushort from) {
      assert(from<active);
      if(calls++<active) return trees[from].ancestors;
      places[index]=v;
      return pass ? places[from] : 0u;
    };
    auto invoke=[&]() {
#include "single_lane.metal.inc"
    ;
    invoke();
  }
  return result;
}

#ifdef TEST_METAL
void checkMetal(const Input &x,const Output &expected) {
  static id<MTLDevice> device=MTLCreateSystemDefaultDevice();
  static id<MTLCommandQueue> queue=[device newCommandQueue];
  static id<MTLLibrary> lib=[device newLibraryWithURL:[NSURL fileURLWithPath:@"build/splash.metallib"] error:nullptr];
  assert(device && queue && lib);
  auto pipeline=[&](NSString *name) {
    id<MTLFunction> fn=[lib newFunctionWithName:name];
    assert(fn);
    id<MTLComputePipelineState> state=[device newComputePipelineStateWithFunction:fn error:nullptr];
    assert(state && state.threadExecutionWidth>=N);
    return state;
  };
  static id<MTLComputePipelineState> old=pipeline(@"draft_verify_rows");
  static id<MTLComputePipelineState> fast=pipeline(@"mosaic_verify_one");
  for(int k=0;k<2;k++) {
    @autoreleasepool {
      id<MTLBuffer> t=[device newBufferWithLength:sizeof(expected.tokens) options:MTLResourceStorageModeShared];
      id<MTLBuffer> r=[device newBufferWithLength:sizeof(expected.tree) options:MTLResourceStorageModeShared];
      id<MTLBuffer> l=[device newBufferWithLength:sizeof(expected.lane_rows) options:MTLResourceStorageModeShared];
      id<MTLCommandBuffer> b=[queue commandBuffer];
      id<MTLComputeCommandEncoder> e=[b computeCommandEncoder];
      [e setComputePipelineState:(k ? fast : old)];
      [e setBytes:x.tree_tokens length:sizeof(x.tree_tokens) atIndex:0];
      [e setBytes:x.trees length:sizeof(x.trees) atIndex:1];
      [e setBytes:x.scores length:sizeof(x.scores) atIndex:2];
      [e setBytes:x.sizes length:sizeof(x.sizes) atIndex:3];
      [e setBuffer:t offset:0 atIndex:4];
      [e setBuffer:r offset:0 atIndex:5];
      [e setBuffer:l offset:0 atIndex:6];
      [e setBytes:&x.params length:sizeof(x.params) atIndex:7];
      [e dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(N,1,1)];
      [e endEncoding];
      [b commit];
      [b waitUntilCompleted];
      assert(b.status==MTLCommandBufferStatusCompleted);
      assert(!memcmp(t.contents,expected.tokens,x.params.rows*sizeof(uint)));
      assert(!memcmp(r.contents,expected.tree,x.params.rows*sizeof(SplashTreeRow)));
      assert(!memcmp(l.contents,expected.lane_rows,sizeof(expected.lane_rows)));
    }
  }
}
#endif

int main() {
  std::mt19937 gen(7140);
  for(uint i=0;i<50000;++i) {
    Input x{};
    x.params={1,1+i%N,(i/N%2?8u:16u),float(gen()%6)/5};
    x.sizes[0]=1+gen()%N;
    x.trees[0]={1,SPLASH_TREE_ROOT,0};
    x.tree_tokens[0]=gen();
    for(uint r=1;r<x.sizes[0];++r) {
      const ushort parent=i%7==0?0:i%7==1?r-1:gen()%r;
      auto p=x.trees[parent];
      x.trees[r]={p.ancestors|(1u<<r),parent,ushort(p.depth+1)};
      x.scores[r]={0,float(gen()%6)/5};
      x.tree_tokens[r]=gen();
    }
    auto expected=reference(x);
    auto got=portable(x);
    assert(!memcmp(&expected,&got,sizeof(expected)));
#ifdef TEST_METAL
    if(i<1024) checkMetal(x,expected);
#endif
  }
  std::cout<<"50000 portable tree cases passed\n";
#ifdef TEST_METAL
  std::cout<<"1024 original and specialized GPU tree comparisons passed\n";
#endif
  for(uint i=0;i<10000;i++) {
    MosaicAdmission::Counts weights{};
    std::array<float,256> scores{};
    std::array<uint,256> slots{},order{};
    std::array<MosaicAdmission::Pending,256> candidates{};
    for(uint j=0;j<256;j++){
      weights[j]=gen()%100;
      scores[j]=float(gen()%10);
      slots[j]=gen()%2 ? j : UINT32_MAX;
      candidates[j]={j,UINT32_MAX};
      order[j]=j;
    }
    std::shuffle(order.begin(),order.end(),gen);
    auto best=MosaicAdmission::firstMissing(order,scores,slots,UINT32_MAX);
    std::stable_sort(order.begin(),order.end(),[&](uint a,uint b){return scores[a]>scores[b];});
    auto it=std::find_if(order.begin(),order.end(),[&](uint e){return slots[e]==UINT32_MAX;});
    assert(best==(it==order.end()?UINT32_MAX:*it));
    uint n=gen()%257,share=gen()%257,free=gen()%257,live=gen()%(257-n),g=gen()%129;
    auto bypass=MosaicAdmission::guests(std::span(candidates).first(n),weights,live,share,free,g);
    uint pass=0,small=UINT32_MAX,big=0,count=0;
    for(uint j=0;j<n;j++) {
      if(pass<g && (live>=share || !free))++pass;
      else {++live;if(free)--free;}
      if(bypass[j]) {++count;big=std::max(big,weights[j]);}
      else small=std::min(small,weights[j]);
    }
    assert(pass==count && big<=small);
  }
  MosaicWidth width;
  for(uint i=0;i<8;i++){assert(width.rows(8,2,.3f)==8);width.observe(3,8);}
  assert(width.rows(8,2,.3f)==4 && width.rows(8,5,.3f)==8 && width.rows(8,2,0)==8);
  for(uint i=8;i<32;++i)width.observe(3,8);
  assert(width.rows(8,2,.3f)==8);
  width.observe(3,8);
  assert(width.rows(8,2,.3f)==4);
  width.observe(4,4);
  assert(width.rows(8,2,.3f)==8);
  MosaicReadAhead hint;
  uint predictions=0;
  for(uint i=0;i<100;++i) {
    predictions+=!hint.paused();
    hint.observe(false);
  }
  assert(predictions==28);
  hint.observe(true);
  assert(!hint.paused());
  std::cout<<"10000 placement and ranking cases passed, dispatch recovery and prediction backoff passed\n";
}
