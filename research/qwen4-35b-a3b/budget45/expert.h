#pragma once
// A table entry points into the sole packed device allocation. Null = absent.
struct Expert {
    const char * gate;
    const char * up;
    const char * down;
    int gu_type, down_type;
};
using Prepare = const Expert * (*)(int layer, int rows, const int * ids,
                                  const float * weights, cudaStream_t stream);
extern "C" void budget_register(Prepare callback);

// The next token depends on committed debt, the current router and nothing
// from subsequent layers. The GPU can select before the host updates usage.
struct Candidate {
    Expert weights;
    double debt, cost;  // debt < 0 means present. Cost is prior mass per byte.
    int bytes, gpu;
};
struct Decision { int id[8]; float prob[8]; int used[8], exchanged[8]; };
struct Control {
    Candidate bank[40][256];
    int slack[40], stride[40];
    int frozen;
    Decision result[40];
};
extern "C" void budget_control(Control *device);
extern "C" bool budget_trial_active();
struct Routes { int id[128*8]; float prob[128*8]; };
struct Trial { Routes *routes; const char *host; size_t bytes; };
extern "C" void budget_trial_capture(Trial trial);
extern "C" bool budget_can_capture();
