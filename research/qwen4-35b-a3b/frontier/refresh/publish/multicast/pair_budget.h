#pragma once

// Single-sequence experiment. These thresholds limit new admissions, never cancel an output.
struct mosaic_pair_budget {
    unsigned packets=0, jobs=0, late=0, streak=0, empty=0;
    unsigned long long cpu_us=0;
    bool active() const { return streak<2 && empty<8; }
    void observe(bool worked,bool gpu_done,unsigned long long us) {
        ++packets;
        if(!worked){++empty;return;}
        empty=0;
        ++jobs;
        cpu_us+=us;
        if(gpu_done || us>100){++late;++streak;}
        else streak=0;
    }
};
