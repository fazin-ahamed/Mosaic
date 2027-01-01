#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif
// CPU memory pressure is sampled once per prompt group, never per layer.
static uint32_t mosaic_window_batch(uint32_t ceiling) {
    uint64_t free_mib=0;
    bool stalled=false;
#if defined(_WIN32)
    MEMORYSTATUSEX s{};
    s.dwLength=sizeof(s);
    if (GlobalMemoryStatusEx(&s)) free_mib=s.ullAvailPhys>>20;
#elif defined(__linux__)
    char line[192];
    if (auto *f=std::fopen("/proc/meminfo","r")) {
        unsigned long long kb;
        while (std::fgets(line,sizeof(line),f)) {
            if (std::sscanf(line,"MemAvailable: %llu kB",&kb)==1) {free_mib=kb/1024; break;}
        }
        std::fclose(f);
    }
    if (auto *f=std::fopen("/proc/pressure/memory","r")) {
        double avg;
        while (std::fgets(line,sizeof(line),f))
            if (std::sscanf(line,"full avg10=%lf",&avg)==1) stalled=avg>=0.5;
        std::fclose(f);
    }
#endif
    if (stalled || free_mib<8192) return 128;
    if (ceiling>512 && free_mib>=14336) return std::min(ceiling,1024u);
    return std::min(ceiling,free_mib<12288 ? 256u : 512u);
}
