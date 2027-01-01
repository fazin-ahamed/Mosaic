// Portable component probes. No model dispatch or persistent weight expansion.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

// Finite visible scores only. Hints can affect work, never membership.
// Return sorted support with low-ID ties, not MLX's internal reduction order.
extern "C" int screen(const float* scores, int n, int k, float* hint, int* out) {
    if (k<=0 || n<k) return -1;
    std::vector<int> ids;
    auto scan = [&](float cut) {
        ids.clear();
        for (int i=0; i<n; ++i) {
            if (!std::isfinite(scores[i])) return false;
            if (scores[i]>=cut) ids.push_back(i);
        }
        return true;
    };
    int pass = 0;
    const int limit = std::max(4*k,256);
    if (std::isfinite(*hint) && !scan(*hint)) return -1;
    if (int(ids.size())<k || int(ids.size())>limit) {
        pass = 1;
        int m = std::min(256,n);
        std::vector<float> sample(m);
        for (int i=0; i<m; ++i) {
            sample[i] = scores[(int64_t(i)*n+n/2)/m];
            if (!std::isfinite(sample[i])) return -1;
        }
        auto it = sample.end()-std::min(m,int(std::ceil(1.65*k*m/n)));
        std::nth_element(sample.begin(),it,sample.end());
        if (!scan(*it)) return -1;
    }
    if (int(ids.size())<k || int(ids.size())>limit) {
        pass = 2;
        ids.resize(n);
        for (int i=0; i<n; ++i) ids[i] = i;
    }
    auto better = [&](int a, int b) {
        return scores[a]==scores[b] ? a<b : scores[a]>scores[b];
    };
    std::nth_element(ids.begin(),ids.begin()+k-1,ids.end(),better);
    *hint = scores[ids[k-1]];
    std::sort(ids.begin(),ids.begin()+k);
    std::copy_n(ids.begin(),k,out);
    return pass;
}

// IQ1_S, little endian. Decode each grid vector once across up to eight rows.
// The caller supplies the original binary16 scales exactly converted to FP32.
// With a null int8 input, preserve the input and use ordered FP32 accumulation.
extern "C" void packed(const uint8_t* w, const int8_t* grid, const float* scales,
                       const float* x, const int8_t* q, const float* xs,
                       int rows, int cols, int batch, int32_t* dots, float* y) {
    const int blocks = cols/256;
    for (int row=0; row<rows; ++row) {
        float sums[8] = {};
        for (int b=0; b<blocks; ++b) {
            const int wi = row*blocks+b;
            const uint8_t* p = w+wi*50;
            int32_t partial[8] = {};
            for (int g=0; g<8; ++g) {
                const int h = p[34+2*g] | (int(p[35+2*g])<<8);
                const int mul = 2*((h>>12)&7)+1, delta = h&32768 ? -1 : 1;
                for (int j=0; j<4; ++j) {
                    const int id = p[2+4*g+j] | (((h>>(3*j))&7)<<8);
                    for (int l=0; l<8; ++l) {
                        const int v = mul*(8*grid[8*id+l]+delta);
                        const int col = b*256+32*g+8*j+l;
                        if (q) {
                            for (int t=0; t<batch; ++t) partial[t] += v*q[t*cols+col];
                        } else {
                            const float weight = (0.125f*v)*scales[wi];
                            for (int t=0; t<batch; ++t) sums[t] += weight*x[t*cols+col];
                        }
                    }
                }
            }
            if (q) for (int t=0; t<batch; ++t) {
                dots[(t*rows+row)*blocks+b] = partial[t];
                sums[t] += scales[wi]*xs[t*blocks+b]*partial[t]*0.125f;
            }
        }
        for (int t=0; t<batch; ++t) y[t*rows+row] = sums[t];
    }
}
