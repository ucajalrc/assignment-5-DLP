// vec_demo.cpp (fixed)
// Demonstrates Data-Level Parallelism (DLP) via scalar vs auto-vectorized code.
// Kernels: SAXPY (y = a*x + y) and DOT (sum(x*y)).
// Build (Apple Silicon): clang++ -O3 -ffast-math -mcpu=apple-m2 -std=c++17 vec_demo.cpp -o vec_demo
// Build (x86):           clang++ -O3 -ffast-math -march=native -std=c++17 vec_demo.cpp -o vec_demo
// Run examples:
//   ./vec_demo --mode=scalar  --op=saxpy --n=100000000 --repeats=3
//   ./vec_demo --mode=autovec --op=dot   --n=100000000 --repeats=3

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#if defined(__GNUC__) || defined(__clang__)
#define ASSUME_ALIGNED(ptr, bytes) __builtin_assume_aligned((ptr), (bytes))
#else
#define ASSUME_ALIGNED(ptr, bytes) (ptr)
#endif

template<typename T>
struct AlignedVec {
    std::vector<T> buf;
    explicit AlignedVec(size_t n) : buf(n) {}
    T* data() { return buf.data(); }
    const T* data() const { return buf.data(); }
    size_t size() const { return buf.size(); }
};

struct Args {
    std::string mode = "autovec"; // scalar | autovec
    std::string op   = "saxpy";   // saxpy | dot
    size_t n         = 100000000; // elements
    int repeats      = 3;         // timed repetitions
    float a          = 2.0f;      // saxpy scalar
};

Args parse(int argc, char** argv) {
    Args args;
    for (int i = 1; i < argc; ++i) {
        std::string s(argv[i]);
        auto eatS = [&](const char* k, std::string& dst) {
            if (s.rfind(k,0)==0) {
                auto p = s.find('=');
                if (p!=std::string::npos) dst = s.substr(p+1);
                else if (i+1<argc) dst = argv[++i];
            }
        };
        auto eatU = [&](const char* k, size_t& dst) {
            if (s.rfind(k,0)==0) {
                auto p = s.find('=');
                std::string v = (p!=std::string::npos) ? s.substr(p+1) : ((i+1<argc)? argv[++i] : "0");
                dst = static_cast<size_t>(std::stoull(v));
            }
        };
        auto eatI = [&](const char* k, int& dst) {
            if (s.rfind(k,0)==0) {
                auto p = s.find('=');
                std::string v = (p!=std::string::npos) ? s.substr(p+1) : ((i+1<argc)? argv[++i] : "0");
                dst = std::stoi(v);
            }
        };
        auto eatF = [&](const char* k, float& dst) {
            if (s.rfind(k,0)==0) {
                auto p = s.find('=');
                std::string v = (p!=std::string::npos) ? s.substr(p+1) : ((i+1<argc)? argv[++i] : "0");
                dst = std::stof(v);
            }
        };
        eatS("--mode", args.mode);
        eatS("--op",   args.op);
        eatU("--n",    args.n);
        eatI("--repeats", args.repeats);
        eatF("--a",    args.a);
    }
    return args;
}

// Scalar reference kernels
void saxpy_scalar(float a, const float* x, float* y, size_t n) {
    for (size_t i=0;i<n;++i) y[i] = a*x[i] + y[i];
}

float dot_scalar(const float* x, const float* y, size_t n) {
    double sum = 0.0;
    for (size_t i=0;i<n;++i) sum += static_cast<double>(x[i]) * y[i];
    return static_cast<float>(sum);
}

// Auto-vectorization-friendly kernels
void saxpy_autovec(float a, const float* x_in, float* y_in, size_t n) {
    const float* x = (const float*)ASSUME_ALIGNED(x_in, 64);
    float* y = (float*)ASSUME_ALIGNED(y_in, 64);
    // Enable vectorization/interleaving; no reduction here.
    #if defined(__clang__)
    #pragma clang loop vectorize(enable) interleave(enable)
    #endif
    #if defined(__GNUC__) && !defined(__clang__)
    #pragma GCC ivdep
    #endif
    for (size_t i=0;i<n;++i) {
        y[i] = a*x[i] + y[i];
    }
}

float dot_autovec(const float* x_in, const float* y_in, size_t n) {
    const float* x = (const float*)ASSUME_ALIGNED(x_in, 64);
    const float* y = (const float*)ASSUME_ALIGNED(y_in, 64);
    double sum = 0.0;

    // Hint vectorization without a reduction clause (Clang will still vectorize reductions at -O3).
    #if defined(__clang__)
    #pragma clang loop vectorize(enable) interleave(enable)
    #endif
    #if defined(__GNUC__) && !defined(__clang__)
    #pragma GCC ivdep
    #endif
    for (size_t i=0;i<n;++i) {
        sum += (double)x[i]*y[i];
    }
    return static_cast<float>(sum);
}

int main(int argc, char** argv) {
    Args args = parse(argc, argv);
    std::cout << "mode="<<args.mode<<" op="<<args.op<<" n="<<args.n
              <<" repeats="<<args.repeats<<" a="<<args.a<<"\n";

    AlignedVec<float> X(args.n), Y(args.n);
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.f, 1.f);
    for (size_t i=0;i<args.n;++i) {
        X.buf[i] = dist(rng);
        Y.buf[i] = dist(rng);
    }

    // Warm-up
    if (args.op=="saxpy") saxpy_scalar(args.a, X.data(), Y.data(), args.n);
    else (void)dot_scalar(X.data(), Y.data(), args.n);

    bool scalar = (args.mode=="scalar");
    double best_ms = 1e300;
    float last_result = 0.f;

    for (int r=0; r<args.repeats; ++r) {
        AlignedVec<float> Ytmp = Y;
        auto t0 = std::chrono::high_resolution_clock::now();
        if (args.op=="saxpy") {
            if (scalar) saxpy_scalar(args.a, X.data(), Ytmp.data(), args.n);
            else        saxpy_autovec(args.a, X.data(), Ytmp.data(), args.n);
            double sum=0; for (int k=0;k<10 && k<(int)args.n;++k) sum+=Ytmp.buf[k];
            last_result = (float)sum;
        } else {
            last_result = scalar ? dot_scalar(X.data(), Y.data(), args.n)
                                 : dot_autovec(X.data(), Y.data(), args.n);
        }
        auto t1 = std::chrono::high_resolution_clock::now();
        double ms = std::chrono::duration<double,std::milli>(t1-t0).count();
        best_ms = std::min(best_ms, ms);
    }

    double bytes = (args.op=="saxpy") ? 12.0 * args.n : 8.0 * args.n;
    double flops = 2.0 * args.n;
    double sec = best_ms / 1000.0;
    double GBs = bytes / sec / 1e9;
    double GFLOPs = flops / sec / 1e9;

    std::cout << "best_ms="<<best_ms
              << "  GB/s="<<GBs
              << "  GFLOP/s="<<GFLOPs
              << "  result_hint="<<last_result << "\n";
    return 0;
}
