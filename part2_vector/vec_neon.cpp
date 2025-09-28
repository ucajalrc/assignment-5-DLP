// vec_neon.cpp
// Explicit ARM NEON intrinsics for SAXPY and DOT.
// Build (Apple Silicon): clang++ -O3 -mcpu=apple-m2 -ffast-math -std=c++17 vec_neon.cpp -o vec_neon
#include <arm_neon.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>
#include <algorithm>

struct Args {
    std::string op="saxpy"; // saxpy | dot
    size_t n=100000000;
    int repeats=3;
    float a=2.f;
};
Args parse(int argc, char** argv){
    Args a;
    for (int i=1;i<argc;++i){
        std::string s(argv[i]);
        auto eatS=[&](const char* k, std::string& dst){
            if (s.rfind(k,0)==0){ auto p=s.find('='); dst=(p==std::string::npos && i+1<argc)? argv[++i]: s.substr(p+1); }
        };
        auto eatN=[&](const char* k, size_t& dst){
            if (s.rfind(k,0)==0){ auto p=s.find('='); std::string v=(p==std::string::npos && i+1<argc)? argv[++i]: s.substr(p+1); dst=std::stoull(v);}
        };
        auto eatI=[&](const char* k, int& dst){
            if (s.rfind(k,0)==0){ auto p=s.find('='); std::string v=(p==std::string::npos && i+1<argc)? argv[++i]: s.substr(p+1); dst=std::stoi(v);}
        };
        auto eatF=[&](const char* k, float& dst){
            if (s.rfind(k,0)==0){ auto p=s.find('='); std::string v=(p==std::string::npos && i+1<argc)? argv[++i]: s.substr(p+1); dst=std::stof(v);}
        };
        eatS("--op",a.op); eatN("--n",a.n); eatI("--repeats",a.repeats); eatF("--a",a.a);
    }
    return a;
}

int main(int argc, char** argv){
    Args args = parse(argc, argv);
    printf("NEON op=%s n=%zu repeats=%d a=%g\n",
           args.op.c_str(), args.n, args.repeats, args.a);

    std::vector<float> x(args.n), y(args.n);
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.f,1.f);
    for (size_t i=0;i<args.n;++i){ x[i]=dist(rng); y[i]=dist(rng); }

    double best_ms = 1e300;
    float result_hint = 0.f;

    for (int rep=0; rep<args.repeats; ++rep){
        auto ytmp = y;
        auto t0 = std::chrono::high_resolution_clock::now();
        if (args.op=="saxpy"){
            float32x4_t va = vdupq_n_f32(args.a);
            size_t i=0;
            for (; i+4<=args.n; i+=4){
                float32x4_t vx = vld1q_f32(&x[i]);
                float32x4_t vy = vld1q_f32(&ytmp[i]);
                float32x4_t r  = vmlaq_f32(vy, va, vx); // vy + a*vx
                vst1q_f32(&ytmp[i], r);
            }
            for (; i<args.n; ++i) ytmp[i] = args.a * x[i] + ytmp[i];
            double sum=0; for (int k=0;k<10;++k) sum+=ytmp[k]; result_hint=(float)sum;
        } else { // dot
            float32x4_t acc = vdupq_n_f32(0.f);
            size_t i=0;
            for (; i+4<=args.n; i+=4){
                float32x4_t vx = vld1q_f32(&x[i]);
                float32x4_t vy = vld1q_f32(&y[i]);
                acc = vmlaq_f32(acc, vx, vy);
            }
            float32x2_t low = vget_low_f32(acc);
            float32x2_t high= vget_high_f32(acc);
            float32x2_t sum2= vadd_f32(low, high);
            float sum = vget_lane_f32(sum2,0) + vget_lane_f32(sum2,1);
            for (; i<args.n; ++i) sum += x[i]*y[i];
            result_hint = sum;
        }
        auto t1 = std::chrono::high_resolution_clock::now();
        double ms = std::chrono::duration<double,std::milli>(t1-t0).count();
        best_ms = std::min(best_ms, ms);
    }

    double bytes = (args.op=="saxpy") ? 12.0*args.n : 8.0*args.n;
    double flops = 2.0*args.n;
    double sec = best_ms/1000.0;
    double GBs = bytes/sec/1e9, GF = flops/sec/1e9;

    printf("best_ms=%.3f  GB/s=%.2f  GFLOP/s=%.2f  result_hint=%.4g\n",
           best_ms, GBs, GF, result_hint);
    return 0;
}
