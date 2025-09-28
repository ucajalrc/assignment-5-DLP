#include <immintrin.h>
#include <vector>
#include <chrono>
#include <iostream>

int main() {
    size_t n = 100000000;   // 100M elements
    float a = 2.0f;
    std::vector<float> x(n, 1.0f), y(n, 2.0f);

    __m256 a_vec = _mm256_set1_ps(a);  // broadcast a into AVX register

    auto start = std::chrono::high_resolution_clock::now();
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 xv = _mm256_loadu_ps(&x[i]);  // load 8 floats
        __m256 yv = _mm256_loadu_ps(&y[i]);
        __m256 res = _mm256_fmadd_ps(a_vec, xv, yv); // a*x + y
        _mm256_storeu_ps(&y[i], res);
    }
    // cleanup for leftover elements
    for (; i < n; i++) {
        y[i] = a * x[i] + y[i];
    }
    auto end = std::chrono::high_resolution_clock::now();

    std::chrono::duration<double> diff = end - start;
    std::cout << "AVX time: " << diff.count() << " s\n";
    std::cout << "y[n-1] = " << y[n-1] << "\n";
}
