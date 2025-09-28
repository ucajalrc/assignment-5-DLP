// loop_parallel.cpp
#include <iostream>
#include <vector>
#include <chrono>
#include <omp.h>

// SAXPY: y[i] = a*x[i] + y[i]
int main() {
    const int N = 100000000;
    float a = 2.0f;
    std::vector<float> x(N, 1.0f);
    std::vector<float> y(N, 2.0f);

    auto start = std::chrono::high_resolution_clock::now();

    #pragma omp parallel for
    for (int i = 0; i < N; i++) {
        y[i] = a * x[i] + y[i];
    }

    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> diff = end - start;

    std::cout << "OpenMP Parallel Loop Time: " << diff.count() << " s" << std::endl;
    std::cout << "y[42] = " << y[42] << std::endl;
    return 0;
}
