#include <vector>
#include <chrono>
#include <iostream>

int main() {
    size_t n = 100000000;   // 100M elements
    float a = 2.0f;
    std::vector<float> x(n, 1.0f), y(n, 2.0f);

    auto start = std::chrono::high_resolution_clock::now();
    for (size_t i = 0; i < n; i++) {
        y[i] = a * x[i] + y[i];
    }
    auto end = std::chrono::high_resolution_clock::now();

    std::chrono::duration<double> diff = end - start;
    std::cout << "Scalar time: " << diff.count() << " s\n";
    std::cout << "y[n-1] = " << y[n-1] << "\n";
}
