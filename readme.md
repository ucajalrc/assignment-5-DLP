# Assignment 5 – DLP Demos (macOS / Linux)

This repo contains small, self-contained programs used to explore **Data-Level Parallelism (DLP)**:

* Scalar vs. auto-vectorized loops
* Explicit SIMD (Arm NEON and x86 AVX)
* A simple loop-level parallel example

The layout below matches your current files.

```
.
├── part2_vector/
│   ├── Makefile
│   ├── saxpy_scalar.cpp
│   ├── saxpy_avx.cpp
│   ├── vec_demo.cpp
│   ├── vec_neon.cpp
│   ├── vec_avx.cpp
│   ├── saxpy_scalar        (built binary)
│   ├── vec_demo            (built binary)
│   └── vec_neon            (built binary)
└── part4_lool_level_parallelism/
    ├── loop_parallel.cpp
    └── loop_parallel       (built binary)
```

> ⚠️ Platform note
> * **Apple Silicon (M1/M2/M3)**: use `clang++` and the NEON builds (`vec_neon`, `vec_demo` auto-vec). AVX files will **not** run on ARM.
> * **x86-64 (Intel/AMD)**: use `g++` or `clang++` with AVX flags to build the AVX versions.
> 
---

## Prerequisites

* A C++17 compiler

  * macOS (Apple Silicon): `clang++` is preinstalled.
    Optional: `brew install llvm` for the latest clang.
  * Linux x86-64: `g++` or `clang++`.
* (No OpenMP required for the included binaries.)

---

## part2_vector – Scalar, Auto-Vectorized, and SIMD demos

### What each file is

* **`saxpy_scalar.cpp`**
  Minimal **scalar** SAXPY (`y = a*x + y`) kernel. Baseline timing.

* **`saxpy_avx.cpp`** *(x86-64 only)*
  SAXPY using **AVX intrinsics** (`__m256`). Demonstrates explicit SIMD on Intel/AMD.

* **`vec_demo.cpp`**
  A unified driver that runs **scalar** *and* **auto-vectorized** versions and reports throughput.
  Flags let you choose the operation and problem size.

* **`vec_neon.cpp`** *(Arm/Apple Silicon only)*
  SAXPY using **ARM NEON intrinsics** (`float32x4_t`). Demonstrates explicit SIMD on ARM.

* **`vec_avx.cpp`** *(x86-64 only)*
  A small AVX demo similar in spirit to `vec_neon.cpp`, using Intel/AMD intrinsics.

* **`Makefile`**
  Convenience targets to build the common binaries on your machine.

### Quick build (recommended)

From `part2_vector/`:

```bash
# Apple Silicon (NEON + auto-vec + scalar)
make clean
make            # builds: vec_demo, vec_neon, saxpy_scalar

# Linux x86-64 (AVX + auto-vec + scalar)
make -f Makefile x86=1  # expects a compiler with AVX support
```

> If the AVX target fails on Apple Silicon, that’s expected — AVX is not available on ARM.

### Manual build commands (if you prefer)

**Apple Silicon (ARM/NEON)**

```bash
clang++ -O3 -ffast-math -mcpu=apple-m2 -std=c++17 vec_demo.cpp  -o vec_demo
clang++ -O3 -ffast-math -mcpu=apple-m2 -std=c++17 vec_neon.cpp  -o vec_neon
clang++ -O3 -ffast-math -mcpu=apple-m2 -std=c++17 saxpy_scalar.cpp -o saxpy_scalar
```

**x86-64 (Intel/AMD with AVX)**

```bash
g++ -O3 -ffast-math -march=native -std=c++17 vec_demo.cpp  -o vec_demo
g++ -O3 -ffast-math -mavx2 -mfma -std=c++17 vec_avx.cpp    -o vec_avx
g++ -O3 -ffast-math -mavx2 -mfma -std=c++17 saxpy_avx.cpp  -o saxpy_avx
g++ -O3 -ffast-math -march=native -std=c++17 saxpy_scalar.cpp -o saxpy_scalar
```

### How to run + examples

#### 1) Scalar baseline

```bash
./saxpy_scalar
# Example output:
# Scalar time: 0.215288 s
# y[n-1] = 4
```

#### 2) Auto-vectorized vs scalar (same driver)

```bash
# Scalar path
./vec_demo --mode=scalar  --op=saxpy --n=100000000 --repeats=3

# Auto-vectorized path (compiler vectorizes the loop)
./vec_demo --mode=autovec --op=saxpy --n=100000000 --repeats=3
```

**Expected fields printed by `vec_demo`:**

* `best_ms`: best time across repeats
* `GB/s`: effective memory bandwidth used by the kernel
* `GFLOP/s`: floating-point rate (SAXPY ~2 flops/element)
* `result_hint`: quick checksum so you know it ran

#### 3) Explicit SIMD (NEON on Apple Silicon)

```bash
./vec_neon --op=saxpy --n=100000000 --repeats=3
# Example output (your numbers will vary):
# NEON op=saxpy n=100000000 repeats=3 a=2
# best_ms=33.922  GB/s=35.98  GFLOP/s=5.99  result_hint=-0.2165
```

#### 4) Explicit SIMD (AVX on x86-64)

```bash
./saxpy_avx
# Prints timing and a result check (varies by implementation)
```

### How to interpret results (brief)

* **Scalar** is your floor.
* **Auto-vectorized** should be faster than scalar when the compiler can safely vectorize the loop.
* **Explicit SIMD (NEON/AVX)** often beats auto-vec slightly (you hand-pick vector widths, loads/stores, and FMA patterns).
* For large `n` (e.g., `100,000,000`), SAXPY becomes **memory-bandwidth bound**; expect GB/s to plateau near your system’s limits, while GFLOP/s scales with vector width until memory becomes the bottleneck.

---

## part4_lool_level_parallelism – Loop-level parallel example

### What each file is

* **`loop_parallel.cpp`**
  A simple loop kernel written with OpenMP pragmas. If OpenMP isn’t available, the file contains a fallback so it still compiles and runs single-threaded.

* **`loop_parallel`**
  The compiled binary.

### Build

If your compiler has OpenMP:

```bash
# Linux x86-64 (typical)
g++ -O3 -fopenmp -std=c++17 loop_parallel.cpp -o loop_parallel
```

If you’re on **macOS** and `-fopenmp` isn’t supported by Apple’s clang, the file still builds without OpenMP:

```bash
clang++ -O3 -std=c++17 loop_parallel.cpp -o loop_parallel
```

> Optional (macOS) to enable OpenMP:
> `brew install llvm libomp` and then
> `clang++ -O3 -std=c++17 -Xpreprocessor -fopenmp loop_parallel.cpp -I/usr/local/include -L/usr/local/lib -lomp -o loop_parallel`

### Run

```bash
./loop_parallel
# Example output you reported:
# OpenMP Parallel Loop Time: 0.115856 s
# y[42] = 4
```

**Reading the output:** similar to Part 2, this is a SAXPY-like loop. With OpenMP enabled, total time should drop on multi-core machines. If OpenMP was not enabled, you’ll still see the same output but the time reflects single-threaded execution.

---

## Troubleshooting tips

* **“illegal instruction” on AVX binaries**: you’re probably on Apple Silicon (ARM). Use the NEON builds instead.
* **OpenMP not supported on macOS**: either use the fallback build (no OpenMP) or install LLVM + `libomp` via Homebrew and use the longer compile command shown above.
* **Huge `n` values cause slowdowns**: you’re memory-bandwidth bound; the kernel is limited by GB/s, not flops. Try smaller `n` to see compute-bound behavior.

---

## Suggested experiment sizes

* Start with `n=50_000_000` and `repeats=3`, then try `n=100_000_000`.
* Record **best_ms**, **GB/s**, **GFLOP/s** for:

  * Scalar (`vec_demo --mode=scalar`)
  * Auto-vec (`vec_demo --mode=autovec`)
  * NEON or AVX (explicit SIMD)
* Put the three numbers in a small comparison table in your report.
