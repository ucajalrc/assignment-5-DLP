CXX ?= clang++
COMMON_FLAGS = -O3 -ffast-math -std=c++17

# Detect arch; override with: make ARCH=x86 or ARCH=arm
ARCH ?= $(shell uname -m)

all: vec_demo vec_avx vec_neon

vec_demo: vec_demo.cpp
ifeq ($(ARCH),arm64)
	$(CXX) $(COMMON_FLAGS) -mcpu=apple-m2 -o $@ $<
else
	$(CXX) $(COMMON_FLAGS) -march=native -o $@ $<
endif

vec_neon: vec_neon.cpp
	$(CXX) $(COMMON_FLAGS) -mcpu=apple-m2 -o $@ $<

clean:
	rm -f vec_demo vec_avx vec_neon
