CC = gcc
CXX = g++
NVCC = nvcc
GPU_ARCH = native
CFLAGS = -O3 -std=c11
CXXFLAGS = -O3 -std=c++14 -Wall -Wextra
NVCCFLAGS = -O3 -std=c++17 -arch=$(GPU_ARCH)
.PHONY: all clean
all: spmv
spmv: main.o mmio.o spmv.o
	$(NVCC) $(NVCCFLAGS) $(LDFLAGS) $^ -o $@
main.o: main.cc main.h matrix_io.h mmio.h spmv.h
mmio.o: mmio.c mmio.h
spmv.o: spmv.cu spmv.h
	$(NVCC) $(NVCCFLAGS) -c $< -o $@
clean:
	rm -f spmv main.o mmio.o spmv.o
