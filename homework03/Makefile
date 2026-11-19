CC = gcc
CFLAGS = -O3 -std=c11 -Wall -Wextra -fopenmp
LDLIBS = -lm
.PHONY: all clean
all: spmv
spmv: main.o mmio.o
	$(CC) $(CFLAGS) $(LDFLAGS) $^ $(LDLIBS) -o $@
main.o: main.c main.h matrix_io.h mmio.h
mmio.o: mmio.c mmio.h
clean:
	rm -f spmv main.o mmio.o
