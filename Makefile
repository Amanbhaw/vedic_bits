CC ?= gcc
CFLAGS ?= -O3 -march=x86-64-v2 -Wall -Wextra

all: libvedicbits.so libvedicbits.a test_vedic

vedic_bits.o: vedic_bits.c vedic_bits.h
	$(CC) $(CFLAGS) -fPIC -c vedic_bits.c -o $@

libvedicbits.so: vedic_bits.o
	$(CC) -shared vedic_bits.o -o $@

libvedicbits.a: vedic_bits.o
	ar rcs $@ vedic_bits.o

test_vedic: test_vedic.c libvedicbits.a
	$(CC) $(CFLAGS) test_vedic.c libvedicbits.a -o $@

test: test_vedic
	./test_vedic

bench_compare: bench_compare.c libvedicbits.a
	$(CC) $(CFLAGS) bench_compare.c libvedicbits.a -o $@

compare: bench_compare
	./bench_compare

clean:
	rm -f *.o *.so *.a test_vedic bench_compare
