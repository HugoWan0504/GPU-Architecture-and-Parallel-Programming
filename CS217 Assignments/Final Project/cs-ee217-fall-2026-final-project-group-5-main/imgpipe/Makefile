# Course-staff owned: the nightly build replaces this file with the official copy.
# Put your own compiler flags in src/flags.mk (see that file).
#
# Builds ./bench (harness + everything in src/) and ./verify (harness only).

NVCC     := /usr/local/cuda/bin/nvcc
CXX      := g++

# Options for src/: harness/flags.awk reads NVCCFLAGS from src/flags.mk (as data, not
# as make code). Libraries are not allowed, so it removes options that link libraries,
# add include paths or pass options to the linker, and passes only OpenMP and
# optimization options to the host compiler. It reports what it removes.
STUDENT_FLAGS := $(shell awk -f harness/flags.awk $(or $(wildcard src/flags.mk),/dev/null))
LDLIBS := -lpthread $(if $(filter -Xcompiler=-fopenmp,$(STUDENT_FLAGS)),-lgomp)

# Bender's driver cannot JIT-compile PTX from this toolkit, so always build SASS
# for the A30 (sm_80).
ARCH := -arch=sm_80
# The harness is always compiled the same way, independent of src/flags.mk.
HARNESS_FLAGS := -O2 -std=c++17 $(ARCH)

SRCS := $(wildcard src/*.cu src/*.cpp)
OBJS := $(patsubst src/%,build/%.o,$(SRCS))
HDRS := $(wildcard harness/*.h src/*.h src/*.cuh src/*.hpp) harness/flags.awk

all: bench verify

bench: build/harness_main.o $(OBJS)
	$(NVCC) $(STUDENT_FLAGS) $(ARCH) -o $@ $^ $(LDLIBS)

verify: harness/verify.cpp harness/common.h harness/imgpipe.h
	$(CXX) -O2 -std=c++17 -o $@ harness/verify.cpp

build/harness_main.o: harness/main.cu $(HDRS) | build
	$(NVCC) $(HARNESS_FLAGS) -c -o $@ $<

build/%.o: src/% $(HDRS) | build
	$(NVCC) $(STUDENT_FLAGS) $(ARCH) -c -o $@ $<

# Every header each source file includes, as the compiler sees it (used by the
# nightly library check).
deps: | build
	@for f in $(SRCS); do $(NVCC) $(STUDENT_FLAGS) $(ARCH) -M $$f || exit 1; done > build/deps.txt

build:
	mkdir -p build

clean:
	rm -rf build bench verify

.PHONY: all clean deps
