# Your compiler flags; you may edit this file. The Makefile reads NVCCFLAGS from it
# (only lines of the form NVCCFLAGS := ... or NVCCFLAGS += ...).
# Every file in src/ ending in .cu or .cpp is compiled with nvcc using NVCCFLAGS, and
# -arch=sm_80 is always added. Options that link libraries, add include paths or pass
# options to the linker are ignored (libraries are not allowed). Options for the host
# compiler are limited to -Xcompiler with -fopenmp, -O1, -O2, -O3, -march=native or
# -mtune=native. The build reports any option it ignores.
NVCCFLAGS := -O2 -std=c++17
