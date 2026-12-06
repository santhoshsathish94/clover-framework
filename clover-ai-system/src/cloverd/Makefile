# Makefile — Zero-Python `cloverd` Daemon & Optional Inline-PTX `libcloverd_ptx.so`
# (`clover-ai-system/src/cloverd/Makefile`)

CC        ?= gcc
NVCC      ?= $(shell command -v nvcc 2>/dev/null)
CUDA_ARCH ?= sm_86

CFLAGS    ?= -std=c11 -O3 -march=native -Wall -Wextra
LDFLAGS   ?= -pthread -ldl -lm
NVCCFLAGS ?= -O3 -arch=$(CUDA_ARCH) --shared -Xcompiler -fPIC

HEADERS    = cloverd.h cloverd_ring.h cloverd_avx_unpack.h

ifeq ($(OS),Windows_NT)
    BIN     = cloverd.exe
    PTX_LIB = cloverd_ptx.dll
    LDFLAGS = -lws2_32
else
    BIN     = cloverd
    PTX_LIB = libcloverd_ptx.so
endif

.PHONY: all ptx clean

all: $(BIN) ptx

$(BIN): cloverd.c $(HEADERS)
	$(CC) $(CFLAGS) cloverd.c -o $(BIN) $(LDFLAGS)

ptx:
ifneq ($(strip $(NVCC)),)
	$(NVCC) $(NVCCFLAGS) cloverd_ptx_kernels.cu -o $(PTX_LIB)
else
	@echo "[Makefile] nvcc not found; skipping optional $(PTX_LIB) (CPU/aligned ring fallback active)"
endif

clean:
	rm -f cloverd cloverd.exe libcloverd_ptx.so cloverd_ptx.dll *.o
