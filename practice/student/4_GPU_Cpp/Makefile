# ==============================================================================
# Makefile Híbrido CPU (OpenMP) + GPU (CUDA) — 4_GPU_Cpp
#
# - Autodetecta `nvcc` en PATH (o acepta `USE_CUDA=0` / `USE_CUDA=1` explícito):
#   * Sin `nvcc` (`USE_CUDA=0`): compila fallback funcional en CPU con `g++ -fopenmp`.
#   * Con `nvcc` (`USE_CUDA=1`): compila kernels CUDA + cuBLAS con soporte SASS + PTX
#     (`-arch=compute_89 -code=sm_89,compute_89`), compatible tanto con RTX 4060 (Ada)
#     como con RTX 5060 (Blackwell vía JIT PTX).
# ==============================================================================

CXX      ?= g++
NVCC     ?= nvcc
USE_CUDA ?= auto
CUDA_ARCH ?= -arch=compute_89 -code=sm_89,compute_89

SRCDIR   = src
INCDIR   = include
BUILDDIR = build

ifeq ($(OS),Windows_NT)
    TARGET = libhipatia_native.dll
    MKDIR  = if not exist $(BUILDDIR) mkdir $(BUILDDIR)
    ifeq ($(USE_CUDA),auto)
        NVCC_FOUND := $(shell where $(NVCC) >nul 2>nul && echo 1 || echo 0)
    else
        NVCC_FOUND := $(USE_CUDA)
    endif
else
    TARGET = libhipatia_native.so
    MKDIR  = mkdir -p $(BUILDDIR)
    ifeq ($(USE_CUDA),auto)
        NVCC_FOUND := $(shell command -v $(NVCC) >/dev/null 2>&1 && echo 1 || echo 0)
    else
        NVCC_FOUND := $(USE_CUDA)
    endif
endif

CUDA_ENABLED := $(strip $(NVCC_FOUND))

CPP_SOURCES = $(SRCDIR)/hipatia_lib.cpp \
              $(SRCDIR)/view_kernel.cpp \
              $(SRCDIR)/rad_kernel.cpp \
              $(SRCDIR)/thermal_kernel.cpp
CU_SOURCES  = $(SRCDIR)/cuda_kernels.cu

# ------------------------------------------------------------------------------
# Modo 1: Compilación con GPU CUDA (USE_CUDA=1)
# ------------------------------------------------------------------------------
ifeq ($(CUDA_ENABLED),1)
    ifeq ($(OS),Windows_NT)
        # En Windows nvcc emplea el host compiler MSVC (cl.exe) de forma homogénea para evitar
        # incompatibilidades ABI COFF entre objetos .obj de MSVC y .o de MinGW.
        NVCCFLAGS ?= -O3 $(CUDA_ARCH) -DUSE_CUDA=1 -std=c++17 -I$(INCDIR) -Xcompiler "/O2,/openmp,/EHsc,/MD"
        NVCC_LDFLAGS ?= -shared -lcublas -lcudart
        CPP_OBJS = $(patsubst $(SRCDIR)/%.cpp,$(BUILDDIR)/%.obj,$(CPP_SOURCES))
        CU_OBJS  = $(BUILDDIR)/cuda_kernels.obj
        OBJECTS  = $(CPP_OBJS) $(CU_OBJS)

all: info $(TARGET)

$(TARGET): $(OBJECTS)
	$(NVCC) $(NVCC_LDFLAGS) -o $@ $^

$(BUILDDIR)/%.obj: $(SRCDIR)/%.cpp
	@$(MKDIR)
	$(NVCC) -x c++ $(NVCCFLAGS) -c $< -o $@

$(BUILDDIR)/%.obj: $(SRCDIR)/%.cu
	@$(MKDIR)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

    else
        # En Linux g++ compila las unidades C++/OpenMP y nvcc compila cuda_kernels.cu
        CUDA_PATH ?= /usr/local/cuda
        CXXFLAGS  ?= -O3 -march=native -fno-trapping-math -fno-signed-zeros -fno-math-errno -funroll-loops -Wno-deprecated-openmp -fopenmp -Wall -Wextra -std=c++17 -fPIC -DUSE_CUDA=1 -I$(INCDIR)
        NVCCFLAGS ?= -O3 $(CUDA_ARCH) -DUSE_CUDA=1 -std=c++17 -I$(INCDIR) -Xcompiler "-O3 -fPIC"
        LDFLAGS   ?= -shared -fopenmp -L$(CUDA_PATH)/lib64 -lcublas -lcudart
        CPP_OBJS  = $(patsubst $(SRCDIR)/%.cpp,$(BUILDDIR)/%.o,$(CPP_SOURCES))
        CU_OBJS   = $(BUILDDIR)/cuda_kernels.o
        OBJECTS   = $(CPP_OBJS) $(CU_OBJS)

all: info $(TARGET)

$(TARGET): $(OBJECTS)
	$(CXX) $(LDFLAGS) -o $@ $^

$(BUILDDIR)/%.o: $(SRCDIR)/%.cpp
	@$(MKDIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILDDIR)/%.o: $(SRCDIR)/%.cu
	@$(MKDIR)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@
    endif

# ------------------------------------------------------------------------------
# Modo 2: Fallback CPU OpenMP sin GPU (USE_CUDA=0)
# ------------------------------------------------------------------------------
else
    CXXFLAGS ?= -O3 -march=native -fno-trapping-math -fno-signed-zeros -fno-math-errno -funroll-loops -flto -Wno-deprecated-openmp -fopenmp -Wall -Wextra -std=c++17 -fPIC -DUSE_CUDA=0 -I$(INCDIR)
    LDFLAGS  ?= -shared -flto -fopenmp
    OBJECTS  = $(patsubst $(SRCDIR)/%.cpp,$(BUILDDIR)/%.o,$(CPP_SOURCES))

all: info $(TARGET)

$(TARGET): $(OBJECTS)
	$(CXX) $(LDFLAGS) -o $@ $^

$(BUILDDIR)/%.o: $(SRCDIR)/%.cpp
	@$(MKDIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@
endif

info:
ifeq ($(CUDA_ENABLED),1)
	@echo [4_GPU_Cpp] Modo CUDA ACTIVADO (USE_CUDA=1, arch: $(CUDA_ARCH))
else
	@echo [4_GPU_Cpp] nvcc no detectado o USE_CUDA=0 -> compilando fallback CPU OpenMP (USE_CUDA=0)
endif

clean:
ifeq ($(OS),Windows_NT)
	@if exist $(BUILDDIR) rmdir /S /Q $(BUILDDIR)
	@if exist $(TARGET) del /Q /F $(TARGET)
	@if exist libhipatia_native.exp del /Q /F libhipatia_native.exp
	@if exist libhipatia_native.lib del /Q /F libhipatia_native.lib
else
	rm -rf $(BUILDDIR) $(TARGET)
endif

.PHONY: all info clean
