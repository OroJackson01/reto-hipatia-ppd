# ==============================================================================
# Flags agresivos de alto rendimiento (2_OpenMP_Cpp):
# -O3 -march=native      : auto-vectorización SIMD (AVX2/AVX-512) y FMA nativa
# -fno-trapping-math -fno-signed-zeros : habilita vectorización SIMD manteniendo precisión IEEE-754
# -fno-math-errno        : instrucciones hardware directas sin escribir en errno
# -funroll-loops         : reduce saltos condicionales y mejora el prefetching de caché
# -flto                  : Link-Time Optimization e inlining entre unidades de compilación
# -Wno-deprecated-openmp : evita avisos por compatibilidad de directivas OpenMP
# ==============================================================================

CXX ?= g++
CXXFLAGS ?= -O3 -march=native -fno-trapping-math -fno-signed-zeros -fno-math-errno -funroll-loops -flto -Wno-deprecated-openmp -fopenmp -Wall -Wextra -std=c++17 -fPIC -Iinclude
LDFLAGS ?= -shared -flto -fopenmp

SRCDIR = src
INCDIR = include
BUILDDIR = build

SOURCES = $(wildcard $(SRCDIR)/*.cpp)
OBJECTS = $(patsubst $(SRCDIR)/%.cpp, $(BUILDDIR)/%.o, $(SOURCES))

ifeq ($(OS),Windows_NT)
    TARGET = libhipatia_native.dll
    RM = del /Q /F
    MKDIR = if not exist $(BUILDDIR) mkdir $(BUILDDIR)
else
    TARGET = libhipatia_native.so
    RM = rm -rf
    MKDIR = mkdir -p $(BUILDDIR)
endif

all: $(TARGET)

$(TARGET): $(OBJECTS)
	$(CXX) $(LDFLAGS) -o $@ $^

$(BUILDDIR)/%.o: $(SRCDIR)/%.cpp
	@$(MKDIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

clean:
	$(RM) $(BUILDDIR) $(TARGET)

.PHONY: all clean
