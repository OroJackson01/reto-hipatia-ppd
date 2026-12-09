# ==============================================================================
# Flags agresivos de alto rendimiento (sin restricciones):
# -O3 -march=native : auto-vectorización SIMD (AVX2/AVX-512) y FMA nativa
# -fno-trapping-math -fno-signed-zeros : habilita vectorización SIMD manteniendo precisión IEEE-754
# -fno-math-errno   : instrucciones hardware directas sin escribir errno
# -funroll-loops    : reduce saltos condicionales y mejora el prefetching
# -flto             : inlining y optimización entre unidades de compilación
# Versión 1_Secuencial_Cpp (sin OpenMP).
# ==============================================================================

CXX ?= g++
CXXFLAGS ?= -O3 -march=native -fno-trapping-math -fno-signed-zeros -fno-math-errno -funroll-loops -flto -Wall -Wextra -std=c++14 -fPIC -Iinclude
ifeq ($(OS),Windows_NT)
    LDFLAGS ?= -shared -flto -static-libgcc -static-libstdc++
else
    LDFLAGS ?= -shared -flto
endif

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
