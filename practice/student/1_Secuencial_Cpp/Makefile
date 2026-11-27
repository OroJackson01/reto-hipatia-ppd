# ==============================================================================
# DIRECTIVA OBLIGATORIA DEL PROFESOR:
# No usar flags agresivas (-O3, -march=native, -ffast-math).
# Se utiliza el nivel de optimización estándar por defecto (-O2).
# Versión 1_Secuencial_Cpp (sin OpenMP).
# ==============================================================================

CXX ?= g++
CXXFLAGS ?= -O2 -Wall -Wextra -std=c++17 -fPIC -Iinclude
ifeq ($(OS),Windows_NT)
    LDFLAGS ?= -shared -static-libgcc -static-libstdc++
else
    LDFLAGS ?= -shared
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
