# ==============================================================================
# DIRECTIVA OBLIGATORIA DEL PROFESOR:
# No usar flags agresivas (-O3, -march=native, -ffast-math).
# Se utiliza el nivel de optimización estándar por defecto (-O2).
# Versión 3_MPI_Cpp (Híbrida MPI + OpenMP).
# ==============================================================================

MSMPI_INC = C:/Program Files (x86)/Microsoft SDKs/MPI/Include
MSMPI_LIB = C:/Program Files (x86)/Microsoft SDKs/MPI/Lib/x64/msmpi.lib

ifeq ($(OS),Windows_NT)
    CXX ?= g++
    CXXFLAGS ?= -O2 -fopenmp -Wall -Wextra -std=c++17 -fPIC -Iinclude -I"$(MSMPI_INC)"
    LDFLAGS ?= -shared -fopenmp
    LIBS = "$(MSMPI_LIB)"
    TARGET = libhipatia_native.dll
    RM = del /Q /F
    MKDIR = if not exist $(BUILDDIR) mkdir $(BUILDDIR)
else
    CXX ?= mpicxx
    CXXFLAGS ?= -O2 -fopenmp -Wall -Wextra -std=c++17 -fPIC -Iinclude
    LDFLAGS ?= -shared -fopenmp
    LIBS =
    TARGET = libhipatia_native.so
    RM = rm -rf
    MKDIR = mkdir -p $(BUILDDIR)
endif

SRCDIR = src
INCDIR = include
BUILDDIR = build

SOURCES = $(wildcard $(SRCDIR)/*.cpp)
OBJECTS = $(patsubst $(SRCDIR)/%.cpp, $(BUILDDIR)/%.o, $(SOURCES))

all: $(TARGET)

$(TARGET): $(OBJECTS)
	$(CXX) $(LDFLAGS) -o $@ $^ $(LIBS)

$(BUILDDIR)/%.o: $(SRCDIR)/%.cpp
	@$(MKDIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

clean:
	$(RM) $(BUILDDIR) $(TARGET)

.PHONY: all clean
