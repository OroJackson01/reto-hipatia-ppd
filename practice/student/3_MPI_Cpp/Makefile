# ==============================================================================
# Flags agresivos de alto rendimiento (3_MPI_Cpp: Híbrida MPI + OpenMP):
# -O3 -march=native      : auto-vectorización SIMD (AVX2/AVX-512) y FMA nativa
# -fno-trapping-math -fno-signed-zeros : habilita vectorización SIMD manteniendo precisión IEEE-754
# -fno-math-errno        : instrucciones hardware directas sin escribir en errno
# -funroll-loops         : reduce saltos condicionales y mejora el prefetching de caché
# -flto                  : Link-Time Optimization e inlining entre unidades de compilación
# -Wno-deprecated-openmp : evita avisos por compatibilidad de directivas OpenMP
# ==============================================================================

SRCDIR   = src
INCDIR   = include
BUILDDIR = build

OPT ?= -O3 -march=native -fno-trapping-math -fno-signed-zeros -fno-math-errno -funroll-loops -flto

# --- Rutas de MS-MPI (solo Windows) -------------------------------------------
# El instalador de MS-MPI define las variables de entorno MSMPI_INC y MSMPI_LIB64 con barras
# invertidas y barra final (p. ej. C:\...\MPI\Include\). Esa barra final antes de la comilla de
# cierre escapaba la comilla y g++ se quedaba sin ficheros de entrada. Por eso las rutas se
# normalizan: '\' -> '/' y sin '/' final. Orden de prioridad: línea de comandos > entorno > defecto.
norm = $(patsubst %/,%,$(subst \,/,$(1)))

ifneq ($(origin MSMPI_INC),command line)
    MSMPI_INC := $(call norm,$(if $(MSMPI_INC),$(MSMPI_INC),C:/Program Files (x86)/Microsoft SDKs/MPI/Include))
endif
ifneq ($(origin MSMPI_LIB),command line)
    MSMPI_LIB := $(call norm,$(if $(MSMPI_LIB64),$(MSMPI_LIB64),C:/Program Files (x86)/Microsoft SDKs/MPI/Lib/x64))/msmpi.lib
endif
MSMPI_DLL ?= C:/Windows/System32/msmpi.dll

# CXX viene predefinido por make (g++), así que `CXX ?=` NUNCA se aplicaba: se comprueba el origen.
ifeq ($(OS),Windows_NT)
    ifeq ($(origin CXX),default)
        CXX = g++
    endif
    # -isystem: las cabeceras de MS-MPI no generan warnings con -Wall -Wextra ni entran en las
    # dependencias (.d). En Windows todo el código es PIC: -fPIC solo daría un aviso.
    PLATFORM_CPPFLAGS = -isystem "$(MSMPI_INC)"
    PLATFORM_CXXFLAGS =
    LIBS     = "$(MSMPI_LIB)"
    TARGET   = libhipatia_native.dll
else
    ifeq ($(origin CXX),default)
        CXX = mpicxx
    endif
    PLATFORM_CPPFLAGS =
    PLATFORM_CXXFLAGS = -fPIC
    LIBS     =
    TARGET   = libhipatia_native.so
endif

# HIPATIA_BUILD_DLL: la librería NO registra std::atexit(MPI_Finalize) (loader lock en Windows).
# Python debe llamar a hipatia_mpi_finalize() en todos los rangos antes de salir.
# CPPFLAGS (defines + includes) va separado de CXXFLAGS para que sobrescribir CXXFLAGS desde la
# línea de comandos o el entorno no elimine el define imprescindible.
CPPFLAGS += -DHIPATIA_BUILD_DLL -I$(INCDIR) $(PLATFORM_CPPFLAGS)
CXXFLAGS ?= $(OPT) -Wno-deprecated-openmp -fopenmp -Wall -Wextra -std=c++17 $(PLATFORM_CXXFLAGS)
LDFLAGS  ?= -shared -flto -fopenmp

SOURCES = $(wildcard $(SRCDIR)/*.cpp)
OBJECTS = $(patsubst $(SRCDIR)/%.cpp,$(BUILDDIR)/%.o,$(SOURCES))
DEPS    = $(OBJECTS:.o=.d)

all: $(TARGET)

$(TARGET): $(OBJECTS)
	$(CXX) $(LDFLAGS) -o $@ $^ $(LIBS)
ifeq ($(OS),Windows_NT)
	@$(MAKE) --no-print-directory copy-runtime
endif

# -MMD -MP: genera build/*.d para que un cambio en hipatia_mpi.h u otra cabecera recompile
# lo que depende de ella.
$(BUILDDIR)/%.o: $(SRCDIR)/%.cpp | $(BUILDDIR)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -MMD -MP -c $< -o $@

$(BUILDDIR):
ifeq ($(OS),Windows_NT)
	@if not exist $(BUILDDIR) mkdir $(BUILDDIR)
else
	@mkdir -p $(BUILDDIR)
endif

clean:
ifeq ($(OS),Windows_NT)
	-@if exist $(BUILDDIR) rmdir /S /Q $(BUILDDIR)
	-@if exist $(TARGET) del /Q /F $(TARGET)
else
	rm -rf $(BUILDDIR) $(TARGET)
endif

ifeq ($(OS),Windows_NT)
# Opcional: biblioteca de importación estilo MinGW a partir de msmpi.dll (requiere gendef y
# dlltool, incluidos en MinGW-w64/MSYS2).
mpilib: | $(BUILDDIR)
	gendef - "$(MSMPI_DLL)" > $(BUILDDIR)/msmpi.def
	dlltool -d $(BUILDDIR)/msmpi.def -D msmpi.dll -l $(BUILDDIR)/libmsmpi.a
	@echo Generado $(BUILDDIR)/libmsmpi.a: make MSMPI_LIB=$(BUILDDIR)/libmsmpi.a
endif

ifeq ($(OS),Windows_NT)
# DLLs de runtime de MinGW copiadas junto a libhipatia_native.dll: el nodo remoto (procesos lanzados
# por smpd.exe, sin el PATH del usuario) queda autocontenido. Se buscan en el directorio de g++ y en
# las rutas habituales x64; se copia lo que exista (ucrt64 de MSYS2 no usa libgcc_s_seh).
RUNTIME_DLLS = libgomp-1.dll libstdc++-6.dll libwinpthread-1.dll libgcc_s_seh-1.dll
GXX_PATH := $(firstword $(shell where $(CXX) 2>nul))
GXX_DIR  := $(if $(GXX_PATH),$(patsubst %/,%,$(dir $(subst \,/,$(GXX_PATH)))))
RUNTIME_SEARCH = $(GXX_DIR) C:/mingw64/bin C:/msys64/ucrt64/bin C:/msys64/mingw64/bin
RUNTIME_SRC = $(firstword $(foreach d,$(RUNTIME_SEARCH),$(wildcard $(d)/$(1))))

copy-runtime:
	@echo Copiando runtime MinGW junto a $(TARGET)
	$(foreach dll,$(RUNTIME_DLLS),$(if $(call RUNTIME_SRC,$(dll)),@copy /Y "$(subst /,\,$(call RUNTIME_SRC,$(dll)))" "$(dll)" >nul &&) ) @echo Runtime listo
endif

-include $(DEPS)

.PHONY: all clean mpilib copy-runtime