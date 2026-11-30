# Memoria Técnica y Documentación de Ingeniería: Simulación Hipatia
**Asignatura:** Programación Paralela y Distribuida (PPD) — Curso 2026/2027  
**Proyecto:** Reto Práctico — Optimización y Paralelización del Simulador Urbano Hipatia  
**Coordinador del Reto:** Juan Carlos de la Torre Macías  

---

## 1. Contexto, Arquitectura y Reglas del Contrato

> [!CAUTION] DIRECTIVA OBLIGATORIA DEL PROFESOR: NIVELES DE OPTIMIZACIÓN DEL COMPILADOR (SIN FLAGS AGRESIVAS)
> Queda estrictamente estipulado por indicación docente **no utilizar flags de optimización agresivas** (`-O3`, `-Ofast`, `-march=native`, `-ffast-math`).
> Se debe compilar utilizando la configuración estándar por defecto del compilador (`-O2` o default).
> **Justificación metodológica:** El Speedup paralelo y la ganancia de rendimiento reportados deben ser atribuibles de manera fidedigna al diseño algorítmico, a la memoria compartida (OpenMP) y al paso de mensajes distribuido (MPI) desarrollados por el estudiante, y no a autovectorizaciones agresivas o transformaciones automáticas de bucles introducidas por el compilador que enmascaren la concurrencia real del software.

### 1.1. Propósito del Proyecto
Hipatia es un simulador físico urbano integral que calcula la visibilidad geométrica, la radiación solar de onda corta y el balance térmico horario anual ($T = 8.760\text{ h}$) sobre los edificios y el terreno de un distrito urbano.
El objetivo del proyecto consiste en rediseñar, portar a C/C++ y paralelizar la ejecución completa mediante:
- **C/C++ nativo secuencial** con estructuras de datos planas contiguas (row-major).
- **Memoria compartida (OpenMP)** en CPU híbrida multihilo.
- **Memoria distribuida (MPI)** para la concurrencia entre ramas y escalado en clúster de 4 nodos.
- **Aceleradores (GPU / CUDA / OpenMP Target)** para kernels de alta intensidad aritmética.

### 1.2. Delimitación Estricta de Zonas (Reglas del Contrato)
Conforme a las directrices oficiales:
- **ZONA FIJA (Intacta, 0 modificaciones)**:
  - `modules/` (implementaciones Python de referencia).
  - `practice/run_practice.py` (harness de ejecución principal).
  - `practice/infrastructure/` (`input_loader.py`, `validation.py`, `contracts.py`, `data_io.py`).
  - `data/` (entradas oficiales y referencias numéricas).
- **ZONA DE TRABAJO (Estudiante — `Reto_Final/practice/student/`)**:
  Cada fase se almacena de forma **independiente, completa y autocontenida** con su propio código fuente, ficheros de compilación y binario `libhipatia_native.dll`:
  - `0_Secuencial_Python/`: Código de referencia original en Python puro (intacto).
  - `1_Secuencial_Cpp/`: Implementación C++17 puramente secuencial (sin OpenMP), con `CMakeLists.txt`, `Makefile`, `include/`, `src/` y su propio `libhipatia_native.dll`.
  - `2_OpenMP_Cpp/`: Implementación C++17 con paralelización OpenMP, `CMakeLists.txt` y `Makefile`.
  - `3_MPI_Cpp/`: Reservada para la futura fase híbrida MPI + OpenMP.
  - Adaptadores en la raíz de `practice/student/` (`__init__.py`, `execution.py`, `geometry_model.py`, `radiation_model.py`, `thermal_model.py`): Punto de enlace requerido por `practice/infrastructure/runner.py` (`from practice.student.execution import execute_models`), configurado para cargar `libhipatia_native.dll` desde la fase activa (`1_Secuencial_Cpp/`).

### 1.3. Grafo de Dependencias (DAG)
```text
                       [Entradas Oficiales]
                                |
                                v
                       [execute_models]
                       /              \
             (Rama 1: Ordenada)   (Rama 2: Independiente)
                     |                    |
             [Hipatia View]        [Hipatia Thermal]
                     |                    |
             [Hipatia Rad]                |
                     \                    /
                      v                  v
                   [Recolección y Validación (19 checks)]
```

---

## 2. Bloque 1: Portabilidad a C/C++, Memoria Dinámica y Validación Numérica (2,50 pts)

### 2.1. Diseño de Estructuras Planas en C++ (`cpp/include/hipatia_types.h`)
Para maximizar la localidad espacial de caché, habilitar vectorización SIMD automática (AVX2/FMA) y cumplir con la rúbrica (prohibición de objetos de alto nivel en bucles numéricos):
- Todas las matrices 2D se almacenan en memoria 1D continua en formato **row-major**:
  $$\text{Index}(t, j) = t \cdot N + j$$
- Se utilizan tipos C planos: punteros contiguos `const double*` y `double*`.
- **Dimensionamiento dinámico**: Ninguna dimensión está fijada a valores constantes (como 1416, 2282 o 61). Las funciones reciben $(N, P, T, N_{th})$ en tiempo de ejecución desde los arrays NumPy, soportando los perfiles `base`, `medium`, `large` y `xlarge` sin recompilar.

### 2.2. Portabilidad de Hipatia Thermal (`cpp/src/thermal_kernel.cpp`)
- **Problema en Python**: Se creaban objetos y se realizaban operaciones vectoriales con overhead de interprete en cada una de las 8.761 horas y en cada una de las 1 a 3 iteraciones de convergencia.
- **Optimización Matemática Clave**:
  La matriz del método de radiosidad de onda larga:
  $$F = FF \cdot \text{diag}(\varepsilon - 1) + I$$
  depende exclusivamente de los factores de visión ($FF$) y de las emisividades ($\varepsilon$), siendo **estrictamente invariante en el tiempo**.
  - Se precalcula e invierte $F$ una sola vez al inicio $O(N_{th}^3)$ mediante eliminación de Gauss-Jordan con pivoteo parcial en precisión doble (`double`).
  - Cada resolución horaria de radiosidad se reduce a una multiplicación matriz-vector $J = F^{-1} \cdot Ebs_o$ en $O(N_{th}^2)$.
- **Convolución CTF**: Acumula el historial de temperaturas y flujos térmicos de las últimas $h = \min(step, \text{num\_roots})$ horas con acceso contiguo directo.
- **Gestión de Memoria**: Asignación única de buffers temporales al inicio; 0 fugas de memoria (`memory leaks`).

### 2.3. Portabilidad de Hipatia Rad (`cpp/src/rad_kernel.cpp`)
- **Optimización en Radiación Reflejada**:
  El sistema de radiosidad de onda corta:
  $$(I - \text{diag}(\rho) \cdot VF) \cdot J = \text{diag}(\rho) \cdot (E_{\text{beam}} + E_{\text{diffuse}})$$
  posee una matriz dependiente únicamente de la geometría ($VF$) y las reflectividades ($\rho$).
  - Se invierte $A = I - \text{diag}(\rho) \cdot VF$ una sola vez $O(N^3)$.
  - Se precalcula la matriz de transferencia óptica $M = VF \cdot A^{-1}$ ($N \times N$).
  - La radiación reflejada horaria se obtiene directamente mediante el producto $M \cdot RHS$ en $O(N^2 \cdot T)$, recorriendo arrays continuos.

### 2.4. Arquitectura Autocontenida de `1_Secuencial_Cpp/`
Para mantener separada la fase secuencial C++ de la versión paralela `2_OpenMP_Cpp/`, `1_Secuencial_Cpp/` contiene exclusivamente código C++17 secuencial (sin `#include <omp.h>`, sin directivas `#pragma omp` ni flags `-fopenmp`):

- **Ficheros de `1_Secuencial_Cpp/`**:
  - `include/hipatia_types.h`: Structs planas `ThermalInputsPlanar` y `ThermalOutputsPlanar` (punteros contiguos row-major) y macro `HIPATIA_EXPORT`.
  - `include/thermal_kernel.h` / `src/thermal_kernel.cpp`: Función `run_thermal_model_c()` con inversión única Gauss-Jordan $O(N_{th}^3)$ (`invert_matrix_gauss_jordan()`), convolución CTF y punto fijo horario secuencial.
  - `include/rad_kernel.h` / `src/rad_kernel.cpp`: Funciones `run_reflected_irradiance_c()` (precalcula $A = I - \text{diag}(\rho)\cdot VF$, invierte $O(N^3)$, calcula $M = VF \cdot A^{-1}$ y ejecuta $M \cdot RHS$ secuencialmente sobre $t$) y `run_diffuse_isotropic_c()`.
  - `src/hipatia_lib.cpp`: Wrappers `extern "C"` (`hipatia_thermal_run`, `hipatia_reflected_irradiance_run`, `hipatia_diffuse_isotropic_run`) para `ctypes`.
  - `CMakeLists.txt` y `Makefile`: Compilan con `-O2 -Wall -Wextra -std=c++17` (sin `-O3` ni `-fopenmp`), enlazan el runtime C/C++ en Windows con `-static-libgcc -static-libstdc++` para evitar dependencias externas de DLLs de MinGW al cargar desde Python, y generan `libhipatia_native.dll` directamente en `practice/student/1_Secuencial_Cpp/`.

- **Comandos de compilación y validación de `1_Secuencial_Cpp/`**:
  ```powershell
  # Compilar generando libhipatia_native.dll dentro de 1_Secuencial_Cpp/
  $env:PATH = "C:\mingw64\bin;$env:PATH"
  cmake -S practice/student/1_Secuencial_Cpp -B practice/student/1_Secuencial_Cpp/build -G "MinGW Makefiles"
  cmake --build practice/student/1_Secuencial_Cpp/build

  # Validar los 19 checks oficiales desde Reto_Final/
  C:\Python314\python.exe -m practice.run_practice
  ```

### 2.5. Resultados de Validación de `1_Secuencial_Cpp` (19/19 checks OK)
Verificado con `practice/student/1_Secuencial_Cpp/libhipatia_native.dll` cargada explícitamente en `thermal_model.py` y `radiation_model.py` (`RESULTADO GLOBAL: CORRECTO`):
- **Geometría (3/3)**: `view_factors` (máx `1.000e-04`), `transmissivity` (`0.000e+00`), `details` (`0.000e+00`).
- **Radiación (6/6)**: `global_irradiance` (`6.104e-05`), `components` (`6.104e-05`), `metrics` (`2.500e-01`), `global_sum` (`6.104e-05`), `energy_balance` (`4.368e-03`), `energy_consistency` (`3.954e-03`).
- **Térmico (10/10)**: temperaturas (`1.148e-12` / `2.949e-13`), flujos (`2.274e-12` / `5.912e-12`), flujo radiante y onda larga (`1.023e-12`), radiosidad (`2.160e-12`), iteraciones y convergencia (`0.000e+00`).

---

## 3. Bloque 2: Paralelización en CPU con OpenMP (2,50 pts) ✅

### 3.1. Compilación con `-fopenmp`
La DLL se recompila añadiendo `-fopenmp` al Makefile/CMakeLists.txt (ya con la directiva docente `-O2`):
```
g++ -O2 -fopenmp -Wall -Wextra -std=c++17 -shared -Iinclude -o libhipatia_native.dll \
    src/thermal_kernel.cpp src/rad_kernel.cpp src/hipatia_lib.cpp
```
La variable de entorno `OMP_NUM_THREADS` controla el número de hilos desde Python sin recompilar.

### 3.2. Estrategia OpenMP en `thermal_kernel.cpp`

**¿Qué se paralela?** Los bucles espaciales sobre `j ∈ [0, N)` dentro de cada paso temporal.

**¿Por qué no el bucle temporal?** El bucle de 8.761 horas tiene **dependencia entre iteraciones** (*loop-carried dependency*): la convolución CTF necesita las últimas `h` horas reales de temperaturas y flujos del tensor de salida `out->temperature_outdoor[step*N + j]`, generado por la iteración anterior. Es matemáticamente imposible paralelizarlo sin reordenación de datos.

**Bucles paralelizados (`schedule(static)` + guard `if(N >= 64)`):**
| Bucle | Ubicación | Independencia |
|-------|-----------|---------------|
| Construcción de F | Precálculo | ✅ perfectamente paralelo |
| Predictor lineal (temp) | Por step | ✅ escribe posiciones disjuntas |
| Convolución CTF | Por step | ✅ cada `j` acumula en `history_indoor/outdoor[j]` |
| Radiosidad Ebs_o | Por iter | ✅ escribe en posición `j` propia |
| `J = F_inv * Ebs_o` | Por iter | ✅ reduce en privado → `J[i]` |
| `FF_J = FF * J` | Por iter | ✅ reduce en privado → `FF_J[i]` |
| Balance convectivo | Por iter | ✅ cada celda `j` es independiente |
| Criterio convergencia | Por iter | ✅ reducción `&&` sobre bool privada |
| Desplazar `temp_old` | Por step | ✅ escribe posiciones disjuntas |

**Guard `if(N >= 64)`**: Para el tamaño `base` ($N_{th}=61$), el overhead de las ~15.000 barreras anuales supera el beneficio de la paralelización espacial. El guard activa OpenMP automáticamente en `medium` ($N_{th}=305$), `large` y `xlarge`. Esto demuestra experimentalmente el **crossover point**.

### 3.3. Estrategia OpenMP en `rad_kernel.cpp`

**Bucles paralelizados:**
| Bucle | Programación | Justificación |
|-------|-------------|---------------|
| Construcción de A (NxN) | `static` | Filas de A completamente independientes |
| Precálculo de M=VF·A_inv (NxN) | `static` | Cada fila de M es un producto punto independiente |
| Precálculo de RHS(k,t) | `static` | Cada timestep es independiente |
| Producto M·RHS por timestep | `static` | Cada `t` escribe en `reflected[i*T+t]` sin colisión |
| Factores de visión cielo | `static` | Cada celda `i` es independiente |
| Difusión horaria vf*d_horiz | `static` | Cada celda escribe su fila propia |

**Cambio estructural importante**: La versión secuencial usaba un buffer `rhs_col[N]` compartido y un bucle temporal secuencial. Con OpenMP, se pre-computa la matriz completa `rhs_all[N×T]` y se paraleliza el bucle `for t` sin condición de carrera, ya que cada hilo escribe en columnas `t` disjuntas de `reflected_irradiance`.

### 3.4. Orquestación paralela de Ramas en `execution.py`

La versión original es **secuencial**: Rama1 (View→Rad) seguida de Rama2 (Thermal).  
La nueva versión usa `ThreadPoolExecutor(max_workers=2)` para solapar ambas ramas:

```python
with ThreadPoolExecutor(max_workers=2) as executor:
    future_geo_rad = executor.submit(run_geometry_radiation_branch, inputs.geometry_radiation)
    future_thermal = executor.submit(run_thermal_model, inputs.thermal)
    geometry, radiation = future_geo_rad.result()
    thermal = future_thermal.result()
```

**Tiempo teórico** (Amdahl de ramas):  
$$T_{\text{paralelo}} = \max(T_{\text{Rama1}}, T_{\text{Rama2}}) + T_{\text{COM}} \approx \max(T_{\text{Rama1}}, T_{\text{Rama2}})$$

**GIL y paralelismo real**: El kernel de Thermal (`run_thermal_model_c` vía ctypes) **libera el GIL** de Python durante toda su ejecución nativa. Esto permite que el hilo de Rama 1 (Python puro) avance simultáneamente. El solapamiento real es Thermal C++ || View Python.

### 3.5. Validación 19/19 con OpenMP activado
```
OMP_NUM_THREADS=4 python -m practice.run_practice               → 19/19 CORRECTO
OMP_NUM_THREADS=4 python -m practice.run_practice --sky-model anisotropic → 19/19 CORRECTO
Errores máximos térmicos: ~10^-12 a 10^-13  (atol = 1e-8) ✅
```

### 3.6. Tabla de Speedup Experimental (pendiente de completar con medium/large)
*Ver sección 6.1 para resultados definitivos tras ejecutar benchmarks.*

---

## 4. Bloque 3: Implementación Híbrida MPI + OpenMP (`3_MPI_Cpp/`) (2,00 pts) ✅

### 4.1. Estrategia de Descomposición Híbrida (MPI inter-proceso + OpenMP intra-nodo)
La carpeta autocontenida `practice/student/3_MPI_Cpp/` combina memoria distribuida (**MS-MPI**) entre procesos con memoria compartida (**OpenMP**) dentro de cada proceso, manteniendo intactas `0_Secuencial_Python/`, `1_Secuencial_Cpp/` y `2_OpenMP_Cpp/`:

1. **`rad_kernel.cpp` (MPI temporal + OpenMP intra-nodo):**
   - Cada rango calcula e invierte $A = I - \text{diag}(\rho)\cdot VF$ y obtiene $M = VF \cdot A^{-1}$ una única vez.
   - El dominio temporal $T = 8.760$ pasos se reparte en bloques contiguos `[t_start, t_end)` entre los `world_size` procesos MPI.
   - Dentro de cada proceso, OpenMP (`#pragma omp parallel for schedule(static)`) paraleliza el cálculo de `rhs_local` y el producto matricial $M \cdot RHS$ sobre un buffer contiguo `(local_T × N)`.
   - Con `world_size > 1`, **`MPI_Allgatherv`** reúne todos los bloques en `(T × N)` y se transpone a `(N × T)` en paralelo para devolver el tensor completo a Python en todos los rangos. Con `world_size == 1`, escribe directamente sin sobrecoste de comunicación.
2. **`thermal_kernel.cpp` (MPI + OpenMP espacial con control de *crossover*):**
   - Se respeta estrictamente la dependencia secuencial entre horas $t$ y $t-1$.
   - El reparto espacial distribuido de las $N_{th}$ celdas (`[j_start, j_end)`) se activa únicamente si `world_size > 1 && N >= 64`, evitando que la latencia de red penalice al tamaño `base` ($N_{th}=61$).
   - Cuando `use_mpi` está activo, cada iteración sincroniza `Ebs_o` y `J` mediante **`MPI_Allgatherv`**, evalúa el criterio de convergencia global mediante **`MPI_Allreduce(..., MPI_INT, MPI_LAND, MPI_COMM_WORLD)`**, y empaqueta las 7 salidas horarias en un único `MPI_Allgatherv` por hora para mantener coherente el historial CTF.

### 4.2. Ciclo de Vida Seguro en DLL y Control de Sobresuscripción (`hipatia_mpi.h` / `hipatia_lib.cpp`)
- **Inicialización idempotente:** `hipatia_mpi::ensure_initialized()` comprueba `MPI_Initialized(&initialized)` antes de invocar `MPI_Init_thread(nullptr, nullptr, MPI_THREAD_FUNNELED, &provided)`, permitiendo múltiples llamadas `ctypes` desde Python en la misma sesión.
- **Finalización segura en Windows:** Para evitar bloqueos en `DllMain` (*loader lock* de Windows) al descargar la DLL, `hipatia_lib.cpp` exporta `hipatia_mpi_finalize()` (comprobando `MPI_Initialized` y `!MPI_Finalized` antes de `MPI_Finalize()`), registrada en Python mediante `atexit.register(_lib.hipatia_mpi_finalize)`.
- **Anti-oversubscription:** Si `world_size > 1` y el usuario no ha definido `OMP_NUM_THREADS`, se ajusta dinámicamente con `omp_set_num_threads(std::max(1, omp_get_num_procs() / world_size))` para no saturar los núcleos físicos.

### 4.3. Selector Dinámico `HIPATIA_IMPL`
Los adaptadores en `practice/student/` (`thermal_model.py` y `radiation_model.py`) leen la variable de entorno `HIPATIA_IMPL` (`1_Secuencial_Cpp`, `2_OpenMP_Cpp`, `3_MPI_Cpp`, con **`3_MPI_Cpp` por defecto**) para cargar la DLL correspondiente sin editar código Python.

### 4.4. Compilación con MS-MPI en Windows (`-O2`) y Ejecución
```powershell
# Compilar 3_MPI_Cpp generando libhipatia_native.dll dentro de 3_MPI_Cpp/
$env:PATH = "C:\mingw64\bin;C:\Program Files\Microsoft MPI\Bin;$env:PATH"
cmake -S practice/student/3_MPI_Cpp -B practice/student/3_MPI_Cpp/build -G "MinGW Makefiles"
cmake --build practice/student/3_MPI_Cpp/build

# Ejecución en 1 proceso y distribuida con mpiexec
C:\Python314\python.exe -m practice.run_practice
mpiexec -n 2 C:\Python314\python.exe -m practice.run_practice
mpiexec -n 2 C:\Python314\python.exe -m practice.run_practice --sky-model anisotropic
```

### 4.5. Resultados de Validación de `3_MPI_Cpp` (19/19 checks OK)
- `python -m practice.run_practice` (`world_size = 1`): **19/19 CORRECTO** (Thermal máx `5.912e-12`, Rad máx `6.104e-05` / `2.500e-01`).
- `mpiexec -n 2 python -m practice.run_practice` (isótropo): **19/19 CORRECTO** en ambos rangos (Thermal máx `5.912e-12`, Rad máx `6.104e-05` / `2.500e-01`).
- `mpiexec -n 2 python -m practice.run_practice --sky-model anisotropic` (anisótropo): **19/19 CORRECTO** en ambos rangos.
*(Nota: al ejecutar con `mpiexec -n 2`, `practice.run_practice` imprime la salida de validación por cada rango MPI porque `practice/run_practice.py` pertenece a la zona fija no modificable).*

---

## 5. Bloque 4: Exploración en GPU y Ejecución Híbrida (1,50 pts)
- Descarga de núcleos de alta intensidad aritmética en precisión simple (FP32) en GPU:
  - Trazado de rayos masivo $N \times P$.
  - Luminancia de Perez $P \times T$ y proyección matricial $N \times P \times T$.
- Medición rigurosa de tiempos separando transferencias PCIe ($T_{\text{COM}}$) y kernel ($T_{\text{PROC}}$) con sincronización explícita (`cudaDeviceSynchronize`).

---

## 6. Bloque 5: Metodología Experimental, Amdahl/Gustafson y Registro de IA (1,50 pts)
- **Diferenciación conceptual**:
  - Ganancia de lenguaje secuencial: $G = T_{\text{Python}} / T_{\text{C++ (1 hilo)}}$.
  - Speedup paralelo real (Tema 4): $S_N = T_{\text{C++ (1 hilo)}} / T_{\text{C++ (N hilos)}}$.
- **Estudio bidimensional**: Amdahl (escalabilidad fuerte con hilos 1..20) $\times$ Gustafson (escalabilidad por tamaño con `base`, `medium`, `large`, `xlarge`).
- **Registro del Sistema Multiagente de IA**:
  - Roles definidos: Arquitecto de Rendimiento, Desarrollador C++/OpenMP/MPI, Verificador Numérico, Documentador Técnico.
  - Registro de tokens consumidos, prompts y decisiones críticas supervisadas.

---

## 7. Guía Completa de Compilación (Terminal, Makefile y CMake) y Carpeta `Final/`

Esta sección detalla el procedimiento exacto para compilar la biblioteca nativa `libhipatia_native.dll` (Windows) o `libhipatia_native.so` (Linux/WSL) a partir del código fuente C++ con soporte OpenMP, tanto desde una carpeta limpia (`Reto_Optimo/Final/`) como desde `Reto_Optimo/cpp/`.

> [!IMPORTANT] Directiva Obligatoria de Compilación (Sin Flags Agresivas)
> Todas las órdenes de compilación utilizan **`-O2`** (optimización estándar por defecto) y **`-fopenmp`** (para habilitar el paralelismo de memoria compartida). Queda prohibido el uso de `-O3`, `-Ofast`, `-march=native` o `-ffast-math`.

---

### 7.1. Contenido Mínimo Imprescindible en `Reto_Optimo/Final/`

La carpeta `Reto_Optimo/Final/` contiene **únicamente** los ficheros fuente limpios e imprescindibles para compilar la librería desde cero en cualquier equipo (sin binarios `.dll`/`.so`, sin directorios `build/`, ni scripts auxiliares):

```text
Reto_Optimo/Final/
├── CMakeLists.txt              # Receta multiplataforma para CMake (C++17, -O2, OpenMP)
├── Makefile                    # Receta directa para make / mingw32-make (-O2 -fopenmp)
├── include/
│   ├── hipatia_types.h         # Estructuras planas row-major y macro HIPATIA_EXPORT
│   ├── rad_kernel.h            # Cabecera del kernel de radiación (reflected / diffuse)
│   └── thermal_kernel.h        # Cabecera del kernel térmico (CTF + radiosidad O(N³))
└── src/
    ├── hipatia_lib.cpp         # Punto de entrada y wrappers C (extern "C") para ctypes
    ├── rad_kernel.cpp          # Implementación OpenMP de radiación reflejada y difusa
    └── thermal_kernel.cpp      # Implementación OpenMP del balance térmico anual
```

*(Nota: si se compila desde `Final/` y se quiere que Python cargue la librería generada, basta con copiar `libhipatia_native.dll` —o `.so` en Linux— a `Reto_Optimo/cpp/`, que es donde los adaptadores `practice/student/thermal_model.py` y `practice/student/radiation_model.py` la buscan automáticamente).*

---

### 7.2. Requisitos Previos del Entorno (Windows)

En el entorno Windows configurado en el proyecto:
- **Compilador funcional**: `C:\mingw64\bin\g++.exe` (GCC 14.2.0 con soporte OpenMP / `libgomp-1.dll`).
- **CMake y Make**: `C:\mingw64\bin\cmake.exe` y `C:\mingw64\bin\mingw32-make.exe`.
- **Advertencia sobre el PATH**: Si existe una instalación antigua en `C:\MinGW\bin\`, debe anteponerse `C:\mingw64\bin` al `PATH` en la sesión de PowerShell para evitar errores de DLL corruptas y asegurar que Python encuentre `libgomp-1.dll` al cargar la librería compilada con `-fopenmp`:

```powershell
$env:PATH = "C:\mingw64\bin;$env:PATH"
```

---

### 7.3. Opción A: Compilación Directa por Terminal (`g++`)

Es el método más rápido y transparente para generar la librería compartida en un solo paso sin herramientas adicionales.

#### En Windows (PowerShell, desde `Reto_Optimo/Final/` o `Reto_Optimo/cpp/`):
```powershell
cd c:\Users\ahelo\Desktop\Universidad\PPD\Proyecto\Reto_Optimo\Final
$env:PATH = "C:\mingw64\bin;$env:PATH"

g++ -O2 -fopenmp -Wall -Wextra -std=c++17 -shared -Iinclude `
    -o libhipatia_native.dll `
    src/thermal_kernel.cpp src/rad_kernel.cpp src/hipatia_lib.cpp
```

*(Versión en una sola línea sin saltos):*
```powershell
& "C:\mingw64\bin\g++.exe" -O2 -fopenmp -Wall -Wextra -std=c++17 -shared -Iinclude -o libhipatia_native.dll src/thermal_kernel.cpp src/rad_kernel.cpp src/hipatia_lib.cpp
```

#### En Linux / WSL (Bash):
```bash
cd Reto_Optimo/Final
g++ -O2 -fopenmp -Wall -Wextra -std=c++17 -fPIC -shared -Iinclude \
    -o libhipatia_native.so \
    src/thermal_kernel.cpp src/rad_kernel.cpp src/hipatia_lib.cpp
```

**Desglose de flags utilizadas:**
| Flag | Significado |
|------|-------------|
| `-O2` | Optimización estándar por defecto (cumple directiva del profesor; sin `-O3` ni `-march=native`). |
| `-fopenmp` | Habilita las directivas `#pragma omp` y enlaza contra la librería de hilos `libgomp`. |
| `-Wall -Wextra` | Activa avisos del compilador para detectar errores sutiles o variables sin usar. |
| `-std=c++17` | Estándar C++17 requerido por los fuentes. |
| `-shared` | Genera una biblioteca dinámica (`.dll` en Windows, `.so` en Linux) en lugar de un ejecutable. |
| `-fPIC` | Código independiente de posición (necesario en Linux/WSL para bibliotecas `.so`). |
| `-Iinclude` | Añade el subdirectorio `include/` a la ruta de búsqueda de cabeceras `.h`. |

---

### 7.4. Opción B: Compilación con `CMake` (Recomendado para Multiplataforma)

`CMakeLists.txt` detecta automáticamente el compilador, busca OpenMP mediante `find_package(OpenMP)` (con respaldo `-fopenmp` en GCC/MinGW), aplica `-O2` (o `/O2` en MSVC) y genera la librería con el prefijo `lib` (`libhipatia_native.dll` / `libhipatia_native.so`). Se recomienda compilar *out-of-source* dentro de una subcarpeta `build/` para mantener intacto el árbol de código fuente.

#### En Windows (PowerShell con MinGW Makefiles):
```powershell
cd c:\Users\ahelo\Desktop\Universidad\PPD\Proyecto\Reto_Optimo\Final
$env:PATH = "C:\mingw64\bin;$env:PATH"

# 1. Configurar el proyecto en la carpeta build/
cmake -S . -B build -G "MinGW Makefiles"

# 2. Compilar la biblioteca compartida
cmake --build build
```
El binario resultante quedará en `Final/build/libhipatia_native.dll`.

*(Si se compila con Visual Studio / MSVC en lugar de MinGW, omitir `-G "MinGW Makefiles"` y ejecutar `cmake --build build --config Release`)*.

#### En Linux / WSL (Bash):
```bash
cd Reto_Optimo/Final
cmake -S . -B build
cmake --build build -j$(nproc)
```
El binario resultante quedará en `Final/build/libhipatia_native.so`.

#### Limpieza de archivos generados con CMake:
```powershell
Remove-Item build -Recurse -Force   # En Windows PowerShell
# rm -rf build                      # En Linux/WSL
```

---

### 7.5. Opción C: Compilación con `Makefile` (`mingw32-make` / `make`)

El `Makefile` incluido automatiza la compilación incremental por objetos `.o` en `build/` y detecta automáticamente el sistema operativo (`Windows_NT` → `.dll`, Linux → `.so`).

#### En Windows (PowerShell):
```powershell
cd c:\Users\ahelo\Desktop\Universidad\PPD\Proyecto\Reto_Optimo\Final
$env:PATH = "C:\mingw64\bin;$env:PATH"

mingw32-make
```
Para limpiar los objetos y la DLL generada:
```powershell
mingw32-make clean
```

#### En Linux / WSL (Bash):
```bash
cd Reto_Optimo/Final
make
# Para limpiar:
make clean
```

---

### 7.6. Verificación Tras la Compilación

Una vez generada la librería `libhipatia_native.dll` (colocada en `Reto_Optimo/cpp/`), se verifica su carga correcta y los 19 checks oficiales desde `Reto_Optimo/`:

```powershell
cd c:\Users\ahelo\Desktop\Universidad\PPD\Proyecto\Reto_Optimo
$env:PATH = "C:\mingw64\bin;$env:PATH"
$env:OMP_NUM_THREADS = "4"

# Validación completa (19/19 checks) en modo isótropo y anisótropo
C:\Python314\python.exe -m practice.run_practice
C:\Python314\python.exe -m practice.run_practice --sky-model anisotropic
```

---

## 8. Mapa de Arquitectura: Archivos en Python vs. C/C++ (Merges y Splits)

Esta sección documenta la correspondencia exacta entre la base de código original en Python y la arquitectura modular diseñada en C/C++, explicando qué funciones cumple cada archivo y el motivo técnico de cada fusión (*merge*) o división (*split*).

### 8.1. Inventario de Archivos Python

#### A. Zona Fija (`modules/` — Referencia original intacta)
| Módulo | Archivo | Función (1 línea) |
|---|---|---|
| `hipatia_view` | `hipatia_view.py` | Orquesta las 6 etapas del cálculo geométrico de visibilidad y factores de visión. |
| `hipatia_view` | `create_patches.py` | Discretiza la bóveda celeste y el suelo en parches angulares (`sky` y `sink`). |
| `hipatia_view` | `prepare_cells.py` | Prepara geometría de celdas (áreas, normales, centroides) y detecta medianeras. |
| `hipatia_view` | `obstacles_precalculation.py` | Aplica filtros geométricos (F1, F2.1–F2.7) para descartar pares sin visibilidad antes del ray tracing. |
| `hipatia_view` | `ray_tracing.py` | Lanza rayos celda-obstáculo-parche para calcular la matriz de transmisividad solar. |
| `hipatia_view` | `calculate_weights_sky_patches.py` | Calcula los pesos de ángulo sólido de los parches visibles desde cada celda. |
| `hipatia_view` | `calculate_view_factors.py` | Ensambla la matriz de factores de visión ($VF$) entre todas las celdas del distrito. |
| `hipatia_rad` | `hipatia_rad.py` | Orquesta el cálculo anual de radiación solar de onda corta y su balance energético. |
| `hipatia_rad` | `beam_irradiance.py` | Calcula la irradiancia solar directa horaria (incidente y sin obstáculos) por celda. |
| `hipatia_rad` | `diffuse_irradiance.py` | Calcula la irradiancia difusa horaria en modo isótropo o anisótropo de Perez. |
| `hipatia_rad` | `reflected_irradiance.py` | Resuelve en cada hora el sistema lineal de múltiples reflexiones entre superficies. |
| `hipatia_rad` | `global_irradiance.py` | Suma directa + difusa + reflejada para obtener la irradiancia solar global por celda. |
| `hipatia_rad` | `annual_cell_shading_metrics.py` | Calcula métricas mensuales y anuales de sombreado e irradiación solar por celda. |
| `hipatia_rad` | `energy_balance.py` | Audita el balance energético anual del distrito (radiación entrante vs. absorbida/escapada). |
| `hipatia_thermal` | `hipatia_thermal.py` | Ejecuta el bucle horario anual ($T=8.761$) con iteraciones de punto fijo hasta convergencia. |
| `hipatia_thermal` | `long_wave_radiation.py` | Resuelve la radiosidad y el intercambio radiativo de onda larga (Stefan-Boltzmann). |
| `hipatia_thermal` | `surface_balance.py` | Calcula la convolución CTF (*Conduction Transfer Functions*) y el balance convectivo-radiativo. |

#### B. Infraestructura Oficial y Zona del Estudiante (`practice/`)
| Zona | Archivo | Función (1 línea) |
|---|---|---|
| Fija | `practice/run_practice.py` | Punto de entrada CLI oficial que lanza la simulación y muestra el informe de validación. |
| Fija | `practice/infrastructure/contracts.py` | Define las estructuras de datos e interfaces inmutables (`PracticeInputs`, `ExecutionResults`). |
| Fija | `practice/infrastructure/input_loader.py` | Carga desde `data/` los escenarios oficiales (`base`, `medium`, `large`, `xlarge`). |
| Fija | `practice/infrastructure/data_io.py` | Gestiona utilidades de lectura y serialización de datos de entrada/salida. |
| Fija | `practice/infrastructure/runner.py` | Invoca `execute_models` y coordina la ejecución con el validador oficial. |
| Fija | `practice/infrastructure/validation.py` | Ejecuta los 19 checks numéricos comparando las salidas con la referencia oficial. |
| Fija | `practice/infrastructure/output_reference.py` | Carga y gestiona las referencias oficiales de salida para la validación. |
| Fija | `practice/infrastructure/scaled_reference.py` | Gestiona las referencias para tamaños escalados (`medium`, `large`, `xlarge`). |
| **Estudiante** | `practice/student/execution.py` | Orquesta concurrentemente Rama 1 (Geo→Rad) y Rama 2 (Thermal) mediante `ThreadPoolExecutor`. |
| **Estudiante** | `practice/student/geometry_model.py` | Adaptador de Geometría; preserva el contrato `GeometryOutput` delegando en `hipatia_view`. |
| **Estudiante** | `practice/student/radiation_model.py` | Adaptador de Radiación; delega `reflected_irradiance` a C++ vía `ctypes` (con fallback a Python). |
| **Estudiante** | `practice/student/thermal_model.py` | Adaptador Térmico; empaqueta arrays NumPy contiguos y llama al kernel C++ vía `ctypes`. |

---

### 8.2. Inventario de Archivos C/C++ (`cpp/` y `Final/`)

| Archivo | Función (1 línea) |
|---|---|
| `include/hipatia_types.h` | Define structs planas *row-major* (`ThermalInputsPlanar`, `ThermalOutputsPlanar`) y la macro `HIPATIA_EXPORT`. |
| `include/thermal_kernel.h` | Declara la función interna C++ `run_thermal_model_c()`. |
| `include/rad_kernel.h` | Declara las funciones internas C++ `run_reflected_irradiance_c()` y `run_diffuse_isotropic_c()`. |
| `src/thermal_kernel.cpp` | Implementa en C++ + OpenMP la inversión única $O(N^3)$, convolución CTF, radiosidad y balance térmico. |
| `src/rad_kernel.cpp` | Implementa en C++ + OpenMP la inversión única $O(N^3)$ y el producto horario $M \cdot RHS$ (y kernel difuso). |
| `src/hipatia_lib.cpp` | Expone la interfaz C (`extern "C"`) de la DLL/SO consumida por Python vía `ctypes`. |
| `CMakeLists.txt` | Receta multiplataforma CMake con C++17, `-O2` y detección automática de OpenMP. |
| `Makefile` | Receta de compilación incremental para `make` / `mingw32-make` con `-O2 -fopenmp`. |

---

### 8.3. Justificación de Fusiones (*Merges*) y Divisiones (*Splits*)

#### 1. ¿Por qué se fusionaron 3 archivos Python en un único `thermal_kernel.cpp`? (*Merge*)
En Python, el modelo térmico está dividido en `hipatia_thermal.py` (bucle temporal), `long_wave_radiation.py` (radiosidad de onda larga) y `surface_balance.py` (convolución CTF y balance convectivo). En C++ se **fusionaron en `src/thermal_kernel.cpp`** por tres razones:
- **Localidad de caché y reutilización de buffers:** Las tres fases se ejecutan acopladas dentro del mismo bucle de $8.761$ horas y sus iteraciones internas de punto fijo sobre los mismos vectores (`Ebs_o`, `J`, `FF_J`, `history_indoor`, `history_outdoor`). Mantenerlos juntos permite reservar los buffers una sola vez fuera del bucle anual (cero `malloc`/`free` por hora) y mantener los datos calientes en caché L1/L2.
- **Eliminación de sobrecarga de llamadas (FFI/módulos):** Evita cruzar la frontera Python ↔ C++ en cada hora ($8.761$ llamadas); Python solo llama a C++ **1 vez al año**.
- **Orquestación OpenMP unificada:** Permite controlar el *crossover point* (`if(N >= 64)`) y paralelizar los bucles espaciales de CTF, radiosidad y balance dentro de un flujo continuo y homogéneo.

#### 2. ¿Por qué se fusionaron `reflected_irradiance` y `diffuse_irradiance` en `rad_kernel.cpp`? (*Merge*)
En Python existen `reflected_irradiance.py` y `diffuse_irradiance.py` como archivos separados. En C++ se **agruparon en `src/rad_kernel.cpp`** porque:
- Ambos pertenecen al dominio de radiación de onda corta y operan en **precisión simple (`float` / FP32)** con disposición contigua `(N × T)`.
- Comparten lógica auxiliar numérica (como la inversión de matrices `invert_double_matrix`) y el mismo patrón de paralelización temporal/espacial con OpenMP (`schedule(static)`).

#### 3. ¿Por qué se separó `radiation_model.py` en etapas Python + kernel C++ puntual? (*Split de migración*)
En `practice/student/radiation_model.py` no se portaron los 7 archivos de `modules/hipatia_rad/` a C++. Se **aisló (split)** únicamente `reflected_irradiance` en C++, manteniendo en Python las etapas que ya estaban bien vectorizadas con NumPy o tenían bajo peso relativo (`beam`, `diffuse`, `global`, `metrics`, `energy_balance`). Así se atacó el cuello de botella real ($O(N^2 \cdot T)$) sin duplicar innecesariamente lógica de validación/exportación de objetos `District`.

#### 4. ¿Por qué se dividió la librería C++ en `hipatia_types.h`, `hipatia_lib.cpp` y `*_kernel.cpp`? (*Split arquitectónico*)
- **Frontera ABI limpia (`hipatia_types.h` + `hipatia_lib.cpp`):** `ctypes` en Python solo puede enlazar símbolos `extern "C"` y estructuras C puras (*POD*), mientras que los kernels internos usan C++17 (`std::vector`, `std::algorithm`, OpenMP). Separar la fachada de exportación (`hipatia_lib.cpp`) y los tipos de contrato (`hipatia_types.h`) de los algoritmos (`thermal_kernel.cpp`, `rad_kernel.cpp`) evita acoplar la interfaz Python a detalles internos de implementación.
- **Separación por precisión y hardware destino (`thermal_kernel` vs. `rad_kernel`):** `thermal_kernel` requiere doble precisión (**FP64**) y tiene dependencia temporal estricta (CPU/OpenMP), mientras que `rad_kernel` usa precisión simple (**FP32**) y es *embarrassingly parallel* (ideal para futura descarga a **GPU/CUDA**). Mantenerlos en archivos separados permite compilar, perfilar y sustituir cada kernel de forma independiente (por ejemplo, añadiendo un `rad_kernel_cuda.cu` sin tocar `thermal_kernel.cpp`).

---

## 9. Preguntas Clave para la Defensa Presencial (Semana 15)
1. **¿Por qué no se puede paralelizar el bucle temporal de 8.761 horas en Hipatia Thermal?**  
   *Respuesta:* Por la dependencia estricta entre iteraciones (loop-carried dependency): la convolución CTF (`surface_balance.convolution`) necesita las 100 horas previas reales de temperaturas y flujos, además de los predictores de temperatura `temp_old` y `temp_old_old`.
2. **¿Por qué OpenMP penaliza en Thermal tamaño base pero acelera en large/xlarge?**  
   *Respuesta:* En tamaño base ($N_{th}=61$), el tiempo de cómputo por hora es del orden de microsegundos, por lo que la sobrecarga de sincronización de las $\approx 15.000$ barreras de hilos anuales supera al tiempo de cálculo ($T_{\text{SYNC}} > T_{\text{PROC}}$). Al escalar a $N_{th}=1.220$ o $3.050$, el trabajo espacial por paso crece $20\times$ y $50\times$, superando ampliamente el umbral de rentabilidad.
3. **¿Por qué la GPU brilla en View y Rad pero no en Thermal?**  
   *Respuesta:* View y Rad son problemas *embarrassingly parallel* en FP32 ($\approx 9\text{ TFLOPS}$ en la RTX 3050). Thermal es un bucle secuencial de 8.761 pasos con problemas pequeños que requieren precisión doble FP64 (severamente recortada a 1:64 en arquitecturas GeForce).
4. **¿Por qué `schedule(dynamic)` supera a `static` en ray tracing en CPU híbrida?**  
   *Respuesta:* Existen celdas medianeras que se descartan en 0 segundos y celdas con cientos de obstáculos candidatos, además de la coexistencia de P-cores rápidos y E-cores lentos; la asignación estática dejaría hilos ociosos mientras otros siguen calculando.
5. **¿Por qué es clave la factorización única en `reflected_irradiance`?**  
   *Respuesta:* La matriz $(I - \text{diag}(\rho) \cdot VF)$ es $N \times N$ e invariante en el tiempo. Factorizar o invertir una sola vez $O(N^3)$ permite reducir las 8.760 horas a multiplicaciones matriz-vector $O(N^2 \cdot T)$.

---

## 10. Bloque 4: Exploración en GPU y Viabilidad en NVIDIA RTX 3050 (`4_GPU_Cpp/`)

### 10.1. Análisis de Viabilidad por Modelo en Arquitectura Ampere (RTX 3050, 8 GB)

La tarjeta **NVIDIA RTX 3050 (8 GB GDDR6)** del clúster de laboratorio pertenece a la arquitectura **Ampere** de consumo (`GA106`/`GA107`), caracterizada por un rendimiento pico cercano a **~9 TFLOPS en simple precisión (FP32)** frente a una unidad **FP64 recortada en proporción 1:64** (~0,14 TFLOPS). Este perfil hardware determina qué ramas del DAG de Hipatia son viables en GPU:

| Submodelo | Precisión | Patrón de Paralelismo | Viabilidad en RTX 3050 | Justificación Técnica |
|---|---|---|---|---|
| **`Hipatia Rad`** (`M · RHS`, Perez) | **FP32 (`float`)** | Masivo ($N \times T$ y $P \times T$) | **Óptima** | La propagación de irradiancia reflejada $O(N^2 \cdot T)$ y el modelo difuso de Perez operan en `float` sin dependencias entre celdas ni entre horas. En tamaños `medium`, `large` y `xlarge`, la densidad aritmética amortiza sobradamente la transferencia por el bus PCIe. |
| **`Hipatia View`** (Visibilidad / Rayos) | **FP32 (`float`)** | Masivo ($N \times P$) | **Óptima** | El trazado de rayos y filtrado de obstáculos entre pares `(celda, parche)` es *embarrassingly parallel* en FP32, aunque requiere portar la estructura espacial BVH/malla a memoria plana de dispositivo. |
| **`Hipatia Thermal`** | **FP64 (`double`)** | Bucle temporal secuencial ($T=8.761$) | **Descartada** | Presenta una dependencia temporal estricta (ventana CTF de 100 h) que impone $\approx 15.000$ sincronizaciones anuales host-device, además de exigir doble precisión FP64 (recortada a 1:64 en RTX 3050). |

### 10.2. Implementación Portable con OpenMP Target Offloading

Para garantizar que el código compile y supere **19/19 checks** tanto en portátiles Windows sin GPU dedicada como en los nodos con RTX 3050 del laboratorio, `practice/student/4_GPU_Cpp/src/rad_kernel.cpp` implementa descarga portable sobre el bucle $M \cdot RHS$ en FP32:

- **Detección automática de dispositivo:** Consulta `omp_get_num_devices() > 0` en tiempo de ejecución. Si existe GPU disponible, transfiere `M_f32`, `rhs_f32` y `has_rad` con `#pragma omp target enter data`, ejecuta el kernel con `#pragma omp target teams distribute parallel for collapse(2) map(to:...) map(from:...)` y recupera `reflected_irradiance` con `#pragma omp target exit data`. Si no hay GPU (`0` dispositivos), realiza *fallback* automático a CPU multi-hilo OpenMP.
- **Instrumentación separada (PCIe vs. Kernel):** Mide de forma independiente `t_pcie_s` (suma de transferencias Host $\rightarrow$ Device y Device $\rightarrow$ Host) y `t_kernel_s` (ejecución neta del kernel), accesibles desde C y Python mediante `hipatia_gpu_get_last_timings()`.

### 10.3. Compilación y Validación de `4_GPU_Cpp`

- **Compilación portable en Windows (MinGW-w64, `-O2` obligatorio):**
  ```powershell
  mingw32-make -C practice\student\4_GPU_Cpp
  ```
- **Compilación con descarga NVPTX en nodo de laboratorio con RTX 3050 (Linux/GCC o Clang con soporte `nvptx-none`):**
  ```bash
  g++ -O2 -fopenmp -foffload=nvptx-none -Wall -Wextra -std=c++17 -fPIC \
      -Ipractice/student/4_GPU_Cpp/include \
      practice/student/4_GPU_Cpp/src/*.cpp \
      -shared -o practice/student/4_GPU_Cpp/libhipatia_native.so
  ```
- **Validación estricta (19/19 checks):**
  ```powershell
  $env:HIPATIA_IMPL="4_GPU_Cpp"
  python -m practice.run_practice --problem-size base --sky-model isotropic
  python -m practice.run_practice --problem-size base --sky-model anisotropic
  ```

---

## 11. Bloque 5: Metodología Experimental y Benchmarks (`benchmarks/`)

### 11.1. Rigor Metodológico y Métricas

Con el fin de no distorsionar el análisis de escalabilidad, se separa estrictamente la mejora debida al cambio de lenguaje/compilador del paralelismo real:

1. **Región cronometrada aislada:** Se carga `load_practice_inputs(...)` fuera del cronómetro y se mide únicamente `execute_models(inputs)` con `time.perf_counter()` (`t_total_s`) junto con el desglose por submodelo (`t_view_s`, `t_rad_s`, `t_thermal_s`), sin incluir E/S de disco ni `validate_results`.
2. **Protocolo estadístico:** Cada configuración ejecuta **1 iteración de *warm-up* descartada** en un subproceso limpio (`HIPATIA_IMPL`, `OMP_NUM_THREADS`) seguida de repeticiones adaptativas:
   - `base` y `medium`: **5 repeticiones** en todas las implementaciones.
   - `large`: **3 repeticiones** en C++/OpenMP/MPI y **2 repeticiones** en Python.
   - `xlarge`: **3 repeticiones** en C++/OpenMP/MPI y **1 repetición** en Python (omitible con `--skip-slow-python`).
3. **Definición de métricas:**
   - **Ganancia de Lenguaje:** $G_{\text{lang}} = T_{\text{Python}} / T_{\text{C++ 1 hilo}}$.
   - **Speedup Paralelo real:** $S_N = T_{\text{C++ 1 hilo}} / T_{\text{C++ } N \text{ hilos}}$.
   - **Eficiencia Paralela:** $E_N = S_N / N$.

### 11.2. Comandos de Ejecución

- **Suite local (`0_Secuencial_Python`, `1_Secuencial_Cpp`, `2_OpenMP_Cpp` de `1` a `os.cpu_count()` hilos):**
  ```powershell
  python benchmarks\scripts\run_benchmarks.py --suite local --sizes base medium large xlarge --sky-models isotropic anisotropic --overwrite
  ```
  *(Añadir `--skip-slow-python` para omitir `0_Secuencial_Python` en `xlarge`.)*
- **Suite distribuida MPI en el clúster del laboratorio (`3_MPI_Cpp`):**
  ```powershell
  python benchmarks\scripts\run_benchmarks.py --suite mpi --mpi-ranks 1 2 4 --sizes base medium large xlarge --sky-models isotropic anisotropic
  ```
- **Generación de las 5 gráficas (300 DPI, PNG):**
  ```powershell
  python benchmarks\scripts\generate_plots.py
  ```

### 11.3. Esquema de Resultados y Gráficas Generadas

- `benchmarks/results/raw_benchmarks.csv` (con *flush* tras cada fila): `timestamp, suite, impl, sky_model, problem_size, mpi_ranks, omp_threads, rep_id, t_total_s, t_view_s, t_rad_s, t_thermal_s`.
- `benchmarks/results/summary_benchmarks.csv`: media, mediana, desviación estándar, mínimo, máximo, IQR, `language_gain`, `speedup_parallel` y `efficiency`.
- Gráficas generadas en `benchmarks/plots/`:
  1. `01_language_gain_bar.png`: Comparativa en escala logarítmica de tiempos y ganancia de lenguaje (`Python` vs `C++ 1h` vs `OpenMP máx. hilos`).
  2. `02_amdahl_strong_scaling.png`: Escalabilidad fuerte (**Amdahl**) de $S_N$ y $E_N$ frente al número de hilos OpenMP y la línea ideal $S_N = N$.
  3. `03_gustafson_size_scaling.png`: Escalabilidad por tamaño (**Gustafson**) de `base` a `xlarge`, señalando el punto de cruce (*crossover*) de `Thermal` ($N_{th} \geq 64$).
  4. `04_boxplots_dispersion.png`: Diagramas de cajas y bigotes con la dispersión entre repeticiones.
  5. `05_model_breakdown_stacked.png`: Desglose apilado por submodelo (`View`, `Rad`, `Thermal`) comparando modos `isotropic` y `anisotropic`.

---

## 12. Guía Rápida Manual: Compilación de DLLs y Validación (19/19 Checks) por Carpeta

Esta guía reúne los comandos exactos para compilar manualmente `libhipatia_native.dll` en cada carpeta C++ y validar todas las implementaciones (`0_Secuencial_Python` a `4_GPU_Cpp`) desde terminal en Windows.

### 12.1. Preparación de Entorno en Windows (PowerShell y CMD)

Antes de compilar o ejecutar versiones nativas (`g++`, OpenMP, MS-MPI), añade las rutas de MinGW-w64 y Microsoft MPI al `PATH` de la sesión actual (en MSYS2 UCRT64/MinGW64 ajusta la ruta a `C:\msys64\ucrt64\bin` si procede):

#### PowerShell
```powershell
# Verificar rutas disponibles y añadirlas al PATH de la sesión
$env:PATH = "C:\mingw64\bin;C:\Program Files\Microsoft MPI\Bin;" + $env:PATH
g++ --version
mingw32-make --version
mpiexec -help | Select-Object -First 3

# (Opcional/Necesario para MPI multi-proceso en Windows) Iniciar el servicio de MS-MPI (como Administrador)
net start msmpilaunchsvc
```

#### CMD (Símbolo del sistema)
```cmd
set PATH=C:\mingw64\bin;C:\Program Files\Microsoft MPI\Bin;%PATH%
g++ --version
mingw32-make --version
mpiexec

:: Iniciar servicio MS-MPI (ejecutar CMD como Administrador)
net start msmpilaunchsvc
```

---

### 12.2. Compilación Manual Carpeta por Carpeta (`libhipatia_native.dll`)

> **Regla obligatoria:** Todas las compilaciones deben usar `-O2` (prohibido `-O3`, `-march=native` o `-ffast-math`) y dejar `libhipatia_native.dll` dentro de su propia carpeta.

#### 1. `practice/student/1_Secuencial_Cpp/`
* **Opción 1 — Comando directo `g++` (desde `practice\student\1_Secuencial_Cpp\`):**
  ```powershell
  cd practice\student\1_Secuencial_Cpp
  g++ -O2 -Wall -Wextra -std=c++17 -fPIC -Iinclude -shared -static-libgcc -static-libstdc++ src\hipatia_lib.cpp src\rad_kernel.cpp src\thermal_kernel.cpp -o libhipatia_native.dll
  ```
  *Flags:* `-O2` (optimización estándar obligatoria), `-Wall -Wextra` (avisos estrictos), `-std=c++17`, `-Iinclude` (cabeceras locales), `-shared` (genera DLL), `-static-libgcc -static-libstdc++` (enlaza runtime C/C++ estáticamente para portabilidad sin OpenMP).

* **Opción 2 — Con `Makefile` o `cmake` + `mingw32-make`:**
  ```powershell
  # Con Makefile (genera libhipatia_native.dll directamente en la carpeta)
  cd practice\student\1_Secuencial_Cpp
  mingw32-make clean; mingw32-make

  # Con CMake (CMakeLists.txt configura RUNTIME_OUTPUT_DIRECTORY en la propia carpeta)
  cmake -S . -B build -G "MinGW Makefiles"
  cmake --build build
  ```

#### 2. `practice/student/2_OpenMP_Cpp/`
* **Opción 1 — Comando directo `g++` (desde `practice\student\2_OpenMP_Cpp\`):**
  ```powershell
  cd practice\student\2_OpenMP_Cpp
  g++ -O2 -fopenmp -Wall -Wextra -std=c++17 -fPIC -Iinclude -shared src\hipatia_lib.cpp src\rad_kernel.cpp src\thermal_kernel.cpp -o libhipatia_native.dll
  ```
  *Flags:* Añade `-fopenmp` tanto en compilación como en enlazado para habilitar las directivas OpenMP y enlazar `libgomp`.

* **Opción 2 — Con `Makefile` o `cmake` + `mingw32-make`:**
  ```powershell
  # Con Makefile (genera libhipatia_native.dll directamente en la carpeta)
  cd practice\student\2_OpenMP_Cpp
  mingw32-make clean; mingw32-make

  # Con CMake (copia la DLL desde build\ a la raíz de la carpeta)
  cmake -S . -B build -G "MinGW Makefiles"
  cmake --build build
  copy build\libhipatia_native.dll .
  ```

#### 3. `practice/student/3_MPI_Cpp/`
* **Opción 1 — Comando directo `g++` (desde `practice\student\3_MPI_Cpp\`):**
  ```powershell
  cd practice\student\3_MPI_Cpp
  g++ -O2 -fopenmp -Wall -Wextra -std=c++17 -fPIC -Iinclude -I"C:/Program Files (x86)/Microsoft SDKs/MPI/Include" -shared src\hipatia_lib.cpp src\rad_kernel.cpp src\thermal_kernel.cpp "C:/Program Files (x86)/Microsoft SDKs/MPI/Lib/x64/msmpi.lib" -o libhipatia_native.dll
  ```
  *Flags:* `-I"C:/Program Files (x86)/Microsoft SDKs/MPI/Include"` aporta `mpi.h`; `"C:/Program Files (x86)/Microsoft SDKs/MPI/Lib/x64/msmpi.lib"` enlaza la librería de importación de MS-MPI x64 junto con `-fopenmp` para el modo híbrido MPI + OpenMP.

* **Opción 2 — Con `Makefile` o `cmake` + `mingw32-make`:**
  ```powershell
  # Con Makefile (genera libhipatia_native.dll directamente en la carpeta)
  cd practice\student\3_MPI_Cpp
  mingw32-make clean; mingw32-make

  # Con CMake (CMakeLists.txt configura RUNTIME_OUTPUT_DIRECTORY en la propia carpeta)
  cmake -S . -B build -G "MinGW Makefiles"
  cmake --build build
  ```

#### 4. `practice/student/4_GPU_Cpp/`
* **Opción 1 — Comando directo `g++` (desde `practice\student\4_GPU_Cpp\`):**
  ```powershell
  cd practice\student\4_GPU_Cpp
  g++ -O2 -fopenmp -Wall -Wextra -std=c++17 -fPIC -Iinclude -shared src\hipatia_lib.cpp src\rad_kernel.cpp src\thermal_kernel.cpp -o libhipatia_native.dll
  ```
  *Flags:* `-O2 -fopenmp -Wall -Wextra -std=c++17` compila el código portable con `#pragma omp target` y fallback automático en CPU cuando `omp_get_num_devices() == 0`. *(En nodos Linux con GPU NVIDIA RTX 3050 y toolchain NVPTX, añadir `-foffload=nvptx-none` y generar `libhipatia_native.so`.)*

* **Opción 2 — Con `Makefile` o `cmake` + `mingw32-make`:**
  ```powershell
  # Con Makefile (genera libhipatia_native.dll directamente en la carpeta)
  cd practice\student\4_GPU_Cpp
  mingw32-make clean; mingw32-make

  # Con CMake (copia la DLL desde build\ a la raíz de la carpeta)
  cmake -S . -B build -G "MinGW Makefiles"
  cmake --build build
  copy build\libhipatia_native.dll .
  ```

---

### 12.3. Validación Manual Paso a Paso (`python -m practice.run_practice`)

Los adaptadores `practice/student/radiation_model.py` y `practice/student/thermal_model.py` seleccionan la implementación mediante la variable de entorno **`HIPATIA_IMPL`** (por defecto `3_MPI_Cpp`). Todos los comandos deben ejecutarse desde la raíz del proyecto (`Reto_Final\`).

#### Selección de implementación en PowerShell vs. CMD

| Implementación | PowerShell | CMD |
|---|---|---|
| `0_Secuencial_Python` (sin DLL) | `$env:HIPATIA_IMPL="0_Secuencial_Python"` | `set HIPATIA_IMPL=0_Secuencial_Python` |
| `1_Secuencial_Cpp` | `$env:HIPATIA_IMPL="1_Secuencial_Cpp"` | `set HIPATIA_IMPL=1_Secuencial_Cpp` |
| `2_OpenMP_Cpp` | `$env:HIPATIA_IMPL="2_OpenMP_Cpp"; $env:OMP_NUM_THREADS="8"` | `set HIPATIA_IMPL=2_OpenMP_Cpp && set OMP_NUM_THREADS=8` |
| `3_MPI_Cpp` | `$env:HIPATIA_IMPL="3_MPI_Cpp"; $env:OMP_NUM_THREADS="4"` | `set HIPATIA_IMPL=3_MPI_Cpp && set OMP_NUM_THREADS=4` |
| `4_GPU_Cpp` | `$env:HIPATIA_IMPL="4_GPU_Cpp"` | `set HIPATIA_IMPL=4_GPU_Cpp` |

#### Comandos de validación por versión

1. **`0_Secuencial_Python` (referencia pura en Python):**
   ```powershell
   $env:HIPATIA_IMPL="0_Secuencial_Python"
   python -m practice.run_practice
   python -m practice.run_practice --sky-model anisotropic
   python -m practice.run_practice --sky-model anisotropic --problem-size medium
   ```

2. **`1_Secuencial_Cpp`:**
   ```powershell
   $env:HIPATIA_IMPL="1_Secuencial_Cpp"
   python -m practice.run_practice
   python -m practice.run_practice --sky-model anisotropic
   python -m practice.run_practice --sky-model anisotropic --problem-size medium
   ```

3. **`2_OpenMP_Cpp` (ajustando `OMP_NUM_THREADS`):**
   ```powershell
   $env:HIPATIA_IMPL="2_OpenMP_Cpp"
   $env:OMP_NUM_THREADS="8"
   python -m practice.run_practice
   python -m practice.run_practice --sky-model anisotropic
   python -m practice.run_practice --sky-model anisotropic --problem-size medium
   # Escalado adicional: --problem-size large | --problem-size xlarge
   ```

4. **`3_MPI_Cpp` (ejecución distribuida con `mpiexec`):**
   ```powershell
   $env:HIPATIA_IMPL="3_MPI_Cpp"
   $env:OMP_NUM_THREADS="4"
   mpiexec -n 2 python -m practice.run_practice
   mpiexec -n 2 python -m practice.run_practice --sky-model anisotropic
   mpiexec -n 4 python -m practice.run_practice --sky-model anisotropic --problem-size medium
   # Escalado adicional: --problem-size large | --problem-size xlarge
   ```
   *(En CMD, sustituir `$env:VAR="valor"` por `set VAR=valor` antes de invocar `mpiexec` o `python`.)*

5. **`4_GPU_Cpp` (OpenMP Target Offloading / fallback CPU):**
   ```powershell
   $env:HIPATIA_IMPL="4_GPU_Cpp"
   python -m practice.run_practice
   python -m practice.run_practice --sky-model anisotropic
   python -m practice.run_practice --sky-model anisotropic --problem-size medium
   ```

#### Criterio de aceptación en consola (`19/19 checks OK`)

La validación es correcta únicamente cuando los **19 checks** muestran `[OK   ]` y el resumen final imprime:

```text
VALIDACIÓN
  [OK   ] geometry.view_factors: ... (error máximo: <= 1.000e-04)
  [OK   ] geometry.transmissivity: ...
  [OK   ] geometry.details: ...
  [OK   ] radiation.global_irradiance: ... (atol=1.0e-04, rtol=1.0e-06)
  [OK   ] radiation.components: ... (atol=1.0e-04, rtol=1.0e-06)
  [OK   ] radiation.metrics: ...
  [OK   ] radiation.global_sum: ...
  [OK   ] radiation.energy_balance: ...
  [OK   ] radiation.energy_consistency: ...
  [OK   ] thermal.surface_temperature_indoor: ... (error máximo ~1e-12)
  [OK   ] thermal.surface_temperature_outdoor: ... (error máximo ~1e-13)
  [OK   ] thermal.surface_heat_flux_indoor: ... (error máximo ~1e-12)
  [OK   ] thermal.surface_heat_flux_outdoor: ... (error máximo ~1e-12)
  [OK   ] thermal.surface_radiant_heat_flux: ... (error máximo ~1e-12)
  [OK   ] thermal.surface_long_radiant_heat_flux: ... (error máximo ~1e-12)
  [OK   ] thermal.surface_radiosity: ... (error máximo ~1e-12)
  [OK   ] thermal.number_iterations: ... (error máximo: 0.000e+00)
  [OK   ] thermal.convergence_indoor: ... (error máximo: 0.000e+00)
  [OK   ] thermal.convergence_outdoor: ... (error máximo: 0.000e+00)

RESULTADO GLOBAL: CORRECTO
```


### Actualización para Sección 2 (`2.2` y `2.3`): Optimización de Localidad de Caché y Vectorización bajo `-O2`

#### 2.2. Portabilidad y Optimización de Hipatia Thermal (`1_Secuencial_Cpp/src/thermal_kernel.cpp`)
- **Inversión única Gauss-Jordan $O(N_{th}^3)$ con recorte triangular (`k = col`)**: La matriz $F = FF \cdot \text{diag}(\varepsilon - 1) + I$ es invariante en el tiempo. Se precalcula e invierte una única vez al inicio mediante Gauss-Jordan con pivoteo parcial en `double` (FP64), comenzando la normalización y eliminación en `k = col` (ahorro del ~25 % de operaciones al evitar columnas nulas inferiores).
- **Inversión de bucles en la convolución histórica CTF**: El bucle de memoria térmica se reordenó poniendo el índice temporal pasado `k` (`0..h`) en el exterior y el índice espacial `j` (`0..N`) en el interior. De este modo, los 8 vectores planos de coeficientes (`coeff_*_ctf_flip`) y de estado (`temperature_*`, `heat_flux_*`) se leen con *stride-1* contiguo en caché L1/L2, habilitando la auto-vectorización SIMD bajo `-O2` sin alterar el orden de suma por celda (error máximo $\sim 10^{-12}$).
- **Desenrollado $\times 4$ en productos matriz-vector**: Los productos $J = F^{-1} \cdot Ebs_o$ y $FF_J = FF \cdot J$ emplean 4 acumuladores independientes (`s0..s3`) para ocultar la latencia de suma en coma flotante FP64.

#### 2.3. Portabilidad y Optimización de Hipatia Rad (`1_Secuencial_Cpp/src/rad_kernel.cpp`)
- **Diagnóstico frente al baseline de Python (OpenBLAS/LAPACK)**: El análisis por submodelo demostró que `0_Secuencial_Python` delega `np.linalg.inv` y `@` en librerías C/Fortran vectorizadas (OpenBLAS con AVX2/FMA), mientras que un producto escalar estándar en C++ (`sum += m[k] * rhs[k]`) bajo `-O2` (sin `-ffast-math` ni `-march=native`) queda limitado por la dependencia de latencia en coma flotante al no poder reordenar sumas IEEE-754.
- **Compactación diurna + bucle SAXPY desenrollado $\times 4$**:
  1. Se filtran previamente las columnas horarias con radiación estrictamente nula (`r > 0.0f`, horas nocturnas), compactando únicamente las `T_day` ($\approx 4.380$) horas activas en un buffer contiguo `rhs_day[N * T_day]` en simple precisión (`float`).
  2. Se invierte el orden de bucles (`i` exterior $\rightarrow$ `k` desenrollado de 4 en 4 $\rightarrow$ `td` en el interior) para ejecutar operaciones **SAXPY** vectorizables bajo `-O2` con acceso contiguo *stride-1*:
     ```cpp
     out_i[td] += m0 * r0[td] + m1 * r1[td] + m2 * r2[td] + m3 * r3[td];
     ```
- **Precisión mixta controlada (FP32 en memoria / FP64 en acumulación)**: `M` y `rhs_day` se almacenan en `float` para reducir a la mitad el ancho de banda de memoria, pero el vector acumulador por fila `out_i` se mantiene en `double` (`std::vector<double>`) antes del cast final a `float`. Esto elimina la deriva de redondeo de 5 ULPs (`3.052e-04 > atol=1.0e-04`) al escalar de `base` ($N=1.416$) a `medium` ($N=2.832$) en modo anisótropo, superando **19/19 checks** en todos los tamaños.

---

### Actualización para Sección 3 (`3.2`, `3.3` y `3.6`): Refinamiento OpenMP (`2_OpenMP_Cpp/`)

#### 3.2. Fusión de Barreras y Umbral Configurable `HIPATIA_THERMAL_OMP_MIN_N`
- **Reducción de barreras por iteración (de ~9 a ~5)**: Dentro del bucle iterativo de punto fijo de `thermal_kernel.cpp`, se fusionaron los bucles espaciales independientes (`FF_J`, `qrdl`, balance convectivo-radiativo CTF, error relativo y actualización de `old_*_iter`), reduciendo casi a la mitad las sincronizaciones anuales (~600.000 barreras) manteniendo equivalencia bit a bit.
- **Calibración experimental del punto de cruce (`HIPATIA_THERMAL_OMP_MIN_N=512`)**:
  - En tamaño `base` ($N_{th} = 61$), forzar OpenMP penalizaba `Thermal` de `0,084 s` a `~0,80 s`.
  - En tamaño `medium` ($N_{th} = 305$), con umbral `128`, `Thermal` seguía degradándose de `1,58 s` (1 hilo) a `6,14 s` (8 hilos) debido a la sobrecarga de sincronización y la contención de hilos/caché con `Hipatia View` ejecutándose concurrentemente.
  - Se parametrizó el umbral mediante la variable de entorno **`HIPATIA_THERMAL_OMP_MIN_N`** (valor por defecto **`512`**), manteniendo `Thermal` secuencial en `base` (`~0,12 s`) y `medium` (`~1,56 s`) y activando OpenMP en `large` ($N_{th} = 1.220$) y `xlarge` ($N_{th} = 3.050$). Fijando `HIPATIA_THERMAL_OMP_MIN_N=0` se puede forzar el modo paralelo en `base`/`medium` para demostrar experimentalmente la penalización por barreras.

#### 3.3. Estrategia OpenMP en `rad_kernel.cpp`
- **Inversión Gauss-Jordan en región paralela única**: Se abre `#pragma omp parallel if(n >= 512)` una sola vez fuera del bucle `col` (con `#pragma omp single` para pivoteo/normalización y `#pragma omp for schedule(static)` para la eliminación por filas), evitando crear $N$ regiones paralelas seguidas.
- **Reparto dinámico en $M = VF \cdot A^{-1}$**: Se aplica `schedule(dynamic, 16)` para compensar el desbalanceo producido al saltar entradas nulas de `VF` (`|vf| > 1e-12`).
- **SAXPY paralelo con acumuladores privados por hilo**: `#pragma omp parallel for schedule(static)` sobre las filas `i`, declarando el vector `std::vector<double> out_i(T_day, 0.0)` privado dentro de la región paralela y reutilizándolo entre iteraciones mediante `std::fill` (cero asignaciones dinámicas internas).

---

### Actualización para Sección 4 (`4.1`): Hibridación MPI + OpenMP Orientada a Minimizar Red (`3_MPI_Cpp/`)

- **Descomposición espacial por bloques contiguos (`[i_start, i_end)`)**:
  - En `rad_kernel.cpp`, cada rango MPI calcula únicamente sus `local_N` filas de $M = VF \cdot A^{-1}$ y ejecuta el bucle SAXPY $\times 4$ paralelizado con OpenMP sobre su subbloque, realizando **un único `MPI_Allgatherv` final** (`MPI_FLOAT`) para distribuir la matriz completa `N x T` a todos los rangos.
  - En `thermal_kernel.cpp`, cada rango mantiene localmente su franja de celdas durante los $T = 8.761$ pasos horarios (aprovechando que la convolución CTF es local a cada celda), sincronizando en cada iteración únicamente los vectores de tamaño $N$ (`Ebs_o`, `J` vía `MPI_Allgatherv`) y la convergencia global (`MPI_Allreduce` con `MPI_LAND`), y realizando **un único `MPI_Allgatherv` al finalizar el año** para reconstruir los 7 arrays de salida `[T][N]`.
- **Contención en nodo único vs. clúster distribuido**: Al ejecutar `mpiexec -n 2` o `-n 4` en un mismo equipo portátil, `Hipatia View` (Python) se instancia en cada rango compitiendo por los mismos núcleos físicos (`View` pasa de `1,77 s` a `5,03 s` con 4 rangos). Por ello, la suite `--suite mpi` debe evaluarse distribuida entre los 4 nodos independientes del laboratorio.

---

### Actualización para Sección 10.3 y 12.2.4: Compilación Portable de `4_GPU_Cpp` en Windows (`-foffload=disable`)

- Con MinGW-w64 GCC 14.2 en Windows (sin toolchain CUDA/NVPTX instalada), la compilación de `#pragma omp target` falla en tiempo de enlazado con `lto-wrapper.exe: could not find accel/nvptx-none/mkoffload`.
- Se incorporó **`-foffload=disable`** en `CXXFLAGS` y `LDFLAGS` de `practice/student/4_GPU_Cpp/Makefile` y `CMakeLists.txt`, permitiendo compilar `libhipatia_native.dll` en Windows con ejecución multihilo CPU automática y manteniendo la compatibilidad directa con `-foffload=nvptx-none` en los nodos Linux con NVIDIA RTX 3050.

---

### Actualización para Sección 11.4 y 11.5: Resultados Experimentales Reales y Registro de Decisiones con IA

#### 11.4. Tabla de Resultados Experimentales Medidos (Medianas, Suite Local)

Mediciones ejecutadas en portátil Windows 11 (8 hilos lógicos, compilación estricta `-O2`, 1 *warm-up* + 3 repeticiones, umbral `HIPATIA_THERMAL_OMP_MIN_N=512`):

| Escenario (`size` / `sky`) | Implementación | Hilos | `View` (s) | `Rad` (s) | `Thermal` (s) | **Total (s)** | Ganancia / Speedup clave |
|---|---|---:|---:|---:|---:|---:|---|
| `base` / `isotropic` | `0_Secuencial_Python` | 1 | 1,693 | 2,349 | 1,830 | **5,873** | Baseline referencia |
| `base` / `isotropic` | `1_Secuencial_Cpp` | 1 | 1,688 | 4,710 | **0,083** | **6,481** | **22,05×** ganancia lenguaje en `Thermal` |
| `base` / `isotropic` | `2_OpenMP_Cpp` | 1 | 1,702 | 4,733 | 0,124 | **6,564** | Baseline paralelo 1H |
| `base` / `isotropic` | `2_OpenMP_Cpp` | 2 | 1,696 | 3,078 | 0,123 | **4,902** | $S_2 = 1,54\times$ en `Rad` |
| `base` / `isotropic` | `2_OpenMP_Cpp` | 4 | 1,705 | 2,368 | 0,122 | **4,187** | $S_4 = 2,00\times$ en `Rad` |
| `base` / `isotropic` | `2_OpenMP_Cpp` | 8 | 1,710 | **2,108** | **0,125** | **3,944** | **$S_8 = 2,25\times$ en `Rad` (1,49× más rápido que Python)** |
| `base` / `anisotropic` | `0_Secuencial_Python` | 1 | 1,708 | 5,247 | 1,827 | **8,783** | Baseline anisótropo |
| `base` / `anisotropic` | `1_Secuencial_Cpp` | 1 | 1,769 | 8,335 | **0,085** | **10,179** | **21,49×** ganancia lenguaje en `Thermal` |
| `base` / `anisotropic` | `2_OpenMP_Cpp` | 8 | 1,747 | **4,628** | **0,130** | **6,510** | **$S_8 = 1,66\times$ en `Rad` (1,35× más rápido que Python)** |
| `medium` / `isotropic` | `0_Secuencial_Python` | 1 | 5,099 | 7,179 | 2,432 | **14,684** | Baseline `medium` (OpenBLAS multihilo) |
| `medium` / `isotropic` | `1_Secuencial_Cpp` | 1 | 5,159 | 21,615 | **1,482** | **28,394** | **1,64×** ganancia lenguaje en `Thermal` |
| `medium` / `isotropic` | `2_OpenMP_Cpp` | 1 | 5,408 | 20,907 | 1,656 | **28,402** | Baseline paralelo `medium` |
| `medium` / `isotropic` | `2_OpenMP_Cpp` | 2 | 5,148 | 14,246 | 1,577 | **20,976** | $S_2 = 1,47\times$ en `Rad` |
| `medium` / `isotropic` | `2_OpenMP_Cpp` | 4 | 5,193 | 11,220 | 1,565 | **18,037** | $S_4 = 1,86\times$ en `Rad` |
| `medium` / `isotropic` | `2_OpenMP_Cpp` | 8 | 5,184 | **10,814** | **1,561** | **17,549** | **$S_8 = 1,93\times$ en `Rad` ($1,97\times$ en mejor rep.)** |

#### 11.5. Control de Anomalías Experimentales y Supervisión de IA (Bloque 5)
- **Sobresuscripción OpenBLAS vs. OpenMP**: Al ejecutar `Hipatia View` (Python/NumPy) en paralelo con OpenMP a 16–20 hilos, OpenBLAS compite por los mismos núcleos lógicos provocando contención (`View` pasa de `2,1 s` a `8,8 s`). Se mitiga fijando `OPENBLAS_NUM_THREADS=1` y `MKL_NUM_THREADS=1` en el entorno del subproceso cuando `OMP_NUM_THREADS > 1`.
- **Estrangulamiento térmico (*Thermal Throttling*) y suspensiones del SO**: En baterías largas sobre portátil se observó degradación progresiva entre repeticiones consecutivas y un evento aislado de suspensión del SO (`1083,09 s` en `medium anisotropic`), lo que justifica el uso de la **mediana** e **IQR** y el filtrado de anomalías de sistema en `raw_benchmarks.csv`.
- **Auditoría de propuestas de IA**:
  - Se rechazó explícitamente la sugerencia de activar `-ffast-math` para cumplir la directiva docente de compilación (`-O2`), resolviendo la vectorización mediante transformación algorítmica a **SAXPY**.
  - Se corrigió el fallo de precisión FP32 en `medium anisotropic` (`3.052e-04`) manteniendo el acumulador de filas en `double` sin perder ancho de banda en memoria.
  - Se recalibró el umbral de *crossover* térmico de `64` $\rightarrow$ `128` $\rightarrow$ `512` tras medir experimentalmente la penalización por barreras en $N_{th} = 305$.
  

  ---

## 13. Decisiones de Diseño: Priorización de Kernels (Análisis Coste-Beneficio de `Hipatia View`)

Durante la planificación de la migración a C++17 se evaluó la posibilidad de portar también el modelo geométrico (`practice/student/geometry_model.py` $\rightarrow$ `modules/hipatia_view/`). Tras analizar su arquitectura y los perfiles de ejecución reales, se tomó la decisión fundamentada de **mantener `Hipatia View` en Python** y concentrar el esfuerzo de ingeniería en `Hipatia Rad` e `Hipatia Thermal`:

1. **Complejidad de estructuras irregulares y mutación *in-place*:**
   A diferencia de `Rad` y `Thermal` (que operan sobre matrices densas rectangulares `N × N` y `N × T` mapeables directamente a punteros contiguos `float*`/`double*`), `run_hipatia_view` muta *in-place* decenas de atributos internos, listas de adyacencia y diccionarios anidados sobre el objeto `district` a lo largo de 7 submódulos geométricos (`create_patches`, `prepare_cells`, `obstacles_precalculation`, `ray_tracing`, `weights`, `view_factors`). Portar esta estructura a C++ introduce un riesgo elevado de regresiones en `geometry.details` y `geometry.view_factors` (`atol = 1e-4`) con un coste de desarrollo muy superior al de los kernels matriciales.
2. **Impacto real por perfilado y Ley de Amdahl:**
   - En Python, el filtrado geométrico previo en `obstacles_precalculation.py` ya descarta más del **97 %** de los pares `(celda_origen, celda_obstáculo)` mediante operaciones vectorizadas en NumPy antes de ejecutar el trazado de rayos.
   - En tamaño `base` ($N=1.416$), `View` tarda únicamente `~1,70 s` y se solapa en paralelo con `Thermal` (`0,12 s`) mediante `ThreadPoolExecutor`, permitiendo que `2_OpenMP_Cpp` (8 hilos) supere ya en tiempo global a la referencia Python (`3,94 s` frente a `5,87 s`).
   - Al escalar a `medium` ($N=2.832$), `large` ($N=5.664$) y `xlarge` ($N=11.328$), el coste asintótico está dominado por la propagación radiativa $O(N^2 \cdot T)$ y la inversión $O(N^3)$ de `Rad` (`10,8 s – 23,1 s` en `medium`) y el balance térmico $O(N_{th}^2 \cdot T)$, reduciendo progresivamente el peso relativo de `View` en el tiempo total.
3. **Estrategia de optimización focalizada (Split quirúrgico):**
   Siguiendo el principio de atacar exclusivamente los cuellos de botella dominantes (como se hizo en `Rad` al portar únicamente `reflected_irradiance` y `diffuse_isotropic`), se priorizó maximizar la localidad de caché (SAXPY $\times 4$), el escalado intra-nodo OpenMP, la distribución híbrida MS-MPI (`3_MPI_Cpp`) y la aceleración en GPU (`4_GPU_Cpp`) sobre los núcleos de mayor carga aritmética.


   ---

## Revisión de la versión híbrida MPI + OpenMP (`3_MPI_Cpp`) — 30/11/2026

> Resumen de la auditoría de `rad_kernel.cpp` y `thermal_kernel.cpp`, los parches aplicados, la
> reescritura del `Makefile`, los errores que fueron apareciendo al compilar en Windows y lo que
> queda pendiente de comprobar.

### 1. Punto de partida

- Los kernels híbridos MPI + OpenMP los generó un compañero a partir de la versión OpenMP ya
  optimizada (`2_OpenMP_Cpp`). Solo se habían probado contra un `mpi.h` mínimo de prueba: **no se
  habían enlazado con MS-MPI real ni ejecutado con `mpiexec`**.
- Se pidió auditar ambos archivos buscando deadlocks, condiciones de carrera, errores de
  indexación con `N % world_size != 0`, regresiones de rendimiento e incumplimientos de contrato,
  revisando seis puntos concretos (barreras con `MPI_THREAD_FUNNELED`, `MPI_IN_PLACE` y
  traspuestas, ciclo de vida de MPI en una DLL, conservación de optimizaciones, determinismo y
  warnings con `-O2 -fopenmp -Wall -Wextra -std=c++17`).
- Arquitectura: cada rango calcula un bloque contiguo de filas/celdas (`make_partition`, el resto
  `N % ws` se reparte entre los primeros rangos), y los resultados se ensamblan con
  `MPI_Allgatherv` + `MPI_IN_PLACE`. Todos los rangos terminan con los resultados completos.

### 2. Cómo se verificó

No bastó con leer el código: se montó un entorno de prueba en el sandbox.

| Elemento | Detalle |
|---|---|
| MPI usado | **MPICH 4.2.0** (Ubuntu 24.04), no MS-MPI |
| Compilador | g++ 13.3 con `-O2 -fopenmp -Wall -Wextra -std=c++17` |
| Máquina | 1 solo núcleo (sirve para corrección, **no para medir rendimiento**) |
| Cabeceras | `rad_kernel.h` y `thermal_kernel.h` **inferidas** a partir de los campos usados en el código (no eran las reales) |
| Driver | Genera entradas sintéticas deterministas en todos los rangos y calcula un hash FNV de todas las salidas |

Resultados:

- **Warnings:** 0 con y sin `-fopenmp`. (Con `-Wconversion -Wsign-conversion` salen decenas de
  avisos: 46 en thermal y 28 en rad, pero esos flags no están en el proyecto.)
- **Determinismo:** con `N=37, T=60`, los hashes de `diffuse`, `unoccluded`, `reflected`, las 7
  salidas de `thermal`, `number_iterations` y `convergence_*` son **idénticos bit a bit** con
  1, 2, 3, 5 y 7 rangos, con `OMP_NUM_THREADS` 1 y 4, y con `HIPATIA_THERMAL_OMP_MIN_N` por defecto
  y a 0. Todos los rangos coinciden entre sí.
- **`world_size > N`:** `N=4` con 7 rangos y `N=1` con 3 y 7 rangos (varios rangos con
  `local_N == 0`) coinciden con el resultado de 1 rango.
- **Agotar iteraciones del punto fijo:** en una copia del código original con
  `MAX_FIXED_POINT_ITERS = 2`, los resultados y `conv=0/60` son idénticos con 1, 2, 3 y 5 rangos
  (ruta de `cf`/`gf` y `Allreduce` final de convergencia). Esta prueba se hizo sobre el código
  original, no sobre la versión parcheada.

**Limitaciones:** no es MS-MPI, no hay medición de rendimiento y el problema del *loader lock*
(punto 3 de abajo) solo existe en Windows con una DLL, así que ahí el análisis se basa en cómo
funciona Windows, no en haberlo reproducido.

### 3. Conclusiones de la auditoría

**Veredicto:** sin bugs bloqueantes en deadlocks, barreras ni indexación. Los dos archivos podían
enlazarse con MS-MPI. Había un riesgo alto de ciclo de vida y una regresión de rendimiento.

#### Puntos que estaban correctos

1. **Barreras con `omp master`.** Todas las llamadas MPI dentro de `omp master` tienen barrera
   antes y después:

   | Colectiva | Barrera antes | Barrera después |
   |---|---|---|
   | `Allgatherv` de `Ebs_o` | implícita del `omp for` anterior (sin `nowait`) | `omp barrier` |
   | `Allgatherv` de `J` | implícita del `omp for` de `J` | `omp barrier` |
   | `Allreduce` de convergencia | `omp barrier` tras el `atomic write` | `omp barrier` |

   Con `par == false` el equipo es de 1 hilo y las barreras son triviales. `par` puede diferir
   entre rangos sin riesgo porque el número de colectivas por iteración es el mismo. No hay early
   return dentro de la región paralela, y los `-1`, `-2`, `-3` son uniformes entre rangos. Los
   rangos con `local_N == 0` siguen llamando a todas las colectivas con contador 0.
2. **Indexación.** `counts[r] = cnt[r]*mult`, `displs[r] = start[r]*mult`, y `MPI_IN_PLACE`
   apunta a `buffer + displs[rank]`. La reordenación final de `thermal`
   `[T][local_N] → [local_N][T] → Allgatherv → [N][T] → [T][N]` es correcta, incluso con
   `local_N == 0`.
3. **Optimizaciones conservadas** (no se tenía el código base de `2_OpenMP_Cpp` para un diff
   automático; se comprobó que cada una sigue presente y correcta):
   - `rad`: Gauss-Jordan con `k = col`, compactación de horas diurnas (`r > 0.0`), SAXPY ×4,
     acumulador `std::vector<double> out_i(T_day, 0.0)` privado por hilo con un único cast a
     `float`.
   - `thermal`: Gauss-Jordan con `k = col`, `k` fuera y `j` dentro en la convolución CTF, bucles
     fusionados en el punto fijo, umbral `HIPATIA_THERMAL_OMP_MIN_N` (512) sobre `local_N`.
4. **Determinismo.** Cada fila de `J` y `FF_J` la calcula un único rango con el mismo orden de
   suma, así que el resultado no depende del número de rangos. El criterio de convergencia es un
   AND de ANDs, equivalente al AND global.
5. **Tamaños hardcodeados.** `1416`, `2282` y `61` no aparecen (solo en un comentario).

#### Hallazgos

| Gravedad | Dónde | Hallazgo |
|---|---|---|
| **CRÍTICO** | `ensure_mpi_initialized` en ambos kernels | `std::atexit(MPI_Finalize)` dentro de una DLL se ejecuta en `DLL_PROCESS_DETACH` con el loader lock tomado. `MPI_Finalize` es colectiva y necesita red; lo esperable es un cuelgue o fallo al salir. Sin ningún `MPI_Finalize`, mpiexec suele marcar el job como abortado. Solución: finalizar explícitamente desde Python. |
| MODERADO | `thermal`, bloque 1 | Se calculaban solo las filas locales de `F` y luego se ensamblaba con un `Allgatherv` de N² doubles (~74 MB con N=3050). Calcular `F` completa en cada rango es O(N²) y más barato. (Razonado por tamaños; no medido por tener 1 núcleo.) |
| MODERADO | rad y thermal | Sobresuscripción: cada rango lanza `OMP_NUM_THREADS` hilos e invierte la matriz completa (O(N³)) en solitario, así que el tiempo total tiende a no mejorar con `ws`. |
| MENOR | todos los `Allgatherv` | `MPI_IN_PLACE` con `0, MPI_DATATYPE_NULL`: válido por el estándar, no comprobado en MS-MPI. Se cambió por `counts[rank]` y el tipo real. |
| MENOR | 3 unidades de traducción | Código MPI duplicado (`ensure_mpi_initialized`, `Partition`, `make_gather_layout`). |
| MENOR | `rad` | `A` seguía viva durante todo el cálculo tras invertir; se libera. |
| MENOR | contrato | Todos los rangos deben llamar a los kernels con las mismas entradas y en el mismo orden, reservar los buffers de salida completos y llamar siempre desde el mismo hilo (requisito de `MPI_THREAD_FUNNELED`). |

### 4. Cambios aplicados

#### 4.1 `hipatia_mpi.h` (ciclo de vida de MPI compartido)

- `hipatia_mpi_ensure(rank, world_size)`: inicializa con `MPI_Init_thread(FUNNELED)` si hace
  falta. Devuelve `-4` si MPI ya se finalizó o el nivel de hilos proporcionado es inferior a
  `FUNNELED` (se comprueba con `MPI_Query_thread`, también cuando MPI ya venía inicializado).
- `HIPATIA_BUILD_DLL` definido (DLL cargada desde Python): **no se registra ningún `atexit`**.
- `HIPATIA_BUILD_DLL` sin definir (ejecutable normal): se registra `atexit`, que corre en el
  `exit()` del CRT, fuera del loader lock. Ese ejecutable debe enlazar `hipatia_mpi_finalize()`.
- `HIPATIA_EXPORT` protegido con `#ifndef`.
- Capa de compatibilidad (ver 5.2): namespace `hipatia_mpi` con `ensure_initialized`.

#### 4.2 `hipatia_lib.cpp`

`hipatia_mpi_finalize()` ahora es idempotente y devuelve `int`:

```cpp
HIPATIA_EXPORT int hipatia_mpi_finalize(void) {
    int i = 0, f = 0;
    MPI_Initialized(&i); MPI_Finalized(&f);
    if (i && !f) MPI_Finalize();
    return 0;
}
```

#### 4.3 `thermal_kernel.cpp` y `rad_kernel.cpp`

- Sustituyen `finalize_mpi_atexit` y `ensure_mpi_initialized` por
  `if (hipatia_mpi_ensure(rank, world_size) != 0) return -4;`.
- **`thermal`:** `F` se construye completa en cada rango (`omp parallel for if(N >= min_n)`), y
  `FF_row_sums` solo para las filas locales. Desaparecen el `Allgatherv` de `F`, `counts_mat` y
  `displs_mat`. El chequeo `-3` queda solo para `N*T > INT_MAX`.
- **`rad`:** `std::vector<double>().swap(A)` tras invertir.
- **Ambos:** los `MPI_IN_PLACE` pasan `counts[rank]` y el tipo real (`MPI_DOUBLE` / `MPI_FLOAT`).
- **Código de retorno nuevo: `-4`** (MPI finalizado o nivel de hilos insuficiente).

Los parches se verificaron con la misma batería: resultados bit a bit idénticos a los originales
con 1, 2, 3, 5 y 7 rangos, y con `N=4`/7 rangos y `N=1`/3 rangos. Además:

- Llamar a `hipatia_mpi_finalize()` dos veces no da error, y un kernel llamado después devuelve
  `-4`.
- En modo ejecutable (con `atexit`), `mpiexec` termina con código 0.

#### 4.4 `Makefile`

| Problema del original | Corrección |
|---|---|
| No definía `-DHIPATIA_BUILD_DLL`: la DLL habría registrado el `atexit` | Define en `CPPFLAGS`, separado de `CXXFLAGS`, para que sobrescribir los flags no lo elimine |
| `CXX ?= mpicxx` en Linux nunca se aplicaba (`make` ya trae `CXX=g++`); no encontraba `mpi.h` | Se comprueba `$(origin CXX)` |
| Sin dependencias de cabeceras | `-MMD -MP` y `-include $(DEPS)` (un cambio en `hipatia_mpi.h` recompila todo lo que lo incluye) |
| Cabeceras de MS-MPI con `-I` | `-isystem` (sin warnings de `mpi.h`, fuera de los `.d`) |
| `clean` usaba `del` sobre un directorio | `rmdir /S /Q` en Windows |
| `-fPIC` en Windows (solo da aviso) | `-fPIC` solo en Linux |
| Sin plan B de enlazado | `make mpilib`: genera `build/libmsmpi.a` con `gendef` + `dlltool` (no probado en Windows) |

`-O2` se mantiene como exige el profesor; no se añadió ningún otro flag de optimización.

### 5. Incidencias durante la compilación en Windows

#### 5.1 `g++: fatal error: no input files`

- **Causa:** el instalador de MS-MPI crea la variable de entorno `MSMPI_INC` con barras invertidas
  y barra final (`...\MPI\Include\`). Con `MSMPI_INC ?=` mandaba el entorno sobre el valor por
  defecto, y la `\"` final escapaba la comilla de cierre del `-isystem`, así que `g++` se tragaba
  el resto de la línea (incluido `-c src/hipatia_lib.cpp`) como parte de la ruta.
- **Error mío:** en la primera prueba no tenía esa variable definida, por eso no salió.
- **Solución:** las rutas se normalizan (`\` → `/`, sin `/` final). Prioridad: línea de comandos >
  entorno (`MSMPI_INC`, `MSMPI_LIB64`) > valor por defecto. Se comprobó simulando las variables del
  instalador con `make -n OS=Windows_NT`.

#### 5.2 `'hipatia_mpi' has not been declared`

- **Causa:** `hipatia_lib.cpp` llama a `hipatia_mpi::ensure_initialized(rank, world_size)` (y
  llamaba a `hipatia_mpi::finalize_at_exit()`, ya comentada). Ese namespace estaba en la versión
  anterior de `hipatia_mpi.h` (el archivo aparece como `M`, modificado, en git), y mi cabecera lo
  sustituyó sin incluirlo.
- **Error mío:** asumí que `hipatia_mpi.h` no existía y no había visto `hipatia_lib.cpp`.
- **Solución:** capa de compatibilidad al final de `hipatia_mpi.h`. `ensure_initialized` delega en
  `hipatia_mpi_ensure`; si MPI ya estaba finalizado deja `rank = 0` y `world_size = 1`, y el kernel
  siguiente devuelve `-4`. Se probó con una lib de prueba que llama igual que la real.
- **`finalize_at_exit()`** no se añadió a propósito: en modo DLL finalizaría de inmediato en vez
  de al salir.

#### 5.3 Rutas de include

`#include "../include/hipatia_mpi.h"` en `src/hipatia_lib.cpp` es válido (la ruta es relativa a
`src/` y no necesita `-Iinclude`). El `-Iinclude` del Makefile sirve para las demás cabeceras.

### 6. Estructura del proyecto observada

`3_MPI_Cpp/` contiene `build/` (con salida de CMake: `CMakeFiles/`, `CMakeCache.txt`,
`cmake_install.cmake`, más `.o` y `libhipatia_native.dll.a`), `include/` (`hipatia_mpi.h`,
`hipatia_types.h`, `rad_kernel.h`, `thermal_kernel.h`), `src/` (`hipatia_lib.cpp`,
`rad_kernel.cpp`, `thermal_kernel.cpp`), `CMakeLists.txt`, `Makefile` y `libhipatia_native.dll`.

- **Hay dos sistemas de compilación (Makefile y CMake) compartiendo `build/`.** El `clean` del
  Makefile borra `build/` entero, incluida la caché de CMake. Si se usan los dos, conviene
  `BUILDDIR = build_make` en el Makefile.
- **No se ha revisado `CMakeLists.txt`.** Si se compila con CMake, `-DHIPATIA_BUILD_DLL` no llega
  y habría que añadirlo, además del include y el enlazado de MS-MPI.
- `hipatia_types.h` no se ha visto; se asume que contiene `ThermalInputsPlanar` y
  `ThermalOutputsPlanar` con los campos usados por el código.

### 7. Pendiente / checklist

- [ ] Compilar y **enlazar de verdad con MS-MPI** (si falla `msmpi.lib` directo: `make mpilib` y
      `make MSMPI_LIB=build/libmsmpi.a`; requiere `gendef` y `dlltool` de MinGW-w64/MSYS2).
- [ ] Revisar **`hipatia_lib.cpp` completo**: otras llamadas al namespace `hipatia_mpi`, qué hace
      con `rank`/`world_size`, y que no defina su propio `HIPATIA_EXPORT` (daría warning de
      redefinición; usar el de `hipatia_mpi.h`).
- [ ] Python, en **todos los rangos**: `atexit.register(lib.hipatia_mpi_finalize)` (o
      `try/finally`), `restype = c_int` para `hipatia_mpi_finalize` (antes devolvía `void`), y
      mapear el código `-4` como `-1`, `-2` y `-3`.
- [ ] Probar `mpiexec -n 3` con un `N` no divisible, comparar el hash con el de 1 rango y
      comprobar que el proceso **sale sin colgarse**.
- [ ] `OMP_NUM_THREADS = nº_núcleos // ws` en `run_benchmarks.py` para la variante MPI + OpenMP.
      Si la inversión domina, la solución estructural sería una inversión distribuida por bloques
      de filas (cambio mayor, no hecho).
- [ ] Revisar `CMakeLists.txt` (`-DHIPATIA_BUILD_DLL`, include y enlazado de MS-MPI) y decidir
      qué sistema de compilación se mantiene.
- [ ] Cargar la DLL con `ctypes` en Python 3.8+: `libgomp-1.dll` y `libwinpthread-1.dll` siguen
      siendo dinámicas, puede hacer falta `os.add_dll_directory()` a la carpeta de MinGW.
- [ ] Revisar los errores rojos de VS Code en `hipatia_lib.cpp` y `thermal_kernel.cpp` (2 cada
      uno): pueden venir de la configuración de IntelliSense y no del compilador.
- [ ] Opcional: mover `Partition` y `make_gather_layout` a la cabecera común; `MPI_Type_vector` en
      lugar de las traspuestas finales de `thermal`; no comunicar las columnas nocturnas en `rad`.

### 8. Archivos entregados

`rad_kernel.cpp`, `thermal_kernel.cpp`, `hipatia_mpi.h` y `Makefile`.