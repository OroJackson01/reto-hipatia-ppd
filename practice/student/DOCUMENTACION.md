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
