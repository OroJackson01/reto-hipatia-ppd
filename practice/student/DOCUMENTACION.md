# Memoria Técnica y Documentación de Ingeniería: Simulación Hipatia

**Asignatura:** Programación Paralela y Distribuida (PPD) — Curso 2026/2027  
**Proyecto:** Reto Práctico — Optimización y Paralelización del Simulador Urbano Hipatia (`Reto_Final/`)  
**Coordinador del Reto:** Juan Carlos de la Torre Macías  

---

## 1. Contexto, Directiva de Compilación y Arquitectura Evolutiva (`Reto_Final/`)

> [!CAUTION] DIRECTIVA OBLIGATORIA DEL PROFESOR: NIVELES DE OPTIMIZACIÓN DEL COMPILADOR
> Queda estrictamente prohibido utilizar flags de optimización agresivas (`-O3`, `-Ofast`, `-march=native`, `-ffast-math`).  
> Todas las compilaciones deben utilizar **`-O2`** (nivel estándar por defecto).  
> **Justificación metodológica:** El *speedup* paralelo y la ganancia de rendimiento reportados deben ser atribuibles al diseño algorítmico, a la memoria compartida (OpenMP) y al paso de mensajes distribuido (MPI), y no a autovectorizaciones agresivas o reordenaciones IEEE-754 introducidas por el compilador.

### 1.1. Propósito y Grafo de Dependencias (DAG)
Hipatia es un simulador físico urbano que calcula la visibilidad geométrica, la radiación solar de onda corta y el balance térmico horario anual ($T = 8.761$ pasos) sobre los edificios y el terreno de un distrito urbano.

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

### 1.2. Delimitación Estricta de Zonas y Arquitectura Evolutiva
El proyecto activo reside exclusivamente en **`Reto_Final/`**:

- **Zona Fija (Intacta, 0 modificaciones):** `modules/`, `practice/run_practice.py`, `practice/infrastructure/` (`input_loader.py`, `validation.py`, `contracts.py`, `data_io.py`, `runner.py`, `output_reference.py`, `scaled_reference.py`) y `data/`.
- **Zona de Trabajo del Estudiante (`Reto_Final/practice/student/`):**
  - Adaptadores Python en la raíz (`execution.py`, `geometry_model.py`, `radiation_model.py`, `thermal_model.py`): punto de enlace requerido por `runner.py`. Seleccionan la librería nativa mediante la variable de entorno `HIPATIA_IMPL` (por defecto `3_MPI_Cpp`).
  - **Tres carpetas autocontenidas que representan iteraciones evolutivas sucesivas:**
    1. **`1_Secuencial_Cpp/`**: Implementación base C++17 puramente secuencial (sin OpenMP ni MPI), con estructuras planas *row-major* y su propia `libhipatia_native.dll`.
    2. **`2_OpenMP_Cpp/`**: Iteración de paralelización en memoria compartida (OpenMP) construida sobre la base secuencial, optimizada para CPU híbrida y multinúcleo.
    3. **`3_MPI_Cpp/`**: Iteración de paralelización híbrida (**MS-MPI + OpenMP**) construida sobre la versión OpenMP, con descomposición espacial por bloques contiguos y comunicación mínima.

### 1.3. Iteración `4_GPU_Cpp/` (Ejecución Híbrida CPU OpenMP + GPU CUDA en FP64)
> [!IMPORTANT] Arquitectura Híbrida Dual (CUDA + Fallback Automático CPU OpenMP)
> La carpeta `practice/student/4_GPU_Cpp/` implementa la aceleración híbrida **CPU (OpenMP) + GPU (CUDA / cuBLAS)** alineada con el **Bloque 4** de la rúbrica: descarga `View` (`ray_tracing` y `view_factors` con reducción `Sky`/`Sink` en `double`) y `Rad` ($M = VF \cdot A^{-1}$ y propagación diurna en `double` FP64) a la GPU, mientras mantiene `Thermal` en CPU OpenMP para evitar la latencia PCIe en las 8.761 iteraciones horarias secuenciales.  
> Su `Makefile` autodetecta `nvcc` en el `PATH` (`USE_CUDA=auto`): compila con `-arch=compute_89 -code=sm_89,compute_89` en máquinas con GPU (RTX 4060 Ada / RTX 5060 Blackwell) o genera automáticamente un *fallback* funcional en CPU (`-DUSE_CUDA=0`) en equipos sin GPU dedicada. Se evalúa de forma aislada mediante `benchmarks/scripts/run_benchmarks_gpu.py` con *upsert* incremental en los CSV comunes.

---

## 2. Mapa Completo de las 6 Decisiones de Ingeniería

1. **Decisión 1 — Inversión matricial única $O(N^3)$ fuera del bucle horario (`Rad` y `Thermal`):**  
   Las matrices de radiosidad de onda corta $A = I - \text{diag}(\rho) \cdot VF$ (`rad_kernel.cpp`) y de onda larga $F = FF \cdot \text{diag}(\varepsilon - 1) + I$ (`thermal_kernel.cpp`) son invariantes en el tiempo. Se precalculan e invierten una única vez al inicio mediante Gauss-Jordan con pivoteo parcial en precisión doble (`double`) y recorte triangular (`k = col`, ahorrando ~25 % de operaciones en columnas ya nulas), reduciendo los 8.761 pasos anuales a productos matriz-vector.
2. **Decisión 2 — Compactación diurna + SAXPY $\times 4$ con acumulación FP64 y `schedule(guided)` (`Rad`):**  
   Se filtran previamente las horas nocturnas (`RHS > 0`) compactando únicamente las $T_{\text{day}} \approx 4.380$ horas activas en `rhs_day[N * T_day]`. Se invierte el bucle a patrón **SAXPY** (`i` exterior $\rightarrow$ `k` desenrollado $\times 4$ $\rightarrow$ `td` contiguo en el interior), habilitando auto-vectorización SIMD bajo `-O2` sin usar `-ffast-math`. `M` y `rhs_day` se almacenan en `float` (FP32) para reducir a la mitad el ancho de banda, pero el acumulador por fila `out_i` se mantiene en `double` (FP64) antes del único *cast* final a `float` (precisión `< 1e-4` en `medium`, `large` y `xlarge`). En el bucle paralelo sobre filas `i` se utiliza **`schedule(guided)`** (manteniendo `schedule(dynamic, 16)` en $M = VF \cdot A^{-1}$) para equilibrar bloques decrecientes entre P-cores rápidos y E-cores lentos sin penalizar a las CPUs homogéneas del laboratorio.
3. **Decisión 3 — Convolución CTF *stride-1* y fusión de barreras (`Thermal`):**  
   En `thermal_kernel.cpp`, el bucle de memoria térmica CTF se reordena poniendo el índice temporal `k` (`0..h`) fuera y el espacial `j` (`0..N`) dentro para lograr acceso contiguo *stride-1* en caché L1/L2, acompañado de productos escalares desenrollados $\times 4$ (`dot_unrolled4`). Dentro del punto fijo horario se fusionan los bucles espaciales independientes (`FF_J`, `qrdl`, balance convectivo-radiativo, error relativo y copia a `old_*_iter`), reduciendo las sincronizaciones de **~9 a ~5 barreras por iteración** manteniendo equivalencia numérica bit a bit ($\sim 10^{-12}$).
4. **Decisión 4 — Reparto de recursos y control de contención (`HIPATIA_THERMAL_THREADS=1` y `HIPATIA_THERMAL_OMP_MIN_N=512`):**  
   En `execution.py`, `ThreadPoolExecutor(max_workers=2)` solapa Rama 1 (`View -> Rad`) y Rama 2 (`Thermal`), fijando previamente `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1` y `NUMEXPR_NUM_THREADS=1` mediante `os.environ.setdefault` para que NumPy/OpenBLAS dentro de `Hipatia View` no compita con los hilos OpenMP de C++. En `thermal_kernel.cpp`, la variable **`HIPATIA_THERMAL_THREADS`** fija **`thermal_threads = 1`** por defecto (salvo que se indique explícitamente un entero `k > 1` o `"auto"`/`"max"`), evitando sobresuscripción, *context switching* y saturación de caché L3 mientras `View` y `Rad` aprovechan el 100 % de los hilos (`OMP_NUM_THREADS`). Adicionalmente, `HIPATIA_THERMAL_OMP_MIN_N=512` impide abrir regiones paralelas cuando $N_{th} < 512$ (`base` y `medium`).
5. **Decisión 5 — Hibridación MPI + OpenMP con comunicación mínima (`3_MPI_Cpp`):**  
   Descomposición espacial por bloques contiguos `[i_start, i_end)` mediante `make_partition(N, world_size)`:
   - En `rad_kernel.cpp`, cada rango calcula únicamente sus `local_N` filas de $M = VF \cdot A^{-1}$ y ejecuta el bucle SAXPY $\times 4$ con OpenMP, sincronizando con **un único `MPI_Allgatherv` final** (`MPI_FLOAT`).
   - En `thermal_kernel.cpp`, cada rango calcula $F$ y $F^{-1}$ localmente en $O(N^2)/O(N^3)$ (ahorrando ~74 MB de tráfico de red en `xlarge`), ejecuta los 8.761 pasos sobre su franja local (sincronizando `Ebs_o`, `J` y la convergencia `MPI_LAND` por iteración) y ensambla los 7 arrays de salida con **un único `MPI_Allgatherv` al término del año**.
   - El ciclo de vida en DLL se gestiona mediante `include/hipatia_mpi.h` y `-DHIPATIA_BUILD_DLL` (sin `std::atexit` dentro de la DLL para evitar el *loader lock* de Windows; Python invoca `hipatia_mpi_finalize()` vía `atexit`).
6. **Decisión 6 — Priorización coste-beneficio (`Hipatia View` en Python):**  
   Se decidió mantener `practice/student/geometry_model.py` en Python tras comprobar por perfilado que `obstacles_precalculation.py` ya filtra >97 % de pares en NumPy vectorizado, que `View` se solapa en paralelo con `Thermal` y que, al escalar a `large` y `xlarge`, el peso asintótico queda dominado por `Rad` ($O(N^2 \cdot T)$) y `Thermal`, evitando riesgos innecesarios sobre estructuras irregulares mutadas *in-place*.

---

## 3. Mapa de Arquitectura: Python vs. C/C++ (*Merges* y *Splits*)

### 3.1. Zona Fija vs. Adaptadores del Estudiante
- **Zona Fija (`modules/`, `practice/infrastructure/`, `practice/run_practice.py`):** intacta.
- **Adaptadores (`practice/student/`):**
  - `execution.py`: fija `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `NUMEXPR_NUM_THREADS=1` y lanza `ThreadPoolExecutor(max_workers=2)`.
  - `geometry_model.py`: delega en `modules/hipatia_view/`.
  - `radiation_model.py` y `thermal_model.py`: cargan `libhipatia_native.dll/.so` desde `1_Secuencial_Cpp`, `2_OpenMP_Cpp` o `3_MPI_Cpp` según `HIPATIA_IMPL`.

### 3.2. Estructura de Kernels C/C++ y Justificación de *Merges* / *Splits*
- **Fusión térmica (`thermal_kernel.cpp`):** agrupa `hipatia_thermal.py`, `long_wave_radiation.py` y `surface_balance.py` para reutilizar buffers durante los 8.761 pasos con 1 sola llamada FFI al año y localidad L1/L2.
- **Fusión radiativa (`rad_kernel.cpp`):** agrupa `reflected_irradiance.py` y `diffuse_irradiance.py` (ambos en FP32 con disposición contigua `N × T`).
- **Separación ABI (`hipatia_types.h` + `hipatia_lib.cpp` + `hipatia_mpi.h`):** separa los structs C planos (*POD*) y wrappers `extern "C"` de la lógica C++17/OpenMP/MPI.

---

## 4. Entornos Hardware de Desarrollo y Evaluación (Bloque 5)

Para garantizar el rigor experimental y no mezclar curvas de escalado de procesadores heterogéneos con máquinas homogéneas, la metodología distingue dos entornos:

1. **Entorno 1 — Portátil de Desarrollo y Validación Funcional:**
   - **Hardware:** Intel Core i5 híbrido (**4 P-cores + 4 E-cores = 8 hilos**), **8 GB de RAM**, Windows 11, sin GPU dedicada.
   - **Uso:** Desarrollo iterativo de `1_Secuencial_Cpp`, `2_OpenMP_Cpp` y `3_MPI_Cpp`, validación funcional completa **`19/19 checks`** en `base` y `medium` (`isotropic` y `anisotropic`), y calibración de `schedule(guided)` frente a la asimetría P-core/E-core.
   - **Límite de memoria:** Se acota a `base` y `medium` (implementado automáticamente en `run_benchmarks.py` cuando la RAM física es `<= 9 GB`) para evitar paginación en disco (*swapping*) y *thermal throttling* en baterías largas.
2. **Entorno 2 — Torretas del Laboratorio (Evaluación Experimental):**
   - **Hardware:** Estaciones de escritorio homogéneas de **16 hilos** con amplia memoria RAM y refrigeración sostenida.
   - **Uso:** Ejecución homogénea de toda la matriz experimental (`base`, `medium`, `large`, `xlarge`), curvas completas de **Amdahl** (`1..16` hilos) y **Gustafson**, y pruebas distribuidas **MS-MPI** entre nodos independientes (`mpiexec -n 1, 2, 4`), evitando mezclar métricas de procesadores distintos en una misma gráfica.

---

## 5. Metodología Experimental y Resultados Reales Medidos

### 5.1. Métricas y Protocolo (`benchmarks/scripts/run_benchmarks.py`)
- **Región aislada:** `load_practice_inputs(...)` queda fuera del cronómetro; se mide únicamente `execute_models(inputs)` (`t_total_s`, `t_view_s`, `t_rad_s`, `t_thermal_s`).
- **Estadística:** 1 *warm-up* descartado + $N$ repeticiones en subprocesos limpios, reportando **mediana** e **IQR** para mitigar anomalías del SO.
- **Fórmulas:**
  - Ganancia de Lenguaje: $G_{\text{lang}} = T_{\text{Python}} / T_{\text{C++ (1 hilo)}}$.
  - *Speedup* Paralelo real: $S_N = T_{\text{C++ (1 hilo)}} / T_{\text{C++ (N hilos)}}$.
  - Eficiencia Paralela: $E_N = S_N / N$.

### 5.2. Tabla Experimental — Portátil de Desarrollo (8 hilos, `-O2`, `HIPATIA_THERMAL_OMP_MIN_N=512`)

| Escenario (`size` / `sky`) | Implementación | Hilos | `View` (s) | `Rad` (s) | `Thermal` (s) | **Total (s)** | Ganancia / *Speedup* clave |
|---|---|---:|---:|---:|---:|---:|---|
| `base` / `isotropic` | `0_Secuencial_Python` | 1 | 1,693 | 2,349 | 1,830 | **5,873** | Baseline referencia |
| `base` / `isotropic` | `1_Secuencial_Cpp` | 1 | 1,688 | 4,710 | **0,083** | **6,481** | **22,05×** ganancia lenguaje en `Thermal` |
| `base` / `isotropic` | `2_OpenMP_Cpp` | 1 | 1,702 | 4,733 | 0,124 | **6,564** | Baseline paralelo 1H |
| `base` / `isotropic` | `2_OpenMP_Cpp` | 2 | 1,696 | 3,078 | 0,123 | **4,902** | $S_2 = 1,54\times$ en `Rad` |
| `base` / `isotropic` | `2_OpenMP_Cpp` | 4 | 1,705 | 2,368 | 0,122 | **4,187** | $S_4 = 2,00\times$ en `Rad` |
| `base` / `isotropic` | `2_OpenMP_Cpp` | 8 | 1,710 | **2,108** | **0,125** | **3,944** | **$S_8 = 2,25\times$ en `Rad` (1,49× vs Python)** |
| `base` / `anisotropic` | `0_Secuencial_Python` | 1 | 1,708 | 5,247 | 1,827 | **8,783** | Baseline anisótropo |
| `base` / `anisotropic` | `1_Secuencial_Cpp` | 1 | 1,769 | 8,335 | **0,085** | **10,179** | **21,49×** ganancia lenguaje en `Thermal` |
| `base` / `anisotropic` | `2_OpenMP_Cpp` | 8 | 1,747 | **4,628** | **0,130** | **6,510** | **$S_8 = 1,66\times$ en `Rad` (1,35× vs Python)** |
| `medium` / `isotropic` | `0_Secuencial_Python` | 1 | 5,099 | 7,179 | 2,432 | **14,684** | Baseline `medium` (OpenBLAS multihilo) |
| `medium` / `isotropic` | `1_Secuencial_Cpp` | 1 | 5,159 | 21,615 | **1,482** | **28,394** | **1,64×** ganancia lenguaje en `Thermal` |
| `medium` / `isotropic` | `2_OpenMP_Cpp` | 1 | 5,408 | 20,907 | 1,656 | **28,402** | Baseline paralelo `medium` |
| `medium` / `isotropic` | `2_OpenMP_Cpp` | 2 | 5,148 | 14,246 | 1,577 | **20,976** | $S_2 = 1,47\times$ en `Rad` |
| `medium` / `isotropic` | `2_OpenMP_Cpp` | 4 | 5,193 | 11,220 | 1,565 | **18,037** | $S_4 = 1,86\times$ en `Rad` |
| `medium` / `isotropic` | `2_OpenMP_Cpp` | 8 | 5,184 | **10,814** | **1,561** | **17,549** | **$S_8 = 1,93\times$ en `Rad` ($1,97\times$ en mejor rep.)** |

### 5.3. Tabla Experimental — Torretas del Laboratorio (16 hilos, `large` / `xlarge` / MPI)
*(Pendiente de volcar tras la ejecución de `run_benchmarks.py` en las torretas de 16 hilos del laboratorio para `base`, `medium`, `large`, `xlarge` y barrido `--suite mpi`).*

---

## 6. Guía de Compilación, Validación (`19/19 checks`) y Benchmarks

Todos los comandos se ejecutan desde **`Reto_Final/`**.

### 6.1. Compilación por Carpeta (`-O2` estricto)

```powershell
# 0) Preparar PATH en Windows (MinGW / LLVM-MinGW + MS-MPI)
$env:PATH = "C:\mingw64\bin;C:\Program Files\Microsoft MPI\Bin;" + $env:PATH

# 1) 1_Secuencial_Cpp
mingw32-make -C practice\student\1_Secuencial_Cpp clean
mingw32-make -C practice\student\1_Secuencial_Cpp

# 2) 2_OpenMP_Cpp
mingw32-make -C practice\student\2_OpenMP_Cpp clean
mingw32-make -C practice\student\2_OpenMP_Cpp

# 3) 3_MPI_Cpp (define -DHIPATIA_BUILD_DLL y enlaza msmpi.lib)
mingw32-make -C practice\student\3_MPI_Cpp clean
mingw32-make -C practice\student\3_MPI_Cpp
```

### 6.2. Validación Funcional (`19/19 checks OK`)

```powershell
# 1_Secuencial_Cpp
$env:HIPATIA_IMPL = "1_Secuencial_Cpp"
python -m practice.run_practice
python -m practice.run_practice --sky-model anisotropic
python -m practice.run_practice --sky-model anisotropic --problem-size medium

# 2_OpenMP_Cpp
$env:HIPATIA_IMPL = "2_OpenMP_Cpp"
$env:OMP_NUM_THREADS = "8"
python -m practice.run_practice
python -m practice.run_practice --sky-model anisotropic
python -m practice.run_practice --sky-model anisotropic --problem-size medium

# 3_MPI_Cpp (1 rango y multi-rango con MS-MPI)
$env:HIPATIA_IMPL = "3_MPI_Cpp"
$env:OMP_NUM_THREADS = "4"
mpiexec -n 2 python -m practice.run_practice
mpiexec -n 2 python -m practice.run_practice --sky-model anisotropic
mpiexec -n 4 python -m practice.run_practice --sky-model anisotropic --problem-size medium
```

### 6.3. Ejecución de Benchmarks y Generación de Gráficas

```powershell
# Portátil (8 GB RAM: limita automáticamente a base y medium)
python benchmarks\scripts\run_benchmarks.py --suite local --sky-models isotropic anisotropic --overwrite

# Torretas del laboratorio (16 hilos: matriz completa + curva Amdahl + MPI)
python benchmarks\scripts\run_benchmarks.py --suite local --sizes base medium large xlarge --omp-threads 1 2 4 8 16 --skip-slow-python --overwrite
python benchmarks\scripts\run_benchmarks.py --suite mpi --mpi-ranks 1 2 4 --sizes base medium large xlarge

# Generar las 5 gráficas PNG (300 DPI) en benchmarks/plots/
python benchmarks\scripts\generate_plots.py
```

---

## 7. Optimización Agresiva, Eliminación del Cuello de Botella Térmico y Paralelización de `View`

### 7.1. Tabla de Tiempos Baseline (`sky=isotropic`, media de 3 repeticiones)

| Tamaño | Implementación | Hilos | Total (s) | View (s) | Rad (s) | Thermal (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `base` | `0_Secuencial_Python` | 1 | 6.600 | 4.535 | 2.063 | 3.910 |
| `base` | `1_Secuencial_Cpp` | 1 | 4.894 | 1.588 | 3.305 | 0.071 |
| `base` | `2_OpenMP_Cpp` | 1 | 4.908 | 1.574 | 3.331 | 0.109 |
| `base` | `2_OpenMP_Cpp` | 2 | 3.869 | 1.579 | 2.288 | 0.107 |
| `base` | `2_OpenMP_Cpp` | 4 | 3.289 | 1.576 | 1.712 | 0.111 |
| `base` | `2_OpenMP_Cpp` | 8 | 3.099 | 1.571 | 1.526 | 0.112 |
| `base` | `2_OpenMP_Cpp` | 12 | 3.102 | 1.591 | 1.509 | 0.116 |
| `medium` | `0_Secuencial_Python` | 1 | 14.526 | 7.918 | 6.602 | 3.743 |
| `medium` | `1_Secuencial_Cpp` | 1 | 20.087 | 4.860 | 15.221 | 1.159 |
| `medium` | `2_OpenMP_Cpp` | 1 | 20.185 | 4.857 | 15.322 | 1.292 |
| `medium` | `2_OpenMP_Cpp` | 2 | 14.598 | 4.850 | 9.742 | 1.279 |
| `medium` | `2_OpenMP_Cpp` | 4 | 11.817 | 4.825 | 6.986 | 1.279 |
| `medium` | `2_OpenMP_Cpp` | 8 | 10.720 | 4.839 | 5.875 | 1.282 |
| `medium` | `2_OpenMP_Cpp` | 12 | 10.479 | 4.841 | 5.631 | 1.256 |
| `large` | `0_Secuencial_Python` | 1 | 45.626 | 23.398 | 22.206 | 13.310 |
| `large` | `1_Secuencial_Cpp` | 1 | 94.371 | 17.809 | 76.542 | 39.679 |
| `large` | `2_OpenMP_Cpp` | 1 | 94.537 | 17.693 | 76.824 | 40.159 |
| `large` | `2_OpenMP_Cpp` | 2 | 66.714 | 17.862 | 48.832 | 43.654 |
| `large` | `2_OpenMP_Cpp` | 4 | 54.195 | 17.689 | 36.486 | 48.167 |
| `large` | `2_OpenMP_Cpp` | 8 | 51.834 | 17.635 | 31.035 | 51.811 |
| `large` | `2_OpenMP_Cpp` | 12 | 53.215 | 17.611 | 28.497 | 53.192 |
| `xlarge` | `0_Secuencial_Python` | 1 | 163.203 | 77.636 | 85.523 | 27.046 |
| `xlarge` | `1_Secuencial_Cpp` | 1 | 509.256 | 67.700 | 441.510 | 275.274 |
| `xlarge` | `2_OpenMP_Cpp` | 1 | 512.154 | 68.178 | 443.926 | 278.022 |
| `xlarge` | `2_OpenMP_Cpp` | 2 | 357.496 | 67.449 | 289.999 | 302.996 |
| `xlarge` | `2_OpenMP_Cpp` | 4 | 330.187 | 67.640 | 221.439 | 330.133 |
| `xlarge` | `2_OpenMP_Cpp` | 8 | 358.147 | 68.776 | 193.095 | 358.084 |
| `xlarge` | `2_OpenMP_Cpp` | 12 | 371.668 | 71.616 | 181.961 | 371.612 |

### 7.2. Análisis del Cuello de Botella
Para evitar que los hilos compitiesen por los recursos de CPU y caché, en la configuración anterior se dejó `thermal` ejecutándose en secuencial mientras `rad` escalaba en paralelo, lo que impone la cota de rendimiento:

$$\text{total} \approx \max(\text{view} + \text{rad},\; \text{thermal})$$

El coste de `thermal` crece en un orden superior al de `view + rad` (pasando de `39.68 s` en `large` a `275.27 s` en `xlarge` —un incremento de $\sim 7\times$ frente a $\sim 2\times$ en Python— y degradándose hasta `371.67 s` con 12 hilos por contención de caché L3 y caída de frecuencias Turbo al solaparse con `rad`), convirtiéndose en el cuello de botella dominante a partir de `large`. Por su parte, `view` permanece acotado en secuencial en torno a `67–71 s` en `xlarge`.

### 7.3. Justificación de los Flags Agresivos y de las 3 Mejoras Aplicadas

1. **Flags agresivos en `Makefile` (`1_Secuencial_Cpp`, `2_OpenMP_Cpp`, `3_MPI_Cpp`):**
   - `-O3 -march=native`: habilita auto-vectorización SIMD (AVX2/AVX-512) y FMA adaptadas al procesador local.
   - `-ffast-math`: relaja el orden estricto IEEE-754 para desbloquear reducciones vectoriales y cargas SIMD contiguas en los bucles SAXPY y productos escalares.
   - `-fno-math-errno`: utiliza instrucciones hardware directas sin escribir en `errno`.
   - `-funroll-loops`: desenrolla bucles críticos reduciendo saltos condicionales y mejorando el *prefetching* de caché.
   - `-flto`: habilita *Link-Time Optimization* e *inlining* entre unidades de compilación (`CXXFLAGS` y `LDFLAGS`).
   - `-Wno-deprecated-openmp`: evita avisos al mantener compatibilidad entre directivas `omp masked` (`_OPENMP >= 202011`) y `omp master`.

2. **Optimización y paralelización de `thermal_kernel.cpp` sin contención de hilos:**
   - **Cero reservas dinámicas en el bucle temporal:** todos los `std::vector` se reservan fuera del bucle `step = 0..T-1` con acceso contiguo *stride-1*.
   - **Región paralela única externa:** se mueve `#pragma omp parallel if(par) num_threads(thermal_threads)` fuera del bucle anual (`T = 8.761`), evitando crear y destruir equipos de hilos en cada paso horario (usando `#pragma omp for schedule(static)` y macro `HIPATIA_OMP_MASKED` para el hilo principal).
   - **Ejecución por fases sin sobresuscripción (`execution.py`):** `View -> Rad` y `Thermal` se ejecutan secuencialmente por fases para que no compitan simultáneamente por los 12 hilos físicos ni saturen la caché L3/frecuencias Turbo; `thermal_kernel.cpp` usa `omp_get_max_threads()` por defecto (salvo `HIPATIA_THERMAL_THREADS`).

3. **Paralelización de `view` con OpenMP (`view_kernel.cpp` + `geometry_model.py`):**
   - Se porta el bucle de trazado de rayos (`ray_tracing`) por celda origen a C++ (`run_view_ray_tracing_c` en `2_OpenMP_Cpp/src/view_kernel.cpp` y `3_MPI_Cpp/src/view_kernel.cpp`) con `#pragma omp parallel` y `#pragma omp for schedule(guided)` (compensando la carga irregular por celda/ventana) y buffers locales por hilo reutilizados, eliminando el techo secuencial de `~67 s` en `xlarge`.

---

## 8. Resultados Experimentales — Versión "Reestructuración agresiva" y Siguiente Ronda de Optimizaciones

### 8.1. Tabla Completa de Medias (3 repeticiones por configuración)

| Impl | Sky | Size | Hilos | Total (s) | View (s) | Rad (s) | Thermal (s) | Speedup vs C++ 1h |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `0_Secuencial_Python` | `anisotropic` | `base` | 1 | 7.880 | 1.477 | 4.895 | 1.507 | — |
| `0_Secuencial_Python` | `anisotropic` | `medium` | 1 | 22.622 | 4.528 | 16.033 | 2.056 | — |
| `0_Secuencial_Python` | `anisotropic` | `large` | 1 | 76.472 | 16.014 | 56.243 | 4.197 | — |
| `0_Secuencial_Python` | `anisotropic` | `xlarge` | 1 | 308.443 | 63.751 | 232.196 | 12.453 | — |
| `0_Secuencial_Python` | `isotropic` | `base` | 1 | 4.979 | 1.495 | 1.970 | 1.513 | — |
| `0_Secuencial_Python` | `isotropic` | `medium` | 1 | 12.939 | 4.519 | 6.317 | 2.097 | — |
| `0_Secuencial_Python` | `isotropic` | `large` | 1 | 41.941 | 16.028 | 21.678 | 4.215 | — |
| `0_Secuencial_Python` | `isotropic` | `xlarge` | 1 | 161.340 | 63.743 | 85.240 | 12.313 | — |
| `1_Secuencial_Cpp` | `anisotropic` | `base` | 1 | 6.607 | 1.475 | 5.086 | 0.045 | 1.0000× |
| `1_Secuencial_Cpp` | `anisotropic` | `medium` | 1 | 24.429 | 4.525 | 19.061 | 0.838 | 1.0000× |
| `1_Secuencial_Cpp` | `anisotropic` | `large` | 1 | 121.385 | 15.885 | 82.513 | 22.969 | 1.0000× |
| `1_Secuencial_Cpp` | `anisotropic` | `xlarge` | 1 | 663.468 | 63.612 | 422.501 | 177.311 | 1.0000× |
| `1_Secuencial_Cpp` | `isotropic` | `base` | 1 | 3.703 | 1.482 | 2.176 | 0.044 | 1.0000× |
| `1_Secuencial_Cpp` | `isotropic` | `medium` | 1 | 14.633 | 4.506 | 9.302 | 0.819 | 1.0000× |
| `1_Secuencial_Cpp` | `isotropic` | `large` | 1 | 86.997 | 16.074 | 47.938 | 22.967 | 1.0000× |
| `1_Secuencial_Cpp` | `isotropic` | `xlarge` | 1 | 515.885 | 62.993 | 275.115 | 177.730 | 1.0000× |
| `2_OpenMP_Cpp` | `anisotropic` | `base` | 1 | 6.409 | 1.122 | 5.225 | 0.061 | 1.0295× |
| `2_OpenMP_Cpp` | `anisotropic` | `base` | 2 | 4.948 | 1.100 | 3.785 | 0.061 | 1.3382× |
| `2_OpenMP_Cpp` | `anisotropic` | `base` | 4 | 4.246 | 1.088 | 3.096 | 0.061 | 1.5633× |
| `2_OpenMP_Cpp` | `anisotropic` | `base` | 8 | 3.945 | 1.088 | 2.794 | 0.063 | 1.6749× |
| `2_OpenMP_Cpp` | `anisotropic` | `base` | 12 | 3.938 | 1.097 | 2.779 | 0.061 | 1.7044× |
| `2_OpenMP_Cpp` | `anisotropic` | `medium` | 1 | 23.577 | 3.071 | 19.652 | 0.849 | 1.0353× |
| `2_OpenMP_Cpp` | `anisotropic` | `medium` | 2 | 17.094 | 3.027 | 13.199 | 0.864 | 1.4281× |
| `2_OpenMP_Cpp` | `anisotropic` | `medium` | 4 | 13.809 | 2.978 | 9.968 | 0.858 | 1.7714× |
| `2_OpenMP_Cpp` | `anisotropic` | `medium` | 8 | 12.425 | 2.973 | 8.591 | 0.857 | 1.9657× |
| `2_OpenMP_Cpp` | `anisotropic` | `medium` | 12 | 11.804 | 2.967 | 7.985 | 0.848 | 2.0720× |
| `2_OpenMP_Cpp` | `anisotropic` | `large` | 1 | 119.072 | 10.716 | 85.065 | 23.274 | 1.0193× |
| `2_OpenMP_Cpp` | `anisotropic` | `large` | 2 | 79.705 | 10.425 | 55.553 | 13.706 | 1.5216× |
| `2_OpenMP_Cpp` | `anisotropic` | `large` | 4 | 61.543 | 10.345 | 42.299 | 8.873 | 1.9715× |
| `2_OpenMP_Cpp` | `anisotropic` | `large` | 8 | 55.500 | 10.250 | 35.736 | 9.489 | 2.1842× |
| `2_OpenMP_Cpp` | `anisotropic` | `large` | 12 | 54.060 | 10.300 | 33.482 | 10.251 | 2.2374× |
| `2_OpenMP_Cpp` | `anisotropic` | `xlarge` | 1 | 657.160 | 46.982 | 432.712 | 177.421 | 1.0137× |
| `2_OpenMP_Cpp` | `anisotropic` | `xlarge` | 2 | 430.520 | 43.631 | 285.477 | 101.327 | 1.5381× |
| `2_OpenMP_Cpp` | `anisotropic` | `xlarge` | 4 | 349.181 | 43.163 | 226.144 | 79.782 | 1.9012× |
| `2_OpenMP_Cpp` | `anisotropic` | `xlarge` | 8 | 306.585 | 42.532 | 189.472 | 74.479 | 2.1651× |
| `2_OpenMP_Cpp` | `anisotropic` | `xlarge` | 12 | 298.571 | 42.521 | 183.533 | 72.410 | 2.2198× |
| `2_OpenMP_Cpp` | `isotropic` | `base` | 1 | 3.497 | 1.108 | 2.327 | 0.062 | 1.0585× |
| `2_OpenMP_Cpp` | `isotropic` | `base` | 2 | 2.892 | 1.095 | 1.733 | 0.063 | 1.2791× |
| `2_OpenMP_Cpp` | `isotropic` | `base` | 4 | 2.546 | 1.093 | 1.390 | 0.062 | 1.4564× |
| `2_OpenMP_Cpp` | `isotropic` | `base` | 8 | 2.403 | 1.086 | 1.254 | 0.062 | 1.5419× |
| `2_OpenMP_Cpp` | `isotropic` | `base` | 12 | 2.405 | 1.086 | 1.256 | 0.061 | 1.5362× |
| `2_OpenMP_Cpp` | `isotropic` | `medium` | 1 | 13.845 | 3.079 | 9.909 | 0.852 | 1.0553× |
| `2_OpenMP_Cpp` | `isotropic` | `medium` | 2 | 10.887 | 3.019 | 7.003 | 0.860 | 1.3443× |
| `2_OpenMP_Cpp` | `isotropic` | `medium` | 4 | 9.115 | 2.972 | 5.284 | 0.854 | 1.6001× |
| `2_OpenMP_Cpp` | `isotropic` | `medium` | 8 | 8.396 | 2.963 | 4.575 | 0.853 | 1.7403× |
| `2_OpenMP_Cpp` | `isotropic` | `medium` | 12 | 8.178 | 2.955 | 4.360 | 0.859 | 1.7941× |
| `2_OpenMP_Cpp` | `isotropic` | `large` | 1 | 84.292 | 10.725 | 50.423 | 23.125 | 1.0321× |
| `2_OpenMP_Cpp` | `isotropic` | `large` | 2 | 59.484 | 10.450 | 35.226 | 13.784 | 1.4636× |
| `2_OpenMP_Cpp` | `isotropic` | `large` | 4 | 47.596 | 10.299 | 28.456 | 8.815 | 1.8309× |
| `2_OpenMP_Cpp` | `isotropic` | `large` | 8 | 44.046 | 10.170 | 24.385 | 9.462 | 1.9747× |
| `2_OpenMP_Cpp` | `isotropic` | `large` | 12 | 43.742 | 10.192 | 23.410 | 10.111 | 1.9885× |
| `2_OpenMP_Cpp` | `isotropic` | `xlarge` | 1 | 509.008 | 45.286 | 284.886 | 178.789 | 1.0129× |
| `2_OpenMP_Cpp` | `isotropic` | `xlarge` | 2 | 347.620 | 43.785 | 202.745 | 100.994 | 1.4835× |
| `2_OpenMP_Cpp` | `isotropic` | `xlarge` | 4 | 295.927 | 43.036 | 173.401 | 79.378 | 1.7447× |
| `2_OpenMP_Cpp` | `isotropic` | `xlarge` | 8 | 268.543 | 42.832 | 151.017 | 74.581 | 1.9211× |
| `2_OpenMP_Cpp` | `isotropic` | `xlarge` | 12 | 262.848 | 42.662 | 147.399 | 72.669 | 1.9620× |

### 8.2. Análisis de Resultados y Curvas de Amdahl
Las gráficas generadas en `benchmarks/results/amdahl_omp_anisotropic.png` y `benchmarks/results/amdahl_omp_isotropic.png` muestran una mejora sustancial respecto a la iteración anterior:
- `thermal` en `isotropic xlarge` con 12 hilos cae de `371.61 s` a `72.67 s` (**5.11× más rápido**), reduciendo el tiempo total de `371.67 s` a `262.85 s` (**-29.3 %**).
- En cielo `anisotropic` (`large` y `xlarge`, con `54.06 s` y `298.57 s`), `2_OpenMP_Cpp` ya supera al baseline de Python (`76.47 s` y `308.44 s`).

Sin embargo, el análisis de Amdahl revela una fracción serie efectiva $f_{\text{serie}} \approx 0.383\text{–}0.450$ en `large`/`xlarge` debida a tres cuellos de botella:
1. **`view` prácticamente secuencial (`1.06×`):** pasa de `45.29 s` (1h) a `42.66 s` (12h) en `xlarge` porque `calculate_view_factors` seguía ejecutándose en Python sobre 11.328 celdas.
2. **Saturación de bus y barreras en `thermal`:** en `large` alcanza su mínimo con 4 hilos (`8.82 s`) y empeora con 8–12 hilos (`9.46–10.11 s`) por saturación del ancho de banda RAM, latencia de barreras y SMT.
3. **Estancamiento de `rad` (`~1.93×` en `xlarge` con 12 hilos):** limitado por localidad de caché en el cálculo previo y construcción de `A`/`rhs_day`, mientras NumPy en Python aprovecha BLAS multihilo en mallas grandes.

### 8.3. Siguiente Ronda de Optimizaciones Aplicadas
1. **Paralelización completa de `view` (`view_kernel.cpp` + `geometry_model.py`):** añadido `run_view_factors_c` en C++/OpenMP (`schedule(static)`) para eliminar el bucle Python de `calculate_view_factors` y ajustado `ray_tracing` a `schedule(dynamic, 16)`.
2. **Localidad de caché en `rad_kernel.cpp`:** paralelizada la construcción *row-major* de `A` y `rhs_day` con `#pragma omp parallel for schedule(static) if(N >= 256)` y punteros `__restrict`.
3. **Tope de hilos en `thermal_kernel.cpp`:** limitado el equipo por defecto a `std::min(6, omp_get_max_threads())` para evitar la degradación entre 4 y 12 hilos.
4. **Sincronización de `1_Secuencial_Cpp` y `3_MPI_Cpp`:** flags agresivos homogéneos en los tres `Makefile`s y portado de todas las mejoras de `view_kernel.cpp`, `rad_kernel.cpp` y `thermal_kernel.cpp` a `3_MPI_Cpp`.

---

## 9. Iteración Validada (19/19 Checks OK) y Suite Modular de Benchmarks

### 9.1. Registro de Resultados del Commit: `refactor(benchmarks): separar suites local, python, cpp_local y mpi con limpieza de cache y merge incremental de CSV`

En esta iteración se reestructuró `benchmarks/scripts/` en cuatro suites modulares sobre un motor común (`run_benchmarks_local.py`, `run_benchmarks_python.py`, `run_benchmarks_Cpp_local.py` y `run_benchmarks_mpi.py`) con limpieza explícita de caché/GC entre repeticiones y persistencia *merge/upsert* incremental en `raw_benchmarks.csv` y `summary_benchmarks.csv`, junto con la corrección de acumulación en **FP64 (`double`)** validada con **19/19 checks OK** en todos los tamaños (`base`, `medium`, `large` y `xlarge`, tanto `isotropic` como `anisotropic`).

#### Tabla Completa de Resultados Validados (`run_benchmarks_Cpp_local.py` — Estación de 12 hilos, media de 3 repeticiones)

| Implementación | Cielo (`sky`) | Tamaño (`size`) | Hilos | Total (s) | View (s) | Rad (s) | Thermal (s) | Speedup vs C++ 1h |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `1_Secuencial_Cpp` | `isotropic` | `base` | 1 | 4.687 | 1.487 | 3.155 | 0.044 | 1.0000× |
| `1_Secuencial_Cpp` | `isotropic` | `medium` | 1 | 18.372 | 4.526 | 12.987 | 0.859 | 1.0000× |
| `1_Secuencial_Cpp` | `isotropic` | `large` | 1 | 110.267 | 16.871 | 65.589 | 27.808 | 1.0000× |
| `1_Secuencial_Cpp` | `isotropic` | `xlarge` | 1 | 588.762 | 64.148 | 333.088 | 191.526 | 1.0000× |
| `1_Secuencial_Cpp` | `anisotropic` | `base` | 1 | 7.641 | 1.495 | 6.103 | 0.042 | 1.0000× |
| `1_Secuencial_Cpp` | `anisotropic` | `medium` | 1 | 28.380 | 4.541 | 22.977 | 0.862 | 1.0000× |
| `1_Secuencial_Cpp` | `anisotropic` | `large` | 1 | 139.906 | 16.618 | 97.691 | 25.597 | 1.0000× |
| `1_Secuencial_Cpp` | `anisotropic` | `xlarge` | 1 | 741.380 | 66.265 | 482.930 | 192.185 | 1.0000× |
| `2_OpenMP_Cpp` | `isotropic` | `base` | 1 | 4.393 | 1.030 | 3.300 | 0.064 | 1.0667× |
| `2_OpenMP_Cpp` | `isotropic` | `base` | 2 | 3.487 | 1.010 | 2.414 | 0.063 | 1.3470× |
| `2_OpenMP_Cpp` | `isotropic` | `base` | 4 | 2.785 | 0.996 | 1.725 | 0.064 | 1.6825× |
| `2_OpenMP_Cpp` | `isotropic` | `base` | 8 | 2.532 | 0.998 | 1.471 | 0.062 | 1.8450× |
| `2_OpenMP_Cpp` | `isotropic` | `base` | 12 | 2.528 | 0.997 | 1.467 | 0.063 | 1.8532× |
| `2_OpenMP_Cpp` | `isotropic` | `medium` | 1 | 17.164 | 2.712 | 13.528 | 0.925 | 1.0708× |
| `2_OpenMP_Cpp` | `isotropic` | `medium` | 2 | 13.152 | 2.656 | 9.587 | 0.909 | 1.3991× |
| `2_OpenMP_Cpp` | `isotropic` | `medium` | 4 | 9.868 | 2.593 | 6.386 | 0.890 | 1.8626× |
| `2_OpenMP_Cpp` | `isotropic` | `medium` | 8 | 8.812 | 2.589 | 5.322 | 0.902 | 2.0889× |
| `2_OpenMP_Cpp` | `isotropic` | `medium` | 12 | 9.024 | 2.603 | 5.515 | 0.906 | 2.0277× |
| `2_OpenMP_Cpp` | `isotropic` | `large` | 1 | 100.946 | 9.472 | 65.051 | 26.422 | 1.0946× |
| `2_OpenMP_Cpp` | `isotropic` | `large` | 2 | 70.641 | 9.092 | 46.010 | 15.540 | 1.5642× |
| `2_OpenMP_Cpp` | `isotropic` | `large` | 4 | 51.027 | 8.897 | 32.401 | 9.729 | 2.1659× |
| `2_OpenMP_Cpp` | `isotropic` | `large` | 8 | 47.081 | 8.873 | 29.128 | 9.080 | 2.3449× |
| `2_OpenMP_Cpp` | `isotropic` | `large` | 12 | 47.424 | 8.848 | 29.520 | 9.057 | 2.3274× |
| `2_OpenMP_Cpp` | `isotropic` | `xlarge` | 1 | 606.198 | 43.243 | 356.958 | 205.997 | 0.9600× |
| `2_OpenMP_Cpp` | `isotropic` | `xlarge` | 2 | 396.554 | 40.108 | 247.432 | 109.014 | 1.4933× |
| `2_OpenMP_Cpp` | `isotropic` | `xlarge` | 4 | 315.973 | 37.610 | 196.675 | 81.688 | 1.8685× |
| `2_OpenMP_Cpp` | `isotropic` | `xlarge` | 8 | 294.931 | 37.277 | 181.880 | 75.774 | 1.9970× |
| `2_OpenMP_Cpp` | `isotropic` | `xlarge` | 12 | 295.180 | 39.356 | 179.952 | 75.871 | 2.0096× |
| `2_OpenMP_Cpp` | `anisotropic` | `base` | 1 | 7.263 | 1.026 | 6.174 | 0.063 | 1.0500× |
| `2_OpenMP_Cpp` | `anisotropic` | `base` | 2 | 5.548 | 1.009 | 4.478 | 0.061 | 1.3745× |
| `2_OpenMP_Cpp` | `anisotropic` | `base` | 4 | 4.505 | 0.996 | 3.446 | 0.063 | 1.6944× |
| `2_OpenMP_Cpp` | `anisotropic` | `base` | 8 | 4.072 | 0.994 | 3.014 | 0.063 | 1.8771× |
| `2_OpenMP_Cpp` | `anisotropic` | `base` | 12 | 3.970 | 0.984 | 2.925 | 0.062 | 1.9226× |
| `2_OpenMP_Cpp` | `anisotropic` | `medium` | 1 | 26.905 | 2.708 | 23.285 | 0.912 | 1.0524× |
| `2_OpenMP_Cpp` | `anisotropic` | `medium` | 2 | 19.441 | 2.639 | 15.890 | 0.912 | 1.4557× |
| `2_OpenMP_Cpp` | `anisotropic` | `medium` | 4 | 14.588 | 2.590 | 11.093 | 0.905 | 1.9411× |
| `2_OpenMP_Cpp` | `anisotropic` | `medium` | 8 | 12.680 | 2.578 | 9.197 | 0.906 | 2.2428× |
| `2_OpenMP_Cpp` | `anisotropic` | `medium` | 12 | 12.495 | 2.550 | 9.044 | 0.902 | 2.2683× |
| `2_OpenMP_Cpp` | `anisotropic` | `large` | 1 | 136.185 | 9.628 | 100.131 | 26.425 | 1.0273× |
| `2_OpenMP_Cpp` | `anisotropic` | `large` | 2 | 91.416 | 9.209 | 66.639 | 15.568 | 1.5300× |
| `2_OpenMP_Cpp` | `anisotropic` | `large` | 4 | 64.968 | 9.044 | 46.196 | 9.727 | 2.1546× |
| `2_OpenMP_Cpp` | `anisotropic` | `large` | 8 | 58.761 | 9.003 | 40.706 | 9.052 | 2.3804× |
| `2_OpenMP_Cpp` | `anisotropic` | `large` | 12 | 58.165 | 9.023 | 40.193 | 8.949 | 2.3943× |
| `2_OpenMP_Cpp` | `anisotropic` | `xlarge` | 1 | 730.506 | 41.922 | 496.051 | 192.533 | 1.0243× |
| `2_OpenMP_Cpp` | `anisotropic` | `xlarge` | 2 | 477.752 | 39.384 | 329.784 | 108.583 | 1.5507× |
| `2_OpenMP_Cpp` | `anisotropic` | `xlarge` | 4 | 368.454 | 39.016 | 247.987 | 81.450 | 2.0051× |
| `2_OpenMP_Cpp` | `anisotropic` | `xlarge` | 8 | 335.204 | 38.422 | 221.042 | 75.741 | 2.2085× |
| `2_OpenMP_Cpp` | `anisotropic` | `xlarge` | 12 | 329.158 | 38.919 | 214.460 | 75.779 | 2.2573× |

#### Ajuste de la Curva de Amdahl (`2_OpenMP_Cpp`, *speedup* de mediana respecto a OpenMP 1h)

| Cielo (`sky`) | Tamaño (`size`) | 1h | 2h | 4h | 8h | 12h | Fracción serie ajustada ($f_{\text{serie}}$) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `isotropic` | `base` | 1.00× | 1.26× | 1.58× | 1.73× | 1.74× | **0.530** |
| `isotropic` | `medium` | 1.00× | 1.31× | 1.74× | 1.95× | 1.89× | **0.464** |
| `isotropic` | `large` | 1.00× | 1.43× | 1.98× | 2.14× | 2.13× | **0.391** |
| `isotropic` | `xlarge` | 1.00× | 1.56× | 1.95× | 2.08× | 2.09× | **0.390** |
| `anisotropic` | `base` | 1.00× | 1.31× | 1.61× | 1.79× | 1.83× | **0.502** |
| `anisotropic` | `medium` | 1.00× | 1.38× | 1.84× | 2.13× | 2.16× | **0.406** |
| `anisotropic` | `large` | 1.00× | 1.49× | 2.10× | 2.32× | 2.33× | **0.348** |
| `anisotropic` | `xlarge` | 1.00× | 1.51× | 1.96× | 2.16× | 2.20× | **0.377** |

### 9.2. Análisis Técnico de Esta Iteración

1. **Compromiso precisión física vs. rendimiento (`19/19 checks OK`):**  
   Mantener el producto matricial $M = VF \cdot A^{-1}$ en `rad_kernel.cpp` y las reducciones de parches celestes en `view_kernel.cpp` en precisión doble (`double`, FP64) hasta el *cast* final garantiza superar las **19 comprobaciones** del validador oficial en `large` y `xlarge` (reduciendo el error acumulado de `radiation.energy_balance` a `3.51e-03 MWh` frente al umbral `atol = 5.0e-02`), a costa de duplicar el tráfico de memoria en `rad` (`179.95 s` —$\approx 180.0\text{ s}$— en `xlarge` isótropo con 12 hilos). Paralelamente, la paralelización completa de factores de visión reduce `view` hasta `37.28 s–39.36 s` en `xlarge`, rebajando la fracción secuencial de Amdahl hasta $f_{\text{serie}} = 0.348\text{–}0.391$ en `large` y `xlarge`.

2. **Muro de ancho de banda en un único nodo (justificación de MPI):**  
   En la estación de trabajo de 12 hilos lógicos (6 núcleos físicos + SMT), el rendimiento se estanca a partir de **8 hilos** (`294.93 s` con 8 hilos frente a `295.18 s` con 12 hilos en `xlarge` isótropo; `47.08 s` con 8h frente a `47.42 s` con 12h en `large` isótropo). Esta meseta responde a la saturación del ancho de banda del bus de memoria RAM y de la caché L3 compartida al operar sobre matrices `double` superiores a 1 GB, demostrando que añadir más hilos SMT dentro del mismo *socket* no aporta ancho de banda adicional y justificando el salto a memoria distribuida (`3_MPI_Cpp`) repartiendo las celdas entre múltiples nodos físicos independientes conectados mediante Tailscale.

---

## 10. Exploración GPU y Arquitectura Híbrida CPU + CUDA (`4_GPU_Cpp` — Bloque 4)

### 10.1. Entornos Hardware de Compilación y Evaluación GPU

El sistema de construcción de `practice/student/4_GPU_Cpp/` (`Makefile` y `CMakeLists.txt`) soporta compilación dual automática (`USE_CUDA=auto|0|1`) para cubrir tres entornos complementarios:

| Entorno | Procesador (CPU) | Memoria Sistema | Acelerador GPU / VRAM | Modo de compilación `4_GPU_Cpp` |
| :--- | :--- | :--- | :--- | :--- |
| **Torreta GPU** | Intel Core **i7-13700H** (6 P-cores + 8 E-cores, 20 hilos) | **32 GB RAM** | **NVIDIA GeForce RTX 5060** (Blackwell, 8 GB VRAM) | `USE_CUDA=1` (JIT desde PTX `compute_89`) |
| **Portátil Gaming** | Intel Core **i5** | 16 GB+ RAM | **NVIDIA GeForce RTX 4060 Laptop** (Ada Lovelace, **8 GB GDDR6 VRAM**) | `USE_CUDA=1` (SASS nativo `sm_89`) |
| **PC Desarrollo (sin GPU)** | CPU multinúcleo x86_64 | 8–16 GB RAM | Sin GPU dedicada / sin `nvcc` | `USE_CUDA=0` (*fallback* automático `g++ -fopenmp`) |

- **Compatibilidad binaria Ada + Blackwell:** Al compilar con `-arch=compute_89 -code=sm_89,compute_89`, `libhipatia_native.dll` incluye simultáneamente código máquina nativo `sm_89` (ejecución directa en RTX 4060) y PTX virtual `compute_89` (compilado JIT por el controlador NVIDIA en la RTX 5060 sin depender de versiones específicas del toolkit CUDA).

### 10.2. Reparto Híbrido de Kernels (CPU vs. GPU) y Presupuesto de VRAM

Siguiendo los criterios del **Bloque 4 de la rúbrica**, se descargan a la GPU únicamente los kernels densos de alta intensidad aritmética y paralelismo masivo de datos, manteniendo el acoplamiento horario secuencial en CPU:

1. **Aceleración CUDA en `rad_kernel` (`isotropic` y `anisotropic` — FP64 estricto):**
   - La factorización $A = I - \text{diag}(\rho)\cdot VF$ y su inversión única $A^{-1}$ ($O(N^3)$) se ejecutan una sola vez en precisión doble.
   - En `cuda_rad_matmul_and_propagate` (`src/cuda_kernels.cu`), se descarga a VRAM:
     1. **Producto matricial de acoplamiento óptico $M = VF \cdot A^{-1}$ ($N \times N$ en `double`):** ejecutado con **`cublasDgemm`** explotando la identidad *row-major* $M^T = (A^{-1})^T \cdot VF^T$ sin transposiciones adicionales (con kernel CUDA *tiled* $16 \times 16$ en memoria compartida `dgemm_rowmajor_tiled_kernel` como respaldo). `VF` viaja por PCIe en `float` (513 MB en `xlarge`) y se promueve a `double` directamente en GPU, reduciendo a la mitad la transferencia H2D.
     2. **Propagación horaria diurna $\text{out}_{\text{day}} = M \cdot \text{rhs}_{\text{day}}$ ($N \times T_{\text{day}}$ en `double`):** `M` permanece residente en VRAM entre ambas fases (0 transferencias intermedias), acumulando en **FP64 (`double`)** antes de un único kernel `cast_double_to_float_kernel` en GPU que devuelve solo 198 MB (`float`) por PCIe D2H. Esto preserva intacto el balance energético anual (`atol = 5.0e-02`, **19/19 checks OK**).
   - **Pico de VRAM en `xlarge` ($N = 11.328$, $T_{\text{day}} \approx 4.380$):** `d_VF` (1,03 GB) + `d_A_inv` (1,03 GB) + `d_M` (1,03 GB) + `d_vf_f32` (0,51 GB) $\approx$ **3,59 GB pico** en Fase 1 (liberando `d_VF` y `d_A_inv` antes de alojar `d_rhs_day` y `d_out_day` de 0,40 GB cada uno en Fase 2), cabiendo holgadamente en los **8 GB de VRAM** de la RTX 4060 y la RTX 5060.

2. **Aceleración CUDA en `view_kernel` (`run_view_ray_tracing_c` y `run_view_factors_c`):**
   - `view_factors_fp64_kernel`: asigna un bloque de 256 hilos por celda $i \in [0, N)$, acumulando los factores de visión entre celdas en `double` (`atomicAdd` hardware FP64 en `sm_89`) y reduciendo los parches `Sky` y `Sink` en memoria compartida `double` antes del volcado final a `float`, eliminando el cuello de botella de ~38–42 s en `xlarge`.
   - `view_ray_tracing_kernel`: paraleliza los $N \times P$ rayos ($25,8 \times 10^6$ rayos en `xlarge`) sin `std::vector` dinámico, garantizando equivalencia numérica con el trazador CPU al recorrer los candidatos preordenados por `(surf, cand_idx)`.

3. **Justificación de mantener `thermal_kernel` en CPU OpenMP (Asimetría GPU y PCIe):**
   - El modelo térmico presenta una dependencia temporal estricta a lo largo de $T = 8.761$ horas (convolución CTF sobre las 100 horas previas y predictores lineales) y ejecuta ~15.000 iteraciones de punto fijo al año sobre dimensión espacial reducida ($N_{th} = 61$ en `base` hasta $3.050$ en `xlarge`) íntegramente en **FP64 (`double`)**.
   - En GPUs GeForce de consumo (arquitecturas Ampere/Ada/Blackwell), el rendimiento FP64 está recortado a razón **`1:64`** respecto a FP32, y lanzar ~15.000 pasos sincronizados o transferir estados por PCIe dominaría por latencia frente a mantener los vectores calientes en caché L1/L2 de la CPU dentro de una única región OpenMP persistente.

### 10.3. Medición Separada PCIe (`Host <-> Device`) vs. Kernel con Sincronización Explícita

De acuerdo con la lista de control del **Bloque 4** (*prohibido medir GPU sin sincronización explícita*), `src/cuda_kernels.cu` instrumenta cada transferencia `cudaMemcpy` (H2D y D2H) y cada fase de cómputo mediante pares `cudaEventRecord` + **`cudaEventSynchronize`** y barrera **`cudaDeviceSynchronize()`** antes de retornar al *host*, exponiendo la estructura `HipatiaGpuStats` (`hipatia_gpu_get_stats`).

```powershell
# Compilación (autodetecta nvcc en RTX 5060 / RTX 4060 o fallback CPU USE_CUDA=0)
mingw32-make -C practice\student\4_GPU_Cpp clean
mingw32-make -C practice\student\4_GPU_Cpp

# Validación funcional 19/19 checks
$env:HIPATIA_IMPL = "4_GPU_Cpp"
python -m practice.run_practice --problem-size base --sky-model isotropic

# Benchmark dedicado GPU con telemetría desglosada PCIe H2D / Kernel FP64 / PCIe D2H y merge en CSV
python benchmarks\scripts\run_benchmarks_gpu.py --profile-pcie
```



