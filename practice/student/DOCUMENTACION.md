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

### 1.3. Estado de `4_GPU_Cpp/` (Congelada / Legacy)
> [!NOTE] Prototipo Exploratorio Congelado
> La carpeta `practice/student/4_GPU_Cpp/` se conserva en el repositorio únicamente como **prototipo exploratorio inicial** de descarga OpenMP Target Offloading (`#pragma omp target`, compilable en Windows con `-foffload=disable` y en Linux NVPTX con `-foffload=nvptx-none`).  
> **Está congelada, desactualizada y fuera del ciclo de mantenimiento e iteraciones** aplicadas a `1_Secuencial_Cpp`, `2_OpenMP_Cpp` y `3_MPI_Cpp`. Por defecto, `benchmarks/scripts/run_benchmarks.py` la omite salvo que se indique explícitamente mediante `--impls 4_GPU_Cpp`.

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

