# Memoria Técnica: Optimización y Paralelización del Simulador Urbano Hipatia

**Autor:** Ángel Lucas Rubio (`angel.lucasrubio@alum.uca.es`) · **Asignatura:** Programación Paralela y Distribuida (PPD 2026/2027)  
**Repositorio (rama `New`):** <https://github.com/OroJackson01/reto-hipatia-ppd/tree/New>

---

## 1. Resumen ejecutivo y estado del proyecto

Este documento recoge el itinerario completo de optimización, paralelización y evaluación de rendimiento sobre el simulador energético urbano Hipatia, contrastando cada decisión de diseño con los resultados experimentales obtenidos y las métricas del Tema 4.

| Estado | Implementación | Arquitectura | Validación | Cobertura experimental |
| :---: | :--- | :--- | :---: | :--- |
| 🟢 | `0_Secuencial_Python` | Referencia base (NumPy / OpenBLAS) | 19/19 | `base-xlarge`, cielo isótropo y anisótropo |
| 🟢 | `1_Secuencial_Cpp` | C++17 secuencial (FP64, memoria contigua) | 19/19 | `base-xlarge`, cielo isótropo y anisótropo |
| 🟢 | `2_OpenMP_Cpp` | Memoria compartida CPU (OpenMP) | 19/19 | 1, 2, 4, 8 y 12 hilos (`base-xlarge`) |
| 🟢 | `3_MPI_Cpp` | Memoria distribuida + compartida (MS-MPI + OpenMP) | 19/19 | 1 PC (`1r×3h`, `1r×6h`, `2r×3h`) y 2 PCs (`2r×6h`) |
| 🟢 | `4_GPU_Cpp` | Híbrido CUDA + cuBLAS (FP64) + OpenMP | 19/19 | NVIDIA RTX 5060 + 12 hilos CPU (`base-xlarge`) |

**Conclusión principal:** con la red VPN disponible entre ambos equipos, la ejecución distribuida en 2 nodos (`2r×6h`) queda penalizada por el coste de comunicación en `rad`. El mejor tiempo global en `xlarge` lo obtiene `2_OpenMP_Cpp` con 12 hilos en un único nodo (`265.302 s` en cielo isótropo), seguido muy de cerca por `3_MPI_Cpp` en 1 PC (`1r×6h`, `278.257 s`) y `4_GPU_Cpp` (`282.979 s`).

---

## 2. Entorno experimental

Todas las pruebas locales se ejecutaron en el equipo **`Torre`**. El equipo **`Portátil`** se incorporó específicamente como segundo nodo de cómputo en `3_MPI_Cpp` mediante Tailscale P2P / LAN.

| Característica | `Torre` (nodo principal) | `Portátil` (nodo secundario MPI) |
| :--- | :--- | :--- |
| **IP Tailscale** | `100.116.96.21` | `100.115.113.64` |
| **CPU** | Intel Core i5-12400F (12th Gen), 6P+0E (6 núcleos / 12 hilos) | Intel Core i7-13700H (13th Gen), 6P+8E (14 núcleos / 20 hilos) |
| **Jerarquía caché** | L1: 480 KB · L2: 7,5 MB · L3: 18,0 MB | L1: 1,2 MB · L2: 11,5 MB · L3: 24,0 MB |
| **Memoria RAM** | 32,0 GB DDR5 | 32,0 GB DDR5 |
| **GPU** | NVIDIA GeForce RTX 5060 (8,0 GB VRAM) | NVIDIA GeForce RTX 4060 Laptop (8,0 GB VRAM) |

Dado que ambos nodos tienen hardware heterogéneo (`6P+0E` frente a `6P+8E`), se evalúa primero un reparto estático homogéneo por bloques de filas para analizar el impacto del desbalanceo y la comunicación.

---

## 3. Itinerario de desarrollo e iteraciones técnicas

### 3.1 Punto de partida: `0_Secuencial_Python`

El simulador calcula el comportamiento energético de las superficies de un distrito urbano durante un año completo (8.761 horas) en tres fases acopladas:

1. **`view` (visión y geometría):** trazado de rayos para determinar qué fracción de cielo y de otros edificios ve cada celda urbana, construyendo la matriz densa de factores de visión $VF$.
2. **`rad` (radiación de onda corta):** cálculo de interreflexiones entre fachadas mediante el producto matricial $M = VF \cdot A^{-1}$ y propagación horaria durante las 8.761 horas bajo cielo isótropo (`isotropic`) y anisótropo (`anisotropic`, modelo de Perez). Concentra la mayor parte del cómputo.
3. **`thermal` (balance térmico):** resolución iterativa hora a hora (punto fijo) de temperaturas y flujos de calor. Debido a la dependencia temporal con las horas previas (convolución CTF), **el bucle temporal no es paralelizable**.

**Invariante de validación:** `0_Secuencial_Python` actúa como oráculo de referencia; todas las implementaciones nativas deben reproducir sus resultados físicos dentro de la tolerancia de los 19 checks. Además, NumPy delega las operaciones matriciales en **OpenBLAS**, que paraleliza implícitamente en varios hilos de sistema operativo, por lo que Python no constituye un *baseline* estrictamente monohilo en `rad`.

Tiempos medios (`total` y desglose `view / rad / thermal` en segundos):

| Cielo | `base` | `medium` | `large` | `xlarge` |
| :--- | :---: | :---: | :---: | :---: |
| `isotropic` | **4.674 s**<br><small>(1.37 / 1.87 / 1.44)</small> | **12.149 s**<br><small>(4.19 / 6.02 / 1.94)</small> | **39.514 s**<br><small>(15.05 / 20.43 / 4.04)</small> | **155.118 s**<br><small>(60.43 / 80.98 / 13.70)</small> |
| `anisotropic` | **7.420 s**<br><small>(1.36 / 4.66 / 1.40)</small> | **21.492 s**<br><small>(4.19 / 15.35 / 1.95)</small> | **73.239 s**<br><small>(15.44 / 53.77 / 4.04)</small> | **298.251 s**<br><small>(62.07 / 222.11 / 14.07)</small> |

### 3.2 Iteración 1: `1_Secuencial_Cpp` (Traducción a C++17)

#### Decisiones de diseño y lecciones aprendidas

- **Localidad espacial y compilación:** sustitución de estructuras anidadas por *arrays* contiguos 1D (*row-major*), inversión de bucles internos para recorrido secuencial en caché, eliminación de reservas dinámicas dentro de los bucles horarios y compilación con `-O3 -march=native` (vectorización SIMD/AVX y FMA).
- **Precisión numérica (`double` FP64 frente a `float32`):** las primeras pruebas en `float32` acumulaban errores de redondeo en `large` y `xlarge` que invalidaban el balance energético (`radiation.energy_balance`). Mantener las acumulaciones y productos matriciales en `double` (FP64) garantizó **19/19 checks** en todas las escalas.

| Cielo | `base` | `medium` | `large` | `xlarge` |
| :--- | :---: | :---: | :---: | :---: |
| `isotropic` | **4.435 s**<br><small>(1.38 / 3.02 / 0.04)</small> | **17.307 s**<br><small>(4.18 / 12.34 / 0.79)</small> | **98.521 s**<br><small>(15.15 / 59.61 / 23.76)</small> | **563.133 s**<br><small>(59.44 / 320.13 / 183.57)</small> |
| `anisotropic` | **7.170 s**<br><small>(1.36 / 5.77 / 0.04)</small> | **26.602 s**<br><small>(4.18 / 21.64 / 0.78)</small> | **131.851 s**<br><small>(15.35 / 92.73 / 23.77)</small> | **705.972 s**<br><small>(61.57 / 460.61 / 183.79)</small> |

Aunque C++ secuencial no supera a NumPy/OpenBLAS en `rad` (al ejecutarse en 1 único hilo frente a BLAS multihilo), sabemos que es una base funcional y numéricamente exacta ($T_1$) sobre la que medir el *speedup* algorítmico real.

### 3.3 Iteración 2: `2_OpenMP_Cpp` (Paralelismo CPU en memoria compartida)

#### Decisiones de diseño y lecciones aprendidas

1. **Evitar sobresuscripción inicial:** paralelizar simultáneamente ramas concurrentes con 12 hilos provocaba competencia por los ciclos de CPU y degradaba el rendimiento.
2. **Cuello de botella en `thermal` secuencial:** al concentrar los 12 hilos en `rad` y dejar `thermal` en secuencial, el tiempo de `thermal` en `large` (`23.8 s`) y `xlarge` (`183.6 s`) pasaba a limitar el tiempo total de ejecución.
3. **Umbral de granularidad (`HIPATIA_THERMAL_OMP_MIN_N = 512`):** con menos de 512 celdas térmicas (`base`, `medium`), `thermal` se ejecuta en secuencial para evitar el coste de sincronizar barreras en ~100.000 iteraciones; a partir de 512 celdas (`large`, `xlarge`), se activa OpenMP y `thermal` acelera casi **3×** (`24.42 s` $\rightarrow$ `8.19 s`).

Tiempos totales medios (segundos):

| Cielo | Tamaño | 1 hilo | 2 hilos | 4 hilos | 8 hilos | 12 hilos |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `isotropic` | `base` | 4.106 | 3.285 | 2.628 | 2.404 | 2.351 |
| | `medium` | 16.219 | 12.416 | 9.303 | 8.290 | 8.163 |
| | `large` | 95.302 | 67.119 | 48.101 | 43.120 | 42.720 |
| | `xlarge` | 552.161 | 384.927 | 292.545 | 274.979 | 265.302 |
| `anisotropic` | `base` | 6.927 | 5.202 | 4.164 | 3.842 | 3.698 |
| | `medium` | 25.492 | 18.300 | 13.427 | 12.210 | 11.650 |
| | `large` | 128.134 | 85.978 | 60.425 | 54.881 | 52.390 |
| | `xlarge` | 693.129 | 461.240 | 337.056 | 311.757 | 299.948 |

Entre 8 y 12 hilos la ganancia se reduce al 1–4 %: al operar sobre matrices `double` superiores a 1 GB, el cuello de botella pasa a ser el **ancho de banda de la memoria DDR5**, no la capacidad de cálculo de la CPU.

### 3.4 Iteración 3: `3_MPI_Cpp` (MS-MPI + OpenMP en 1 PC y 2 PCs)

#### Decisiones de diseño y lecciones aprendidas

- **Diagnóstico inicial:** en la primera versión distribuida, `thermal` ejecutaba ~100.000 llamadas colectivas (`MPI_Allreduce`/`MPI_Allgatherv`). Con ~0,8 ms de latencia VPN, se acumulaban **~80 s muertos** incluso en `base`.
- **Rediseño con granularidad gruesa:**
  - `view`: reparto por filas entre *ranks* (`8.50 s` en `large` y `35.38 s` en `xlarge`).
  - `rad`: reducción de volumen de red enviando únicamente las horas diurnas (`n_day_hours`), cálculo local de `global_irradiance` y una única sincronización `MPI_Allgatherv` al finalizar.
  - `thermal`: resolución **local en cada nodo con OpenMP**, sin tráfico de red (`9.19 s` en `large` y `75.68 s` en `xlarge`, prácticamente idéntico en 1 y 2 PCs).

Tiempos totales medios en **1 PC (`Torre`)** y **2 PCs (`Torre + Portátil` por Tailscale)** en segundos:

| Cielo | Tamaño | 1 PC (`1r×3h`) | 1 PC (`1r×6h`) | 1 PC (`2r×3h`) | 2 PCs (`2r×6h`) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `isotropic` | `base` | 3.099 | 2.644 | 3.070 | 24.638 |
| | `medium` | 11.302 | 9.196 | 13.194 | 63.240 |
| | `large` | 58.669 | 45.281 | 83.023 | 233.193 |
| | `xlarge` | 337.361 | 278.257 | 515.358 | 1253.412 |
| `anisotropic` | `base` | 5.001 | 4.121 | 5.079 | 36.799 |
| | `medium` | 16.253 | 13.098 | 18.953 | 107.087 |
| | `large` | 74.178 | 56.139 | 101.343 | 475.431 |
| | `xlarge` | 403.646 | 314.478 | 629.004 | 1684.018 |

**Análisis de los dos escenarios:**
- **En 2 PCs (`Torre + Portátil`):** `view` (`~35 s` en `xlarge`) y `thermal` (`~76 s`) permanecen estables, pero `rad` pasa de `166.4 s` (`1r×6h`) a `1142.4 s` en `isotropic xlarge` (y de `202.4 s` a `1567.0 s` en `anisotropic xlarge`). Todo el sobrecoste procede de transferir matrices FP64 por la VPN y de la espera (`T_IDLE`) generada por el reparto estático entre un `i5-12400F` y un `i7-13700H`.
- **En 1 PC (`2r×3h` frente a `1r×6h`):** sin red, dos procesos MPI compiten por el mismo bus DDR5 y la caché L3, duplicando casi el tiempo en `xlarge` (`515.36 s` frente a `278.26 s`). El mejor resultado MPI en este entorno es `1r×6h`.

### 3.5 Iteración 4: `4_GPU_Cpp` (Aceleración híbrida CUDA + OpenMP)

#### Decisiones de diseño y lecciones aprendidas

Se descargan en la GPU (`NVIDIA RTX 5060`, 8 GB VRAM) el trazado geométrico de `view` y el motor matricial de `rad` mediante `cuBLAS` (`cublasDgemm` en FP64), manteniendo `thermal` en CPU con OpenMP (12 hilos) para evitar 8.761 transferencias ida y vuelta por PCIe.

| Cielo | `base` | `medium` | `large` | `xlarge` |
| :--- | :---: | :---: | :---: | :---: |
| `isotropic` | **2.459 s**<br><small>(1.07 / 1.29 / 0.10)</small> | **9.069 s**<br><small>(2.77 / 4.75 / 1.55)</small> | **47.632 s**<br><small>(9.67 / 26.77 / 11.20)</small> | **282.979 s**<br><small>(40.65 / 156.83 / 85.50)</small> |
| `anisotropic` | **4.030 s**<br><small>(1.04 / 2.89 / 0.10)</small> | **12.959 s**<br><small>(2.75 / 8.67 / 1.54)</small> | **59.179 s**<br><small>(10.07 / 38.00 / 11.11)</small> | **318.466 s**<br><small>(41.81 / 190.54 / 86.12)</small> |

Aunque `rad` en GPU mejora a OpenMP 12 h en `xlarge` (`156.83 s` frente a `160.84 s`), el tiempo total queda ~17–18 s por detrás (`282.98 s` frente a `265.30 s`) por tres factores físicos y de *toolchain*:
1. **Recorte FP64 (1:64) en GPUs de consumo:** la RTX 5060 destaca en `float32`, pero el requisito de precisión energética exige `double`.
2. **Transferencias PCIe y compilación JIT:** mover matrices de más de 1 GB entre RAM y VRAM, sumado a la compilación JIT del PTX (`sm_89` $\rightarrow$ `sm_120` Blackwell) en la primera repetición (`294.6 s` en rep 1 frente a `273.5 s` en rep 2).
3. **Compilador anfitrión en Windows:** `nvcc` exige compilar la parte CPU (`thermal`) con `cl.exe` (MSVC, OpenMP 2.0), menos eficiente en este bucle que `g++ -O3 -march=native` (`libgomp`) usado en `2_OpenMP_Cpp` (`85.5 s` frente a `69.8 s` en `thermal`).

---

## 4. Análisis de rendimiento (Tema 4: Evaluación del rendimiento)

Las gráficas de esta sección se generan en `benchmarks/plots/` mediante `python benchmarks\scripts\generate_plots.py` a partir de `benchmarks/results/summary_benchmarks.csv` y `raw_benchmarks.csv`.

### 4.1 Descomposición del tiempo: $T = T_{\text{PROC}} + T_{\text{COM}} + T_{\text{IDLE}}$

![Desglose de fases, cielo isotrópico](benchmarks/plots/07_desglose_fases_isotropic.png)
![Desglose de fases, cielo anisotrópico](benchmarks/plots/07_desglose_fases_anisotropic.png)

En CPU y GPU el tiempo corresponde casi íntegramente a cómputo ($T_{\text{PROC}}$), dominado por `rad` y, en escalas grandes, por `thermal`. En `3_MPI_Cpp` sobre 2 PCs emerge un bloque dominante dentro de `rad` asociado al coste de comunicación $T_{\text{COM}} = \text{latencia} + L \cdot T_{\text{TR}}$ y al tiempo ocioso $T_{\text{IDLE}}$ derivado de la heterogeneidad entre nodos: la latencia explica el salto en `base` (~+22 s) y el volumen $L$ de matrices FP64 explica la escalada hasta `xlarge`.

### 4.2 Speedup absoluto, algorítmico e ideal

- **Speedup algorítmico ($S_N = T_{1,\text{C++}} / T_N$):** compara cada configuración paralela frente a `1_Secuencial_Cpp` (métrica exigida por la rúbrica).
- **Speedup absoluto ($S_N = T_{0,\text{Python}} / T_N$):** compara frente a `0_Secuencial_Python` (combina ganancia de lenguaje y paralelismo).
- **Recta ideal ($S_N = N$):** cota lineal teórica.

![Speedup absoluto y algorítmico](benchmarks/plots/08_speedup_absoluto_algoritmico.png)

El régimen observado es claramente **sublineal** (≈1,75–2,5× a 12 hilos). Los valores puntuales ligeramente superiores a 1 con 1 hilo en `2_OpenMP_Cpp` (p. ej. `1.08×` en `base`) se deben a mejoras de localidad en `view` respecto a `1_Secuencial_Cpp`, no a paralelismo. Frente a Python, el speedup absoluto es moderado porque OpenBLAS ya paraleliza `rad`.

### 4.3 Eficiencia computacional ($E_N = S_N / N$)

![Eficiencia OpenMP y MPI](benchmarks/plots/09_eficiencia.png)

En OpenMP la eficiencia desciende progresivamente al aumentar hilos hasta situarse en torno a **0,15–0,20** con 12 hilos, reflejando el peso de la fracción secuencial y la saturación del ancho de banda DDR5. En MPI, pasar de 1 a 2 *ranks* produce una eficiencia inferior a 0,5 en ambos entornos (contención de memoria en 1 PC; sobrecoste de red en 2 PCs).

### 4.4 Paralelabilidad ($P = TP_1 / TP_N$)

![Paralelabilidad OpenMP y MPI](benchmarks/plots/10_paralelabilidad.png)

Evaluada frente a la propia implementación con una unidad de ejecución (`OpenMP 1h` frente a `Nh`, y `MPI 1r` frente a `2r`), OpenMP muestra crecimiento monótono pero alejado de la diagonal ideal, mientras que en MPI `P < 1` confirma que añadir un segundo proceso empeora el tiempo en esta configuración.

### 4.5 Ley de Amdahl: $S_N \le \dfrac{1}{S + P/N}$

![Curvas de Amdahl](benchmarks/plots/11_amdahl_curvas.png)

Fracción secuencial estimada $S$ (ajustada con el *speedup* a 12 hilos respecto a OpenMP 1 h) y cota asintótica máxima $1/S$:

| Cielo | Tamaño | Speedup 12 h (vs OMP 1 h) | Fracción serie $S$ | Cota asintótica $1/S$ |
| :--- | :--- | ---: | ---: | ---: |
| `isotropic` | `base` | 1.75× | 0.535 | 1.87× |
| `isotropic` | `medium` | 1.99× | 0.454 | 2.20× |
| `isotropic` | `large` | 2.24× | 0.377 | 2.65× |
| `isotropic` | `xlarge` | 2.08× | 0.411 | 2.43× |
| `anisotropic` | `base` | 1.87× | 0.486 | 2.06× |
| `anisotropic` | `medium` | 2.18× | 0.401 | 2.49× |
| `anisotropic` | `large` | 2.45× | 0.338 | 2.96× |
| `anisotropic` | `xlarge` | 2.31× | 0.358 | 2.79× |

Al aumentar el tamaño del problema (`base` $\rightarrow$ `large`), la fracción secuencial $S$ se reduce (~0,53 $\rightarrow$ ~0,38 en isótropo; ~0,49 $\rightarrow$ ~0,34 en anisótropo), confirmando el efecto Gustafson: la carga paralela crece más rápido que la secuencial. En `xlarge` $S$ repunta ligeramente por la saturación de memoria.

### 4.6 Dispersión entre repeticiones

![Boxplots de dispersión](benchmarks/plots/04_boxplots_dispersion.png)

Las mediciones en CPU presentan una dispersión mínima (décimas de segundo), lo que respalda la estabilidad de las medias. En `4_GPU_Cpp` se aprecia mayor variabilidad en `large` y `xlarge` (273–295 s en `xlarge` isotrópico), atribuible a la compilación JIT inicial y a la latencia del bus PCIe.

### 4.7 Granularidad, latencia y balanceo

- **Granularidad:** tanto el umbral `HIPATIA_THERMAL_OMP_MIN_N = 512` como la reducción a una única barrera en `3_MPI_Cpp` demuestran que el paralelismo de grano fino solo resulta rentable cuando el cómputo entre sincronizaciones supera ampliamente el coste de gestión.
- **Balanceo estático frente a dinámico:** en nodos heterogéneos (`i5-12400F` frente a `i7-13700H`), el reparto estático igualitario penaliza con tiempos de espera ($T_{\text{IDLE}}$); un reparto ponderado por capacidad de cómputo sería la extensión natural.

---

## 5. Guía manual de compilación y validación (`19/19 checks`)

Comandos para `cmd` de Windows ejecutados desde la raíz del repositorio (`Reto_Final`).

### 5.1 Verificación de herramientas
```cmd
where python
where mpiexec
mingw32-make --version
nvcc --version
```

### 5.2 `0_Secuencial_Python`
No requiere compilación. Los adaptadores de referencia se encuentran en `practice\student\0_Secuencial_Python\` y su batería de tiempos se ejecuta mediante:
```cmd
python benchmarks\scripts\run_benchmarks_local.py --sizes base --sky-models isotropic anisotropic
```

### 5.3 `1_Secuencial_Cpp`
```cmd
cd practice\student\1_Secuencial_Cpp
mingw32-make clean && mingw32-make
cd ..\..\..
set HIPATIA_IMPL=1_Secuencial_Cpp
python -m practice.run_practice --sky-model isotropic --problem-size base
python -m practice.run_practice --sky-model anisotropic --problem-size base
```

### 5.4 `2_OpenMP_Cpp`
```cmd
cd practice\student\2_OpenMP_Cpp
mingw32-make clean && mingw32-make
cd ..\..\..
set HIPATIA_IMPL=2_OpenMP_Cpp
set OMP_NUM_THREADS=12
python -m practice.run_practice --sky-model isotropic --problem-size base
python -m practice.run_practice --sky-model anisotropic --problem-size base
```

### 5.5 `3_MPI_Cpp` (MS-MPI Runtime + SDK)
```cmd
cd practice\student\3_MPI_Cpp
mingw32-make clean && mingw32-make
cd ..\..\..
set HIPATIA_IMPL=3_MPI_Cpp
```
Ejecución local en 1 PC (`Torre`):
```cmd
set OMP_NUM_THREADS=6
mpiexec -n 1 python -m practice.run_practice --sky-model isotropic --problem-size base
set OMP_NUM_THREADS=3
mpiexec -n 2 python -m practice.run_practice --sky-model anisotropic --problem-size base
```
Ejecución distribuida en 2 PCs (`Torre + Portátil` sobre Tailscale, con el repositorio compilado y `smpd` activo en ambos nodos):
```cmd
python benchmarks\scripts\run_benchmarks_mpi.py --hosts "100.116.96.21:1,100.115.113.64:1" --mpi-ranks 2 --omp-threads 6 --sizes base --sky-models isotropic anisotropic --reps 3
```
Si la ruta del repositorio o del intérprete Python difiere en el nodo remoto, añadir `--remote-repo-root` y `--remote-python`. Para validación directa de `run_practice` en 2 PCs:
```cmd
mpiexec -hosts 2 100.116.96.21 1 100.115.113.64 1 -genv HIPATIA_IMPL 3_MPI_Cpp -genv OMP_NUM_THREADS 6 python -m practice.run_practice --sky-model isotropic --problem-size base
```

### 5.6 `4_GPU_Cpp` (CUDA Toolkit + Visual Studio Build Tools)
```cmd
"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
cd practice\student\4_GPU_Cpp
mingw32-make clean && mingw32-make
cd ..\..\..
set HIPATIA_IMPL=4_GPU_Cpp
set OMP_NUM_THREADS=12
python -m practice.run_practice --sky-model isotropic --problem-size base
python -m practice.run_practice --sky-model anisotropic --problem-size base
```
La ruta de `vcvars64.bat` depende de la edición de Visual Studio instalada. El `Makefile` detecta `nvcc` automáticamente y, en su ausencia, compila un respaldo funcional en CPU mediante `USE_CUDA=0`.

### 5.7 Regeneración de benchmarks y gráficas
```cmd
python benchmarks\scripts\run_benchmarks_local.py
python benchmarks\scripts\run_benchmarks_gpu.py
python benchmarks\scripts\generate_plots.py
```

---

## 6. Conclusiones finales

1. **Elección óptima según escenario:** en un único nodo de trabajo, `2_OpenMP_Cpp` con 12 hilos ofrece el menor tiempo global (`265.302 s` en `xlarge` isotrópico), seguido de `3_MPI_Cpp` (`1r×6h`) y `4_GPU_Cpp`.
2. **Compromiso precisión–rendimiento:** exigir `double` (FP64) para preservar el balance energético (19/19 checks) limita la ventaja de las GPUs de consumo (recorte 1:64 en FP64), aunque `4_GPU_Cpp` logra superar a OpenMP 12 h en el núcleo matricial `rad` de `xlarge`.
3. **Limitación por ancho de banda de memoria:** en operaciones matriciales densas superiores a 1 GB, el escalado de 8 a 12 hilos apenas aporta mejora y la ejecución de 2 procesos MPI en un mismo nodo (`2r×3h`) sufre contención en el bus DDR5.
4. **Impacto de la comunicación distribuida:** bajo el modelo $T_{\text{COM}} = \text{latencia} + L \cdot T_{\text{TR}}$, la transferencia de matrices FP64 sobre VPN penaliza más que el ahorro de cómputo. El aprovechamiento multinodo real exige interconexiones de baja latencia y gran ancho de banda o un reparto ponderado adaptado a hardware heterogéneo.
5. **Diseño modular y validado:** las cinco implementaciones comparten interfaz y superan los 19/19 checks en todas las escalas (`base-xlarge`), permitiendo una comparación directa y reproducible.
