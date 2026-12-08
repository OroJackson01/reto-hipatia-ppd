# Conclusiones y bitácora del proyecto — Reto Hipatia (PPD 2026/2027)

> Documento para repasar con el profesor: qué se hizo, qué pasó en cada experimento y por qué.
> Repositorio (rama `New`): <https://github.com/OroJackson01/reto-hipatia-ppd/tree/New>

---

## 1. Resumen ejecutivo y estado del proyecto

| Estado | Implementación | Qué es | Validación | Medido |
| :---: | :--- | :--- | :---: | :--- |
| 🟢 | `0_Secuencial_Python` | Referencia (oráculo) | 19/19 | `base`→`xlarge`, isótropo y anisótropo |
| 🟢 | `1_Secuencial_Cpp` | Traducción a C++ con FP64 | 19/19 | `base`→`xlarge` |
| 🟢 | `2_OpenMP_Cpp` | Paralelismo CPU (memoria compartida) | 19/19 | 1, 2, 4, 8 y 12 hilos |
| 🟢 | `3_MPI_Cpp` | MPI + OpenMP, 1 PC y 2 PCs (Tailscale) | 19/19 | 1 PC (`1r×3h`, `1r×6h`, `2r×3h`) y 2 PCs (`2r×6h`) |
| 🟢 | `4_GPU_Cpp` | CUDA + cuBLAS (FP64) + OpenMP | 19/19 | RTX 5060, 12 hilos |

Resultado honesto en una frase: **con la red disponible, repartir entre dos PCs no acelera** (el coste de comunicación domina); el mejor tiempo en `xlarge` lo da OpenMP en un solo PC, con la GPU y MPI en 1 PC muy cerca.

---

## 2. Entorno experimental

**Todas las pruebas locales se ejecutaron en `Torre`.** `Portátil` se incorporó únicamente como segundo nodo de `3_MPI_Cpp`, por Tailscale P2P / LAN.

| | `Torre` (principal) | `Portátil` (nodo 2 de MPI) |
| :--- | :--- | :--- |
| IP Tailscale | `100.116.96.21` | `100.115.113.64` |
| CPU | Intel Core i5-12400F (12th Gen), 6 núcleos / 12 hilos | Intel Core i7-13700H (13th Gen), 14 núcleos / 20 hilos |
| Caché | L1 480 KB · L2 7,5 MB · L3 18,0 MB | L1 1,2 MB · L2 11,5 MB · L3 24,0 MB |
| RAM | 32 GB DDR5 | 32 GB DDR5 |
| GPU | NVIDIA GeForce RTX 5060 (8 GB VRAM) | NVIDIA GeForce RTX 4060 Laptop (8 GB VRAM) |

Los nodos son **heterogéneos** (CPU distinta, 12 vs 20 hilos), lo que condiciona el reparto estático de MPI.

---

## 3. Itinerario de desarrollo

### 3.1 Punto de partida: `0_Secuencial_Python`

El simulador calcula, para un distrito urbano, el comportamiento energético de sus superficies durante un año (8.761 horas):

1. **`view` (visión / geometría):** trazado de rayos para saber qué porcentaje de cielo y de otros edificios ve cada celda → matriz densa $VF$.
2. **`rad` (radiación):** rebotes de luz entre fachadas, $M = VF \cdot A^{-1}$, y propagación hora a hora (8.761 h) con cielo `isotropic` o `anisotropic` (Perez). Es el bloque más pesado, sobre todo en anisótropo.
3. **`thermal` (térmico):** solver iterativo (punto fijo) hora a hora de temperaturas y flujos de calor. Cada hora depende de las anteriores, así que **el bucle temporal no se puede paralelizar**.

**Por qué no se modifica:** es el oráculo de validación; el resto de versiones deben dar los mismos resultados físicos (19 checks).
**Por qué NumPy ya es rápido:** usa **OpenBLAS**, que paraleliza implícitamente las operaciones matriciales, así que Python no es un baseline realmente de 1 hilo en `rad`.

Tiempos medios (`total` | `view / rad / thermal`, segundos):

| Cielo | `base` | `medium` | `large` | `xlarge` |
| :--- | :--- | :--- | :--- | :--- |
| `isotropic` | 4.674 \| 1.368 / 1.870 / 1.437 | 12.149 \| 4.190 / 6.023 / 1.937 | 39.514 \| 15.050 / 20.429 / 4.035 | 155.118 \| 60.434 / 80.982 / 13.703 |
| `anisotropic` | 7.420 \| 1.359 / 4.661 / 1.400 | 21.492 \| 4.194 / 15.346 / 1.952 | 73.239 \| 15.435 / 53.768 / 4.036 | 298.251 \| 62.070 / 222.112 / 14.069 |

### 3.2 Iteración 1: `1_Secuencial_Cpp`

Qué cambiamos: arrays **contiguos 1D row-major**, **inversión de bucles** para localidad de caché, **cero reservas dentro de los bucles horarios** y `-O3 -march=native`.

**Lección clave: `double` (FP64) en vez de `float32`.** Con `float32` los redondeos acumulados en `large` y `xlarge` rompían el balance energético (`radiation.energy_balance`). Acumular en `double` permitió **19/19 checks** en todos los tamaños.

| Cielo | `base` | `medium` | `large` | `xlarge` |
| :--- | :--- | :--- | :--- | :--- |
| `isotropic` | 4.435 \| 1.378 / 3.016 / 0.042 | 17.307 \| 4.179 / 12.337 / 0.791 | 98.521 \| 15.145 / 59.613 / 23.763 | 563.133 \| 59.440 / 320.125 / 183.567 |
| `anisotropic` | 7.170 \| 1.357 / 5.772 / 0.041 | 26.602 \| 4.183 / 21.635 / 0.783 | 131.851 \| 15.350 / 92.729 / 23.772 | 705.972 \| 61.573 / 460.606 / 183.792 |

C++ no supera a NumPy/OpenBLAS en `rad` (que ya era multihilo implícito): su valor es ser la base correcta (`T_1`) para paralelizar.

### 3.3 Iteración 2: `2_OpenMP_Cpp`

1. **Todo con 12 hilos en ramas simultáneas:** los hilos competían por los ciclos de CPU (sobresuscripción) y empeoraba.
2. **`thermal` secuencial, 12 hilos en `rad`:** bien en `base`/`medium`, pero en `large`/`xlarge` el `thermal` secuencial (`23.8 s` y `183.6 s`) frenaba el total.
3. **Umbral de granularidad `HIPATIA_THERMAL_OMP_MIN_N = 512`:** con menos de 512 celdas térmicas (`base`, `medium`) `thermal` va secuencial, para no pagar la sincronización en ~100k iteraciones; con 512 o más (`large`, `xlarge`) se paraleliza y gana casi **3×** (`24.42 s` → `8.19 s`).

Tiempos totales medios (s):

| Cielo | Tamaño | 1 h | 2 h | 4 h | 8 h | 12 h |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `isotropic` | `base` | 4.106 | 3.285 | 2.628 | 2.404 | 2.351 |
| | `medium` | 16.219 | 12.416 | 9.303 | 8.290 | 8.163 |
| | `large` | 95.302 | 67.119 | 48.101 | 43.120 | 42.720 |
| | `xlarge` | 552.161 | 384.927 | 292.545 | 274.979 | 265.302 |
| `anisotropic` | `base` | 6.927 | 5.202 | 4.164 | 3.842 | 3.698 |
| | `medium` | 25.492 | 18.300 | 13.427 | 12.210 | 11.650 |
| | `large` | 128.134 | 85.978 | 60.425 | 54.881 | 52.390 |
| | `xlarge` | 693.129 | 461.240 | 337.056 | 311.757 | 299.948 |

De 8 a 12 hilos se gana poco (1–4 %): el cuello de botella pasa a ser el **ancho de banda de memoria** (matrices `double` de >1 GB), no el número de núcleos.

### 3.4 Iteración 3: `3_MPI_Cpp` (MS-MPI + OpenMP)

**Diagnóstico inicial.** En la primera versión `thermal` también se distribuía. Al ser iterativo hora a hora, hacía unas **100.000** llamadas a `MPI_Allreduce`/`MPI_Allgatherv`; con ~0,8 ms de latencia de VPN eran **~80 s muertos** incluso en `base`.

**Rediseño (granularidad gruesa).**
- `view`: reparto por filas entre ranks (`8.50 s` en `large` y `35.38 s` en `xlarge`).
- `rad`: se reduce el tráfico enviando solo las horas diurnas (`n_day_hours`) y calculando `global_irradiance` en local; una única sincronización `MPI_Allgatherv` al final.
- `thermal`: cada PC lo resuelve **en local con OpenMP**, sin red (`9.19 s` en `large`, `75.68 s` en `xlarge`, idéntico en 1 y 2 PCs).

**Resultados.** Etiquetas: **1 PC** = solo `Torre`; **2 PCs** = `Torre + Portátil` por Tailscale (`--hosts "100.116.96.21:1,100.115.113.64:1"`, `ranks=2, threads=6`). Tiempo total en segundos (`view / rad / thermal` entre paréntesis en la fila de `rad` del análisis):

| Cielo | Tamaño | 1 PC `1r×3h` | 1 PC `1r×6h` | 1 PC `2r×3h` | **2 PCs `2r×6h`** |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `isotropic` | `base` | 3.099 | 2.644 | 3.070 | 24.638 |
| | `medium` | 11.302 | 9.196 | 13.194 | 63.240 |
| | `large` | 58.669 | 45.281 | 83.023 | 233.193 |
| | `xlarge` | 337.361 | 278.257 | 515.358 | 1253.412 |
| `anisotropic` | `base` | 5.001 | 4.121 | 5.079 | 36.799 |
| | `medium` | 16.253 | 13.098 | 18.953 | 107.087 |
| | `large` | 74.178 | 56.139 | 101.343 | 475.431 |
| | `xlarge` | 403.646 | 314.478 | 629.004 | 1684.018 |

Desglose de `rad` (el bloque que contiene la sincronización): `isotropic xlarge` pasa de **166.4 s** (1 PC, `1r×6h`) a **1142.4 s** (2 PCs); `anisotropic xlarge` de **202.4 s** a **1567.0 s**. `view` y `thermal` casi no cambian entre 1 y 2 PCs (≈35 s y ≈76 s en `xlarge`): **todo el sobrecoste está en la comunicación de `rad`**.

**Qué ocurre en cada escenario:**
- **2 PCs:** el tiempo sube con el tamaño porque crece el volumen $L$ de las matrices FP64 que hay que mover por la VPN (p. ej. una matriz $11328 \times 8760$ de `double` ocupa ≈ 0,8 GB). Además, el reparto estático da lo mismo a un `i5-12400F` que a un `i7-13700H`, de modo que el más rápido espera (`T_IDLE`).
- **1 PC con `2r×3h`:** sin red, pero dos procesos compiten por el mismo ancho de banda DDR5 y por los mismos núcleos, y es más lento que `1r×6h` (`xlarge` isotrópico: 515 s vs 278 s).
- **Conclusión:** en esta red, el mejor MPI es el de 1 PC con `1r×6h`. La arquitectura es correcta (19/19), pero la ventaja multinodo solo aparecería con una red mucho más rápida (como los 4 nodos del laboratorio) o con un problema donde $T_{PROC} \gg T_{COM}$.

> Nota metodológica: `T_COM` no se midió por separado; se infiere por diferencia en `rad` entre 1 y 2 PCs.

### 3.5 Iteración 4: `4_GPU_Cpp` (NVIDIA RTX 5060)

- **GPU (CUDA + `cublasDgemm` FP64):** `view` y el motor matricial de `rad`, dentro de los 8 GB de VRAM.
- **CPU (OpenMP, 12 h):** `thermal`, para no mover datos por PCIe ~8.761 veces.

| Cielo | `base` | `medium` | `large` | `xlarge` |
| :--- | :--- | :--- | :--- | :--- |
| `isotropic` | 2.459 \| 1.073 / 1.289 / 0.097 | 9.069 \| 2.768 / 4.748 / 1.554 | 47.632 \| 9.665 / 26.771 / 11.196 | 282.979 \| 40.647 / 156.828 / 85.504 |
| `anisotropic` | 4.030 \| 1.044 / 2.889 / 0.098 | 12.959 \| 2.749 / 8.672 / 1.538 | 59.179 \| 10.068 / 38.003 / 11.107 | 318.466 \| 41.806 / 190.537 / 86.123 |

**Por qué `rad` en GPU gana a OpenMP 12 h en `xlarge` (`156.83 s` vs `160.84 s`) pero el total queda ~17–18 s por detrás (`283.0 s` vs `265.3 s` isotrópico):**
1. **FP64 recortado 1:64** en GPUs gaming: la RTX 5060 es muy rápida en FP32, pero aquí hace falta `double` para pasar los 19 checks.
2. **Peaje PCIe y compilación JIT:** matrices de >1 GB entre RAM y VRAM, y JIT del PTX en la primera repetición (`294.6 s` en rep 1 vs `273.5 s` en rep 2; ver boxplots). El binario incluye `sm_89` (RTX 4060) y PTX que el driver compila para `sm_120` (Blackwell, RTX 5060).
3. **Compilador anfitrión:** `nvcc` en Windows obliga a compilar la parte CPU (`thermal`) con `cl.exe` (MSVC, OpenMP 2.0), más lento que `g++ -O3 -march=native` + `libgomp` de `2_OpenMP_Cpp`.

---

## 4. Análisis de rendimiento (Tema 4: evaluación del rendimiento)

Las figuras están en `benchmarks/plots/` y las genera `python benchmarks\scripts\generate_plots.py` a partir de `benchmarks/results/summary_benchmarks.csv` y `raw_benchmarks.csv`.

### 4.1 Descomposición del tiempo: $T = T_{PROC} + T_{COM} + T_{IDLE}$

Comparativa de las 6 configuraciones (Python, C++ 1h, OMP 12h, GPU+12h, MPI 1 PC `2r×3h`, MPI 2 PCs `2r×6h`) por fase:

![Desglose de fases, cielo isotrópico](benchmarks/plots/07_desglose_fases_isotropic.png)
![Desglose de fases, cielo anisotrópico](benchmarks/plots/07_desglose_fases_anisotropic.png)

Lectura: en CPU/GPU el tiempo es casi todo $T_{PROC}$ (`rad` domina, y `thermal` en `large/xlarge`). En 2 PCs aparece un bloque enorme dentro de `rad` que es $T_{COM}$ (más $T_{IDLE}$ por la heterogeneidad), con el modelo $T_{COM} = \text{latencia} + L \cdot T_{TR}$: la latencia fija explica el salto en `base` (~+22 s) y el volumen $L$ explica el crecimiento hasta `xlarge`.

![Ganancia de lenguaje y paralelismo](benchmarks/plots/01_language_gain_bar.png)
![Desglose por submodelo](benchmarks/plots/05_model_breakdown_stacked.png)
![OpenMP vs GPU](benchmarks/plots/06_gpu_vs_openmp.png)

### 4.2 Speedup absoluto, algorítmico e ideal

- **Algorítmico:** $S_N = T_{C++1}/T_N$ (la regla de la rúbrica: el numerador es siempre C++ de 1 hilo).
- **Absoluto:** $S_N = T_{Py}/T_N$ frente a Python (mezcla ganancia de lenguaje y paralelismo; no debe confundirse con el speedup paralelo).
- **Ideal:** $S_N = N$.

![Speedup absoluto y algorítmico](benchmarks/plots/08_speedup_absoluto_algoritmico.png)

El speedup es claramente **sublineal** (≈1,75–2,5× a 12 hilos). Los valores ligeramente superiores a 1 con 1 hilo en OpenMP (p. ej. `1.08×` en `base`) vienen de optimizaciones de localidad de `view`, no de paralelismo. Frente a Python el speedup absoluto es pequeño porque OpenBLAS ya paraleliza `rad`.

![Escalabilidad por tamaño](benchmarks/plots/03_gustafson_size_scaling.png)
![Escalabilidad fuerte](benchmarks/plots/02_amdahl_strong_scaling.png)

### 4.3 Eficiencia $E_N = S_N/N = T_1/(N \cdot T_N)$

![Eficiencia OpenMP y MPI](benchmarks/plots/09_eficiencia.png)

La eficiencia de OpenMP cae rápido (≈0,15–0,20 a 12 hilos): hay una parte serie grande y la memoria se satura. En MPI, pasar de 1 a 2 ranks tiene eficiencia **muy por debajo de 1** en ambos escenarios (1 PC por contención de memoria; 2 PCs por comunicación).

### 4.4 Paralelabilidad $P = TP_1/TP_N$

![Paralelabilidad OpenMP y MPI](benchmarks/plots/10_paralelabilidad.png)

Se mide frente a la propia ejecución con 1 unidad (`OpenMP 1h vs Nh`, `MPI 1r vs 2r`, usando el tiempo total como $TP$). En OpenMP crece de forma sostenida pero lejos de $N$; en MPI es **menor que 1**: con 2 ranks se tarda más, no menos.

### 4.5 Ley de Amdahl: $S_N \le \dfrac{1}{S + P/N}$

![Curvas de Amdahl](benchmarks/plots/11_amdahl_curvas.png)

Fracción serie estimada $S$ (ajustada con el speedup a 12 hilos frente a OpenMP 1 h) y cota asintótica $1/S$:

| Cielo | Tamaño | Speedup 12 h | $S$ (`f_serie`) |
| :--- | :--- | ---: | ---: |
| `isotropic` | `base` / `medium` / `large` / `xlarge` | 1.75× / 1.99× / 2.24× / 2.08× | 0.535 / 0.454 / 0.377 / 0.411 |
| `anisotropic` | `base` / `medium` / `large` / `xlarge` | 1.87× / 2.18× / 2.45× / 2.31× | 0.486 / 0.401 / 0.338 / 0.358 |

Al crecer el problema (`base` → `large`) **$S$ baja** (≈0,53 → ≈0,38): el trabajo paralelo crece más que el serie (efecto Gustafson) y se amortizan mejor la sincronización y el reparto. En `xlarge` $S$ sube un poco por la saturación de memoria. La parte serie incluye `view`, el bucle temporal de `thermal` y el reparto de datos.

### 4.6 Dispersión entre repeticiones

![Boxplots](benchmarks/plots/04_boxplots_dispersion.png)

Las cajas en CPU son muy estrechas (décimas de segundo). La GPU muestra más dispersión en `large/xlarge` (p. ej. 273–295 s en `xlarge` isotrópico) por el JIT de la primera repetición y el bus PCIe. Las filas de MPI se incorporaron como medias (no tenemos las repeticiones sueltas), por lo que no aparecen en este gráfico.

### 4.7 Granularidad, latencia y balanceo

- **Granularidad:** el umbral `N = 512` en `thermal` y el rediseño de MPI (una sincronización en lugar de ~100.000) responden a la misma regla: la sincronización fina solo compensa si hay mucho trabajo entre barreras.
- **Latencia vs volumen:** la VPN penaliza primero por latencia (`base`) y luego por volumen (`xlarge`).
- **Balanceo estático vs dinámico:** con nodos heterogéneos (12 vs 20 hilos, i5 vs i7) el reparto estático deja esperando al más rápido; un reparto dinámico o ponderado por potencia sería la mejora natural (trabajo futuro).

---

## 5. Guía manual de compilación y validación (`19/19 checks`)

Comandos para `cmd` de Windows, desde la raíz del repo. Se han contrastado con los `Makefile`, `practice/run_practice.py` (`--sky-model`, `--problem-size`, `--report`) y `practice/student/DOCUMENTACION.md`; **no se han ejecutado en esta sesión**.

### 5.1 Requisitos (verificación rápida)
```cmd
where python
where mpiexec
mingw32-make --version
nvcc --version
```

### 5.2 `0_Secuencial_Python`
No se compila. La referencia se ejecuta con los adaptadores de `practice/student/0_Secuencial_Python/`; los tiempos de este documento proceden de `benchmarks\scripts\run_benchmarks_local.py`. *(El selector `HIPATIA_IMPL` solo cubre las carpetas con librería nativa; no he verificado un comando manual de `run_practice` para Python.)*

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

### 5.5 `3_MPI_Cpp` (requiere MS-MPI Runtime + SDK)
```cmd
cd practice\student\3_MPI_Cpp
mingw32-make clean && mingw32-make
cd ..\..\..
set HIPATIA_IMPL=3_MPI_Cpp
```
**1 PC (`Torre`):**
```cmd
set OMP_NUM_THREADS=6
mpiexec -n 1 python -m practice.run_practice --sky-model isotropic --problem-size base
set OMP_NUM_THREADS=3
mpiexec -n 2 python -m practice.run_practice --sky-model anisotropic --problem-size base
```
**2 PCs (`Torre + Portátil`, Tailscale):** el repo debe estar en la misma ruta en ambos nodos, con `3_MPI_Cpp` compilado, MS-MPI instalado y `smpd` activo. El camino verificado en el repo es el benchmark:
```cmd
python benchmarks\scripts\run_benchmarks_mpi.py --hosts "100.116.96.21:1,100.115.113.64:1" --mpi-ranks 2 --omp-threads 6 --sizes base --sky-models isotropic anisotropic --reps 3
```
(Si la ruta del repo o de Python difiere en el portátil: `--remote-repo-root` y `--remote-python`.) Para validar a mano en 2 PCs se puede usar `mpiexec -hosts 2 100.116.96.21 1 100.115.113.64 1 -env HIPATIA_IMPL 3_MPI_Cpp -env OMP_NUM_THREADS 6 python -m practice.run_practice ...`, sintaxis estándar de MS-MPI que no hemos probado aquí.

### 5.6 `4_GPU_Cpp` (CUDA + Visual Studio Build Tools)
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
(La ruta de `vcvars64.bat` depende de la edición de Visual Studio instalada. El `Makefile` detecta `nvcc` y, si no está, compila un fallback CPU con `USE_CUDA=0`.)

### 5.7 Benchmarks y gráficas
```cmd
python benchmarks\scripts\run_benchmarks_local.py
python benchmarks\scripts\run_benchmarks_gpu.py
python benchmarks\scripts\generate_plots.py
```

---

## 6. Conclusiones finales

1. **Cada arquitectura gana en su terreno.** OpenMP en un PC da el mejor total en `xlarge` (`265.3 s` isotrópico); la GPU gana en `rad` pero pierde en el total; MPI en 1 PC con `1r×6h` queda muy cerca (`278.3 s`); MPI en 2 PCs no compensa en esta red.
2. **Precisión vs. velocidad.** `float32` rompía el balance energético. Se eligió FP64 y 19/19 checks: una versión rápida pero físicamente incorrecta no sirve, y eso explica por qué la GPU gaming (FP64 1:64) no brilla.
3. **El ancho de banda de memoria manda más que los GHz.** En producto de matrices densas de >1 GB, pasar de 8 a 12 hilos casi no aporta, y `2r×3h` en un PC es peor que `1r×6h` por competir por la RAM.
4. **La comunicación lo decide en distribuido.** Con $T_{COM} = \text{latencia} + L \cdot T_{TR}$, mover matrices FP64 por VPN cuesta más que el cómputo que se ahorra; el rediseño (de ~100.000 sincronizaciones a una) fue imprescindible, pero no suficiente.
5. **Arquitectura modular.** Cada implementación comparte contrato y validador (19/19), lo que permitió medir y comparar las 5 con el mismo script de gráficas. Siguientes pasos naturales: reparto ponderado por potencia de nodo, solapar comunicación y cómputo, y probar en el clúster de 4 nodos con red de baja latencia.
