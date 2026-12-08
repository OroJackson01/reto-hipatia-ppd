# Conclusiones y guía de proyecto — Reto Hipatia (PPD 2026/2027)

> Documento pensado para leerse junto al profesor. Primero el estado real, luego el recorrido paso a paso, y al final cómo reproducirlo todo.

---

## 1. Mapa de situación: ¿Qué está hecho y qué queda pendiente?

| Estado | Versión | Qué es | Situación |
| :---: | :--- | :--- | :--- |
| 🟢 | `0_Secuencial_Python` | Referencia base (oráculo) | Completado y medido (`base`→`xlarge`, cielo isótropo y anisótropo) |
| 🟢 | `1_Secuencial_Cpp` | Traducción y precisión FP64 | Completado, validado (19/19 checks) y medido |
| 🟢 | `2_OpenMP_Cpp` | Paralelismo CPU, memoria compartida | Completado, validado (19/19) y medido (1 a 12 hilos + curvas de Amdahl) |
| 🟢 | `4_GPU_Cpp` | Híbrido CUDA + OpenMP | Completado, validado (19/19) y medido en NVIDIA RTX 5060 (8 GB VRAM) |
| 🟡 | `3_MPI_Cpp` | Memoria distribuida, 2 PCs por Tailscale | Arquitectura rediseñada y optimizada para red (solo horas diurnas y sin matrices redundantes), validada en local con 2 procesos (19/19, isotropic y nisotropic). **Pendiente únicamente** la medición definitiva entre los dos PCs |

---

## 2. Punto de partida: entendiendo el problema (`0_Secuencial_Python`)

El simulador calcula, para un distrito urbano, el comportamiento energético de sus superficies durante un año completo (8.761 horas). Tiene tres bloques:

1. **Geométrico / Visión (`view`)**: trazado de rayos para saber qué porcentaje de cielo y de otros edificios ve cada celda urbana. El resultado es una matriz densa $VF$.
2. **Radiación (`rad`)**: rebotes de luz entre fachadas mediante producto de matrices ($M = VF \cdot A^{-1}$) y propagación hora a hora durante las 8.761 horas. Es el bloque más pesado, sobre todo en cielo anisótropo.
3. **Térmico (`thermal`)**: resolución iterativa hora a hora (punto fijo) de temperaturas interior/exterior y flujos de calor de cada superficie. Cada hora depende de las anteriores, así que no se puede paralelizar en el tiempo.

**¿Por qué no se toca `0_Secuencial_Python`?** Es nuestro oráculo: todas las demás versiones deben dar resultados físicos idénticos (los 19 checks). Si lo modificáramos, perderíamos la referencia.

**¿Por qué NumPy ya es rápido en `isotropic xlarge`?** Por debajo usa **OpenBLAS**, que paraleliza implícitamente las operaciones matriciales. Por eso "Python" no es realmente un baseline de 1 hilo en `rad`.

### Tiempos medios — Python (`total` | `view / rad / thermal`)

| Cielo | `base` | `medium` | `large` | `xlarge` |
| :--- | :--- | :--- | :--- | :--- |
| `isotropic` | 4.674 s \| 1.368 / 1.870 / 1.437 | 12.149 s \| 4.190 / 6.023 / 1.937 | 39.514 s \| 15.050 / 20.429 / 4.035 | 155.118 s \| 60.434 / 80.982 / 13.703 |
| `anisotropic` | 7.420 s \| 1.359 / 4.661 / 1.400 | 21.492 s \| 4.194 / 15.346 / 1.952 | 73.239 s \| 15.435 / 53.768 / 4.036 | 298.251 s \| 62.070 / 222.112 / 14.069 |

---

## 3. Paso 1: salto a C++ secuencial (`1_Secuencial_Cpp`)

**Qué cambiamos:**
- Arrays **contiguos 1D** (row-major) en lugar de estructuras anidadas.
- **Inversión de bucles** para recorrer la memoria en orden y aprovechar la caché.
- **Cero reservas de memoria dentro de los bucles horarios**.
- Compilación agresiva: `-O3 -march=native`.

**Aprendizaje clave: precisión numérica (`double` FP64 vs `float32`).** Al principio usamos `float32`, pero en `large` y `xlarge` los redondeos acumulados rompían el balance energético (`radiation.energy_balance`). Pasar las acumulaciones matriciales a `double` permitió superar **19/19 checks** en todos los tamaños.

### Tiempos medios — C++ secuencial (`total` | `view / rad / thermal`)

| Cielo | `base` | `medium` | `large` | `xlarge` |
| :--- | :--- | :--- | :--- | :--- |
| `isotropic` | 4.435 s \| 1.378 / 3.016 / 0.042 | 17.307 s \| 4.179 / 12.337 / 0.791 | 98.521 s \| 15.145 / 59.613 / 23.763 | 563.133 s \| 59.440 / 320.125 / 183.567 |
| `anisotropic` | 7.170 s \| 1.357 / 5.772 / 0.041 | 26.602 s \| 4.183 / 21.635 / 0.783 | 131.851 s \| 15.350 / 92.729 / 23.772 | 705.972 s \| 61.573 / 460.606 / 183.792 |

Observa que C++ secuencial **no** supera a NumPy/OpenBLAS en `rad` (que ya era multihilo implícito). Su valor es ser la base correcta para paralelizar de forma explícita.

---

## 4. Paso 2: paralelismo en un PC con OpenMP (`2_OpenMP_Cpp`)

Lo afinamos en tres iteraciones:

1. **Primer intento — competencia por la CPU.** Lanzar 12 hilos en ramas simultáneas hacía que los hilos pelearan por los ciclos del procesador y degradaba el rendimiento (sobresuscripción).
2. **Segundo intento — `thermal` secuencial.** Como `thermal` siempre espera a `view + rad`, lo dejamos secuencial y volcamos los 12 hilos en `rad`. Fue bien en `base` y `medium`, pero en `large` y `xlarge` el `thermal` secuencial (`23.8 s` y `183.6 s`) frenaba todo el programa.
3. **Solución final — umbral inteligente (`N = 512`).** Con menos de 512 celdas térmicas (`base`, `medium`) `thermal` va en secuencial, para no pagar el coste de abrir/cerrar hilos en cada iteración. Con 512 o más (`large`, `xlarge`) se activa OpenMP y `thermal` se acelera casi **3×** (`24.42 s` → `8.19 s`).

### Tiempos medios totales — OpenMP (datos de `summary_benchmarks.csv`)

| Cielo | Tamaño | 1 hilo | 2 hilos | 4 hilos | 8 hilos | 12 hilos |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `isotropic` | `base` | 4.106 s | 3.285 s | 2.628 s | 2.404 s | 2.351 s |
| | `medium` | 16.219 s | 12.416 s | 9.303 s | 8.290 s | 8.163 s |
| | `large` | 95.302 s | 67.119 s | 48.101 s | 43.120 s | 42.720 s |
| | `xlarge` | 552.161 s | 384.927 s | 292.545 s | 274.979 s | 265.302 s |
| `anisotropic` | `base` | 6.927 s | 5.202 s | 4.164 s | 3.842 s | 3.698 s |
| | `medium` | 25.492 s | 18.300 s | 13.427 s | 12.210 s | 11.650 s |
| | `large` | 128.134 s | 85.978 s | 60.425 s | 54.881 s | 52.390 s |
| | `xlarge` | 693.129 s | 461.240 s | 337.056 s | 311.757 s | 299.948 s |

### Cómo leer las curvas de Amdahl

Speedup del total frente a OpenMP con 1 hilo, y fracción serie estimada (`f_serie`):

| Cielo | Tamaño | 2 h | 4 h | 8 h | 12 h | `f_serie` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `isotropic` | `base` | 1.25× | 1.56× | 1.70× | 1.75× | 0.535 |
| | `medium` | 1.31× | 1.74× | 1.96× | 1.99× | 0.454 |
| | `large` | 1.42× | 1.98× | 2.21× | 2.24× | 0.377 |
| | `xlarge` | 1.44× | 1.90× | 2.02× | 2.08× | 0.411 |
| `anisotropic` | `base` | 1.33× | 1.66× | 1.81× | 1.87× | 0.486 |
| | `medium` | 1.39× | 1.89× | 2.09× | 2.18× | 0.401 |
| | `large` | 1.49× | 2.12× | 2.33× | 2.45× | 0.338 |
| | `xlarge` | 1.50× | 2.06× | 2.22× | 2.31× | 0.358 |

- Speedup a 12 hilos: **≈1.75–1.9×** en `base` y **≈2.1–2.5×** en `large/xlarge`. Es modesto porque el ~35–55 % del tiempo no escala.
- **`view` limita el máximo**: queda en torno a ~35 s fijos en `xlarge` que apenas bajan al añadir hilos (la fracción "casi serie" de Amdahl).
- **De 8 a 12 hilos casi no se gana** (≈1–4 %). No es falta de núcleos: es el **ancho de banda de memoria RAM**, saturado al mover matrices `double` de más de 1 GB. Los hilos extra esperan datos.
- La ganancia sube con el tamaño (`f_serie` baja de ~0.5 a ~0.35): comportamiento tipo Gustafson, los problemas grandes amortizan mejor la sincronización.
- Referencia de rúbrica: el numerador del speedup es siempre C++ 1 hilo (`1_Secuencial_Cpp`); Python→C++ es *ganancia de lenguaje*, no speedup.

---

## 5. Paso 3: memoria distribuida entre dos PCs con MS-MPI (`3_MPI_Cpp`) — enfoque, optimización de red y medición pendiente

Conectamos dos ordenadores (`Torre` y `Portatil`) mediante Tailscale.

**El problema (~80 s muertos).** En la primera versión también distribuíamos `thermal` por MPI. Como `thermal` es iterativo hora a hora, ejecutaba `MPI_Allreduce` y `MPI_Allgatherv` unas **100.000 veces**. Con ~0,8 ms de latencia de VPN, eso son **80 s fijos de espera**, incluso en `base`.

**El rediseño.** Separamos granularidades:
- MPI reparte solo el trabajo pesado de grano grueso (`view` y `rad`), con **una única** sincronización `MPI_Allgatherv` al final.
- Tras `rad`, ambos PCs ya tienen las irradiancias completas en RAM, así que cada uno resuelve `thermal` **en local con OpenMP**, sin enviar paquetes.

**Segundo cuello de botella: `rad` en red.** Con `thermal` ya en local, la prueba con `ranks=2` (11 ms de ping) mostró que `view` (8,55 s en `large`) y `thermal` (8,93 s) ya no sufrían, pero `rad` se disparaba (de 27,8 s a 224,3 s en `large isotropic`, y de 38,3 s a 450,6 s en `large anisotropic`). La causa no eran las barreras (en `rad` ya solo hay una sincronización por matriz, al final), sino el **volumen de datos**: se reunían por la red matrices enormes `N × 8.761` horas, incluidas las horas de noche, que son todo ceros, y matrices que se pueden reconstruir en local.

**Qué hemos cambiado (`rad_kernel.cpp`).**
- **Reparto estático de filas.** Cada rango calcula con OpenMP todas las horas del año para su bloque de filas `[i_start, i_start + local_N)`, y hay **una única llamada `MPI_Allgatherv` al final** de cada función, sin ninguna colectiva dentro del bucle horario.
- **Solo horas diurnas en `reflected_irradiance`.** Se empaquetan y se envían únicamente las columnas con radiación (`T_day`, ~50 % del año); cada PC rellena las horas nocturnas a `0.0f` en local. La acumulación sigue en `double` y solo se convierte a `float` al escribir.
- **Difusa isotrópica sin matrices por red.** La difusa horaria es el producto `vf × d_horiz` de un factor por celda y una serie horaria. Solo se envían los factores de cielo (`2·N` valores `double`) y cada PC reconstruye las matrices `N × T` en local con OpenMP, con las mismas operaciones y, por tanto, el mismo resultado. Es ~100 % menos de tráfico en esta función.
- Con ello el tráfico de `rad` baja bastante más del 60 % respecto a la versión anterior (la reflejada, ~50 %; la difusa, casi todo). **Es una estimación por volumen de datos, aún no medida en red.**

**Lo que no hemos tocado (y por qué).**
- **`view_kernel.cpp`** sigue calculándose en cada PC sin comunicación. `run_view_factors_c` es barato (`N × P` operaciones) y reunir su matriz `N × (N+2)` por red costaría más que recalcularla; el tiempo de `view` está en el trazado de rayos, cuyo reparto exigiría reunir `labels` y `tau` de `N × P`. Queda como posible mejora futura enviando solo los cambios (datos dispersos).
- **`global_irradiance`** no se calcula ni se envía en este kernel (la suma `direct + diffuse + reflected` se hace fuera de él, en local), así que no viaja por MPI.

**Estado actual.** El código está compilado y supera los **19/19 checks en local** con `mpiexec -n 2` en `isotropic` y `anisotropic` (tamaño `base`). **Solo queda lanzar la medición definitiva entre ambos PCs** (`large` y `xlarge`) y añadir sus filas a la tabla comparativa.
---

## 6. Paso 4: aceleración híbrida CPU + GPU (`4_GPU_Cpp`, RTX 5060)

**Reparto del trabajo:**
- **GPU (CUDA + `cuBLAS`)**: factores de visión (`view`) y motor matricial de radiación (`rad`), multiplicando en `double` dentro de los 8 GB de VRAM.
- **CPU (OpenMP, 12 hilos)**: `thermal`, para no copiar datos por PCIe 8.761 veces.

### Tiempos medios — GPU (`threads=12`, `total` | `view / rad / thermal`)

| Cielo | `base` | `medium` | `large` | `xlarge` |
| :--- | :--- | :--- | :--- | :--- |
| `isotropic` | 2.459 s \| 1.073 / 1.289 / 0.097 | 9.069 s \| 2.768 / 4.748 / 1.554 | 47.632 s \| 9.665 / 26.771 / 11.196 | 282.979 s \| 40.647 / 156.828 / 85.504 |
| `anisotropic` | 4.030 s \| 1.044 / 2.889 / 0.098 | 12.959 s \| 2.749 / 8.672 / 1.538 | 59.179 s \| 10.068 / 38.003 / 11.107 | 318.466 s \| 41.806 / 190.537 / 86.123 |

**¿Por qué la GPU gana en `rad` en `xlarge` (`156.83 s` vs `160.84 s` de OpenMP 12 h) pero pierde ~17–18 s en el total?**

1. **FP64 recortado (1:64) en gráficas gaming.** La RTX 5060 es una bestia en `float32`, pero su doble precisión (obligatoria para pasar los 19 checks) está recortada a 1/64.
2. **Peaje de PCIe y compilación JIT.** Mover matrices de >1 GB entre RAM y VRAM, y compilar al vuelo el PTX en la primera repetición (`294.6 s` en rep 1 vs `273.5 s` en rep 2).
3. **Compilador de Windows (`MSVC` vs `GCC`).** `nvcc` obliga a compilar la parte CPU (`thermal`) con `cl.exe`, cuyo OpenMP 2.0 es ~16 s más lento que `g++ -O3 -march=native` de `2_OpenMP_Cpp`.

---

## 7. Gráficas comparativas

Regeneradas con `python benchmarks\scripts\generate_plots.py` (5 figuras en `benchmarks/plots/`).

**Ganancia de lenguaje y paralelismo:** barras logarítmicas (cielo isotrópico) de Python, C++ secuencial, OpenMP (mejor config.) y GPU, con la ganancia sobre Python anotada. Sirve para separar la mejora de lenguaje del speedup paralelo, y muestra que en `xlarge` la GPU y OpenMP quedan en el mismo orden de magnitud.
![Ganancia de lenguaje](../../benchmarks/plots/01_language_gain_bar.png)

**Escalabilidad fuerte (Amdahl):** speedup/eficiencia al subir de 1 a 12 hilos con tamaño fijo. Las curvas se aplanan a partir de 8 hilos (ancho de banda de memoria).
![Amdahl](../../benchmarks/plots/02_amdahl_strong_scaling.png)

**Escalabilidad por tamaño (Gustafson):** cómo evoluciona el comportamiento de `base` a `xlarge`; los tamaños grandes amortizan mejor la sincronización.
![Gustafson](../../benchmarks/plots/03_gustafson_size_scaling.png)

**Dispersión (boxplots, regenerados con las 3 repeticiones de cada config. incluidas Python y GPU):** las cajas son muy estrechas en CPU (desviaciones de décimas de segundo), lo que da confianza a las medias. La GPU muestra más dispersión en `large/xlarge` (p. ej. 273–295 s en `xlarge`), por la compilación JIT de la primera repetición y el bus PCIe.
![Boxplots](../../benchmarks/plots/04_boxplots_dispersion.png)

**Desglose por modelo (`view` / `rad` / `thermal`):** muestra qué bloque domina en cada tamaño y configuración.
![Desglose](../../benchmarks/plots/05_model_breakdown_stacked.png)

**OpenMP vs GPU (desglose):** compara OpenMP 12 h con la RTX 5060 por tamaño y cielo. La GPU gana en `rad` y `view` en `xlarge`, pero `thermal` (en CPU, con `MSVC`) la deja detrás en el total.
![GPU vs OpenMP](../../benchmarks/plots/06_gpu_vs_openmp.png)

> Nota: `summary_benchmarks.csv` y `raw_benchmarks.csv` se han reconstruido con las ejecuciones de `run_benchmarks_local.py` (Python, C++ secuencial, OpenMP) y `run_benchmarks_gpu.py` (GPU). El raw conserva el tiempo total de cada repetición (las columnas por submodelo por repetición quedan vacías; las medias por submodelo están en el summary). `generate_plots.py` ya dibuja la serie `4_GPU_Cpp` (gráficas 1, 4 y 6); `3_MPI_Cpp` se añadirá automáticamente cuando haya filas.

---

## 8. Guía de instalación y compilación (Windows)

### 8.1 Instalar el entorno
```powershell
winget install Python.Python.3.12
winget install Microsoft.msmpi          # runtime
winget install Microsoft.msmpisdk       # SDK (cabeceras y libs)
winget install BrechtSanders.WinLibs.POSIX.UCRT   # MinGW-w64 (g++, mingw32-make)
winget install Nvidia.CUDA              # CUDA Toolkit
winget install Microsoft.VisualStudio.2022.BuildTools   # cl.exe, requerido por nvcc
```
Reinicia la terminal tras instalar para refrescar el `PATH`.

### 8.2 Verificar cada herramienta
```powershell
where python
where mpiexec
mingw32-make --version
nvcc --version
```
Cada comando debe devolver una ruta/versión. Si alguno falla, revisa el `PATH`.

### 8.3 Compilar las 4 librerías
```powershell
cd practice\student
mingw32-make -C 1_Secuencial_Cpp
mingw32-make -C 2_OpenMP_Cpp
mingw32-make -C 3_MPI_Cpp
mingw32-make -C 4_GPU_Cpp     # requiere nvcc + Visual Studio Build Tools
```
> Los nombres de directorio/targets pueden variar: consulta el `Makefile` de cada carpeta. Tras compilar, valida con el validador del reto (19/19 checks) en `isotropic` y `anisotropic` para `base..xlarge`.

---

## 9. Conclusiones globales

1. **Cada arquitectura gana en su terreno.** Python/OpenBLAS es muy competitivo en `rad` por su multihilo implícito; OpenMP gana en CPU con tamaños grandes; la GPU gana en el kernel `rad` de `xlarge`; MPI está pensado para repartir grano grueso y evitar el coste de red.
2. **Precisión física vs velocidad.** `float32` es mucho más rápido en GPU, pero rompía el balance energético. Elegimos FP64 y 19/19 checks: una versión rápida pero físicamente incorrecta no sirve.
3. **El ancho de banda de memoria manda más que los GHz.** En producto de matrices densas de >1 GB, pasar de 8 a 12 hilos no aporta nada: el cuello de botella es mover datos, no calcular.
4. **Granularidad adecuada para cada paralelismo.** El umbral `N = 512` en `thermal` y el rediseño de MPI (una sola sincronización en lugar de ~100.000) enseñan la misma lección: la sincronización fina solo compensa si hay mucho trabajo entre barreras.
5. **Arquitectura modular.** Cada versión comparte contrato y validador, así que añadir las filas de MPI es solo ejecutar la batería entre los dos PCs y volcar los resultados al CSV, sin tocar el código.
