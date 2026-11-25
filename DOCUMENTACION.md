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
- **ZONA DE TRABAJO (Estudiante)**:
  - `practice/student/` (`execution.py`, `geometry_model.py`, `radiation_model.py`, `thermal_model.py`).
  - Carpetas añadidas: `cpp/` (`include/`, `src/`, `CMakeLists.txt`, `Makefile`).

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

### 2.4. Resultados de Validación (19/19 checks OK)
Tanto en modo `isotropic` como en modo `anisotropic-perez`, el validador oficial certifica:
- **Geometría (3/3)**: `view_factors`, `transmissivity`, `details` (error máx: $1.0 \times 10^{-4}$).
- **Radiación (6/6)**: `global_irradiance`, `components`, `metrics`, `global_sum`, `energy_balance`, `energy_consistency` (error máx: $< 4.8 \times 10^{-3}$).
- **Térmico (10/10)**: `surface_temperature_indoor/outdoor`, `surface_heat_flux_indoor/outdoor`, `radiant_heat_flux`, `long_radiant_heat_flux`, `radiosity`, `number_iterations`, `convergence_indoor/outdoor` (error máx: orden de $10^{-12}$ a $10^{-13}$).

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

## 4. Bloque 3: Orquestación Distribuida y Concurrente con MPI + OpenMP (2,00 pts)

### 4.1. Concurrencia de ramas ya implementada (ThreadPoolExecutor)
El solapamiento asíncrono de Rama1 y Rama2 está implementado en `execution.py` (ver §3.4). Este constituye el **precursor directo del bloque MPI**: la descomposición funcional entre ramas ya está lista.

### 4.2. Plan MPI (en PCs del aula con `mpiexec`)
- **Esquema**: Proceso MPI 0 ejecuta Rama1 (View→Rad), Proceso MPI 1 ejecuta Rama2 (Thermal) simultáneamente.
- **Comunicación**: MPI 0 no necesita datos de MPI 1 hasta la validación; ambos resultados se reúnen en el proceso 0 con `MPI_Gather` / `mpi4py`.
- **Prevención de sobresuscripción**: Cada proceso MPI usa `OMP_NUM_THREADS = N_cores / 2` para no saturar el socket.
- **Librería**: `mpi4py` (ya disponible en PCs del aula), Launcher `mpiexec -n 2 python -m practice.run_practice`.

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

## 7. Preguntas Clave para la Defensa Presencial (Semana 15)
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
