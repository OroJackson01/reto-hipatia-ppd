# Rúbrica Evaluación: Reto Hipatia (PPD 2026/2027)
**Coordinador:** Juan Carlos de la Torre Macías

## 0. Topología Clúster (Págs. 1 y 12)
| Nodo | Memoria | Procesos MPI | Hardware/Nodo |
| :--- | :--- | :--- | :--- |
| Nodo 1..4 | Distribuida | P1..P8 | CPU Híbrida (6 P-cores/12T + 8 E-cores = 20T) + GPU RTX 3050 |

## 1. Ponderación y Calificación Final (CF)
- **Fórmula CF:** $CF = 0.1 \cdot CAC + 0.1 \cdot CEP + 0.2 \cdot CRP + 0.6 \cdot CEX$ (Mínimo $5.0/10$ en cada parte).

| Bloque | Criterio | Peso | Máx | Mínimo Exigible | Temas |
| :--- | :--- | :--- | :--- | :--- | :--- |
| B1 | Portabilidad C/C++, memoria dinámica (`--problem-size`), validación ($19/19$) | 25% | 2.50 | $\ge 1.25$ (Oblig.) | 2, 3, 5 |
| B2 | Paralelización intra-modelo CPU (OpenMP) y escalado por tamaño | 25% | 2.50 | $\ge 1.25$ (Oblig.) | 3, 4, 6 |
| B3 | Orquestación concurrente/distribuida de ramas (MPI + OpenMP) | 20% | 2.00 | $\ge 1.00$ (Oblig.) | 3, 4, 7 |
| B4 | Exploración GPU (`omp target` / CUDA) y ejecución híbrida según escala | 15% | 1.50 | Sin mínimo | 2, 4 |
| B5 | Memoria ingeniería, metodología bidimensional (Amdahl/Gustafson) e IA | 15% | 1.50 | Memoria oblig. | 4, Sem. IA |
| **TOTAL** | **Calificación Global Reto Práctico (CRP - 20% asignatura)** | **100%** | **10.0** | **$\ge 5.00$** | **Global** |

## 2. Requisitos Indispensables (Cumplimiento Simultáneo)
1. **Nota Global:** $CRP \ge 5.00/10.00$.
2. **Mínimos por Bloque:** $B1 \ge 1.25$, $B2 \ge 1.25$, $B3 \ge 1.00$.
3. **Memoria Técnica:** Formal, rigurosa, justificando B1..B5 (no se admite solo código).
4. **Validación y Escalado:** $19/19$ checks en `isotropic` y `anisotropic` para `base..xlarge` con memoria dinámica (sin hardcoding).
- **Penalización Acta:** Incumplir cualquiera limita la nota a $CRP = \min(4.0, \text{suma})$.

## 3. Criterios Detallados por Bloque

### Bloque 1: Portabilidad C/C++ y Validación (2.50 pts | Mín: 1.25)
| Nivel | Pts | Criterios |
| :--- | :--- | :--- |
| Sobresaliente | 2.00-2.50 | Traslada 3 modelos (View, Rad iso/aniso, Thermal) a C/C++ con estructuras planas contiguas (row-major) dinámicas por $(N, P, T, N_{th})$ para `base..xlarge` sin recompilar. Contrato sin memory leaks, $19/19$ checks, incluye `Makefile`/`CMakeLists.txt`. |
| Notable | 1.50-1.90 | Traslada $\ge 2$ modelos completos (o núcleos de los 3) a C/C++ con memoria dinámica, $19/19$ checks en todos los modos/escalas, con copias intermedias Python-C++ evitables. |
| Aprobado | 1.25-1.40 | Traslada parcialmente cálculos intensivos a C/C++, conserva control en Python, dimensionamiento dinámico, mantiene contrato y validación. |
| Insuficiente | $<1.25$ | Falla validador, dimensiones estáticas hardcoded (`1416`, `2282`, `61`), modifica `practice/infrastructure/` o no compila. |

### Bloque 2: Paralelización CPU con OpenMP (2.50 pts | Mín: 1.25)
| Nivel | Pts | Criterios |
| :--- | :--- | :--- |
| Sobresaliente | 2.00-2.50 | Paraleliza `obstacles_precalculation` $O(N^2)$ y `ray_tracing` $O(N \cdot P)$ en View justificando `schedule(dynamic/guided vs static)` por asimetría geométrica (`shared_wall`) y CPU híbrida ($6P+8E$). Paraleliza Rad (directa, difusa Perez y factorización única $O(N^3)$ del sistema reflejado para $8760\text{ h}$). Demuestra punto de cruce en Thermal: penalización por sincronización horaria en $N_{th}=61$ (`base`) vs aceleración en $N_{th}=305..3050$ (`medium..xlarge`). |
| Notable | 1.50-1.90 | Paraleliza con `#pragma omp parallel for` y `reduction` bucles principales de View y Rad en todos los tamaños sin race conditions; no optimiza conjuntamente `schedule`, umbral en Thermal o matriz reflejada. |
| Aprobado | 1.25-1.40 | Directivas OpenMP básicas en bucles evidentes con aceleración medible al escalar tamaño y $19/19$ checks. |
| Insuficiente | $<1.25$ | Race conditions, false sharing severo, o sustituye OpenMP por otras librerías (STL concurrencia solo ampliación). |

### Bloque 3: Orquestación MPI + OpenMP (2.00 pts | Mín: 1.00)
| Nivel | Pts | Criterios |
| :--- | :--- | :--- |
| Sobresaliente | 1.60-2.00 | Solapa en `execute_models` Rama 1 (`View -> Rad`) y Rama 2 (`Thermal`) con MPI (inter-proceso/nodo) + OpenMP (intra-nodo), y/o reparte bloques de celdas entre 4 nodos. Analiza evolución de Camino Crítico, coste red $T_{COM}$ (matrices $1416\times 8760$ a $11328\times 8760$) y reparto óptimo según `--sky-model` y `--problem-size`, evitando sobresuscripción. |
| Notable | 1.20-1.50 | Ejecuta ambas ramas concurrente/distribuida con MPI+OpenMP evitando sobresuscripción mediante reparto estático razonable; evalúa tamaños sin reajuste dinámico. |
| Aprobado | 1.00-1.10 | Solapa ramas o distribuye datos con MPI funcionando en distintos tamaños, pero incurre en sobresuscripción (máximo hilos en ambas ramas en mismo nodo). |
| Insuficiente | $<1.00$ | Ejecución secuencial en `execute_models` o usa `multiprocessing`/`threading` de Python. |

### Bloque 4: Exploración GPU y Ejecución Híbrida (1.50 pts)
| Nivel | Pts | Criterios |
| :--- | :--- | :--- |
| Sobresaliente | 1.20-1.50 | Identifica kernels alta intensidad (`ray_tracing` $N\times P$, Perez $P\times T$, producto matricial $N\times P\times T$) y descarga a GPU (`#pragma omp target` y/o CUDA). Mide por separado transferencia PCIe (`Host <-> Device`) y tiempo neto kernel con sincronización explícita. Analiza impacto `--problem-size` en RTX 3050: amortización PCIe en View/Rad (FP32) vs límite secuencial y recorte $1:64$ FP64 (`double`) en Thermal. |
| Notable | 0.90-1.10 | Implementa $\ge 1$ núcleo relevante en GPU y compara escalabilidad vs CPU multihilo al variar tamaño, sin separar PCIe de kernel. |
| Aprobado | 0.75-0.85 | Estudio justificado de viabilidad GPU según tamaño + prueba funcional básica o comparativa híbrida documentada. |
| Insuficiente | $<0.75$ | Omite análisis GPU o reporta tiempos asíncronos sin sincronizar dispositivo. |

### Bloque 5: Memoria Técnica, Métricas y Agentes IA (1.50 pts | Oblig.)
| Nivel | Pts | Criterios |
| :--- | :--- | :--- |
| Sobresaliente | 1.20-1.50 | Memoria ingenieril justificando B1..B5. Estudio bidimensional: Escalabilidad Fuerte (Amdahl: $1..20$ hilos P+E y $1..4$ nodos MPI) $\times$ Escalabilidad Tamaño (Gustafson: `base..xlarge`) con warm-up, repeticiones y boxplots. Distingue ganancia lenguaje (`Python->C++`) de Speedup ($S_N$), Eficiencia ($E_N$) y Paralelibilidad ($P$). Documenta arquitectura Agentes IA (LLMs, orquestación, roles, prompts, skills, tokens). |
| Notable | 0.90-1.10 | Memoria bien estructurada (B1..B5), curvas $S_N, E_N, P$ por hilos y tamaño, documenta IA; omite boxplots o desglose $T_{COM}$. |
| Aprobado | 0.75-0.85 | Memoria correcta explicando B1..B5, tiempos en $\ge 2$ tamaños y descripción uso IA. |
| Insuficiente | $<0.75$ | No entrega memoria, nivel impropio de $4^\circ$, mide solo `base`, sin repeticiones, confunde speedup lenguaje/paralelo o omite IA. |

## 4. Checklist Errores Críticos
- **B1:** Hardcodear `1416`, `2282`, `61`; memory leaks en C/C++; tocar `practice/infrastructure/`.
- **B2-B4:** Race conditions al acumular matrices compartidas; sobresuscribir CPU (20 hilos Rama 1 + 20 hilos Rama 2 en 1 nodo); medir GPU sin `cudaDeviceSynchronize()`.
- **B5:** Falso Speedup superlineal ($T_{\text{Python}} / T_{\text{C++\_20T}}$; el numerador de $S_N$ siempre es $T_{\text{C++\_1T}}$); medir solo `base` ($<1\text{ s}$); entregar código sin memoria justificativa.

## 5. Tiempos Referencia Laboratorio (`anisotropic`: View + Rad + Thermal)
*Hardware/nodo: 6 P-cores/12T + 8 E-cores (20T) + RTX 3050.*

| `--problem-size` | Python Sec (1T) | C++ Sec (1 P-core) | 1 Nodo OMP (20T) | 1 Nodo Híb (CPU+GPU) | 4 Nodos MPI+OMP (80T) | 4 Nodos Híb (4 GPU) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `base` ($N=1416, N_{th}=61$) | ~33.0 s | ~0.93 s | ~0.22 s | ~0.18 s | ~0.15 s (latencia red) | ~0.13 s |
| `medium` ($N=2832, N_{th}=305$) | ~135 s | ~3.85 s | ~0.53 s | ~0.41 s | ~0.26 s (cruce MPI) | ~0.20 s |
| `large` ($N=5664, N_{th}=1220$) | ~600 s | ~16.60 s | ~1.85 s | ~1.35 s | ~0.68 s ($S=2.7\times$ vs 1N) | ~0.48 s |
| `xlarge` ($N=11328, N_{th}=3050$) | ~2400 s | ~68.50 s | ~6.95 s | ~4.30 s | ~2.20 s ($S_{tot}\approx 31\times$) | ~1.35 s ($S_{tot}\approx 50\times$) |

**Conclusiones esperadas:** En `base` domina sincronización Thermal ($N_{th}=61$) y latencia MPI. Al escalar a `medium..xlarge` domina fracción paralela (Gustafson): Thermal escala en CPU, RTX 3050 amortiza PCIe en View+Rad, y 4 nodos logran alta eficiencia.

## 6. Preguntas Clave Defensa (Semana 15)
1. **Dependencia temporal Thermal:** No se paraleliza bucle $8761\text{ h}$ por dependencia de $100\text{ h}$ previas en `surface_balance.convolution` y predictores de temperatura.
2. **Punto cruce espacial Thermal:** Empeora en `base` ($N_{th}=61$) y acelera en `large/xlarge` ($N_{th}=1220..3050$) porque hay ~15.000 barreras/año; requiere $N_{th}$ grande para cumplir $T_{PROC} \gg T_{SYNC}$.
3. **Asimetría RTX 3050:** Brilla en View/Rad (masivamente paralelos, FP32 ~9 TFLOPS) pero no en Thermal (miles de pasos secuenciales pequeños + requiere FP64, recortado $1:64$ en GeForce).
4. **Planificación CPU híbrida ($6P+8E$):** `schedule(dynamic/guided)` supera a `static` en `ray_tracing` al equilibrar celdas `shared_wall` vacías, ventana angular variable y distinta velocidad P-cores vs E-cores.
5. **Factorización única `reflected_irradiance`:** La matriz $(I - \text{diag}(\rho)\cdot VF)$ de $N\times N$ depende solo de geometría (no tiempo); se factoriza/invierte una vez $O(N^3)$ para las $8760\text{ h}$.
6. **Amdahl vs Gustafson:** Explicar en gráficas propias evolución de $E_N$ fijando tamaño y subiendo hilos (Amdahl) vs fijando 4 nodos y escalando `base..xlarge` (Gustafson).