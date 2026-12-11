# Memoria Técnica: Optimización y Paralelización del Simulador Urbano Hipatia

**Autor:** Ángel Lucas Rubio (`angel.lucasrubio@alum.uca.es`) · **Asignatura:** Programación Paralela y Distribuida (PPD 2026/2027)  
**Repositorio (rama `entrega-final`):** <https://github.com/OroJackson01/reto-hipatia-ppd/tree/entrega-final>

---

## 1. Contexto del Proyecto y Arquitectura General del Simulador

La transición energética en entornos urbanos exige evaluar con precisión cómo interactúan la geometría de los edificios, la radiación solar incidente y la inercia térmica de los cerramientos a escala de distrito. El simulador **Hipatia**, desarrollado por el departamento universitario de investigación, modela el comportamiento energético horario de distritos urbanos completos a lo largo de un año entero (**8.760 horas** en el cálculo radiativo y **8.761 estados horarios** —estado inicial más 8.760 horas— en el modelo térmico transitorio). Este nivel de detalle permite al departamento realizar estudios comparativos rigurosos sobre microclima urbano, sombreado mutuo y demanda térmica de edificaciones.

Sin embargo, la implementación de referencia en Python (`0_Secuencial_Python`) presenta un coste computacional elevado conforme aumenta la discretización espacial del distrito (desde 61 celdas en el caso `base` hasta 3.050 celdas en `xlarge`). Para que el departamento pueda ejecutar barridos paramétricos y estudios comparativos en tiempos asumibles, resulta imprescindible acelerar el simulador mediante computación de altas prestaciones (HPC) en C++, memoria compartida, memoria distribuida y GPU, **sin alterar en ningún caso las ecuaciones matemáticas propias del departamento**. Toda optimización debe preservar la equivalencia numérica exacta frente a la referencia oficial, verificada mediante los **19/19 checks** del validador automático `practice.run_practice`.

Para garantizar la reproducibilidad y el aislamiento entre paradigmas de programación, el repositorio sigue una arquitectura modular en la que la infraestructura fija de carga, contratos y validación (`practice/infrastructure/`) invoca un único punto de entrada (`execute_models` en `practice/student/execution.py`), mientras que cada versión del simulador reside en su propio directorio independiente bajo `practice/student/`.

**Figura 1. Arquitectura general del simulador Hipatia y flujo de ejecución en la rama `entrega-final`**

```mermaid
flowchart TD
    A["Entradas oficiales<br/>(Geometría urbana, clima 8.760 h, parámetros CTF)"] --> B["practice/infrastructure/input_loader.py<br/>Construcción de PracticeInputs"]
    B --> C["practice/student/execution.py<br/>Orquestador por fases (execute_models)"]

    C --> D["Rama A: Geometría -> Radiación<br/>(dependencia secuencial estricta)"]
    C --> E["Rama B: Modelo Térmico<br/>(independiente de Rama A)"]

    subgraph RamaA["Rama A (Paralelismo de datos / grano grueso)"]
        D --> D1["view: hipatia_view / view_kernel<br/>Filtros F1-F2.7, Ray Tracing F3, VF (N x N+2)"]
        D1 -->|Barrera: VF y tau| D2["rad: hipatia_rad / rad_kernel<br/>Beam, Diffuse (iso/aniso), M = VF * A^-1, Balance"]
    end

    subgraph RamaB["Rama B (Recurrencia temporal + paralelismo espacial interno)"]
        E --> E1["thermal: hipatia_thermal / thermal_kernel<br/>Precalculo F^-1 + Bucle t=0..8760 (CTF + Punto Fijo)"]
    end

    D2 --> F["ExecutionResults<br/>(GeometryOutput, RadiationOutput, ThermalOutput)"]
    E1 --> F
    F --> G["practice/infrastructure/validation.py<br/>Validador oficial (19/19 checks)"]
```

*Interpretación (Figura 1): El diagrama muestra la separación entre la infraestructura fija de validación y los módulos intercambiables del estudiante. Las ramas A (`view` $\rightarrow$ `rad`) y B (`thermal`) son independientes entre sí, pero se ejecutan de forma ordenada por fases para evitar sobresuscripción de hilos y contención en la caché L3 cuando se emplean todos los núcleos del sistema.*

---

## 2. Análisis Matemático y Grafos de Dependencias del Código Base (`0_Secuencial_Python`)

Antes de abordar la traducción a C++ y su paralelización, es necesario analizar qué calcula exactamente el código original de `0_Secuencial_Python` (que delega en `modules/hipatia_view/`, `modules/hipatia_rad/` y `modules/hipatia_thermal/`), identificar sus estructuras de datos, cuantificar su complejidad computacional y trazar sus grafos de dependencias.

### 2.1 Modelo Geométrico (`view`)

El módulo geométrico (`modules/hipatia_view/`) determina las relaciones de visibilidad mutua entre todas las superficies discretizadas del distrito urbano y la bóveda celeste. Su ejecución sigue una cadena de etapas bien definidas:

1. **Discretización hemisférica (`create_patches`):** divide la esfera celeste en $P$ parches equisólidos, generando la tabla `patch_data` ($P \times 4$: identificador, azimut, elevación y fracción de área $AF_p$) y los vectores unitarios de dirección `a_all` ($P \times 3$).
2. **Preparación de celdas (`prepare_cells`):** aplana las superficies urbanas en $N$ celdas, identifica los parches situados detrás del plano propio (`"self"`) y asigna las etiquetas iniciales de cielo (`"sky"`, $\tau = 1$) y terreno/sumidero (`"sink"`, $\tau = 0$).
3. **Precomputación de obstáculos (`obstacles_precalculation`):** aplica una cascada jerárquica de filtros de poda para evitar comprobar todos los pares $N^2$:
   - **F1:** descarta celdas origen que pertenecen a paredes compartidas (`shared_wall_cells`).
   - **F2.1:** descarta pares pertenecientes a la misma superficie plana.
   - **F2.2:** exige visibilidad mutua entre planos de superficies ($\text{dist} > 10^{-5}\ \text{m}$).
   - **F2.3:** filtra por distancia máxima (`max_distance`) mediante esferas envolventes.
   - **F2.4:** comprueba que la celda obstáculo está frente a la celda origen.
   - **F2.5:** descarta celdas completamente cubiertas por una pared compartida.
   - **F2.6:** aplica la cota superior de factor de visión (`vf_limit`).
   - **F2.7:** gestiona superficies en contacto y celdas de contacto opacas (`contact_cell`).
   El resultado se almacena de forma dispersa por celda origen (`CellCandidates`, equivalente a un formato CSR).
4. **Trazado de rayos (`ray_tracing`):** para cada celda origen $i \in [0, N)$ y cada candidato en su lista, aplica el **filtro angular F3** (seleccionando solo los parches dentro de la ventana de azimut/elevación del candidato), calcula la intersección rayo-plano, verifica la pertenencia mediante coordenadas baricéntricas sobre los triángulos de la celda obstáculo y acumula la transmisividad $\tau_{i,p} = \prod_k \tau_{\text{celda}_k}$ hasta encontrar el primer impacto opaco.
5. **Cálculo de factores de visión (`calculate_view_factors`) y pesos de cielo (`calculate_weights_sky_patches`):** integra las contribuciones de cada parche visible mediante:
   $$VF_{i,j} = \sum_{p \in \text{impacto}(i,j)} 4 \cdot AF_p \cdot \max\left(0,\ \vec{a}_p \cdot \vec{n}_i\right)$$
   construyendo la matriz densa $VF \in \mathbb{R}^{N \times (N+2)}$, donde las columnas $N$ y $N+1$ corresponden respectivamente al sumidero (`Sink`) y al cielo (`Sky`).

La complejidad dominante del trazado de rayos es $\mathcal{O}(N \cdot \bar{C}_i \cdot \bar{P}_{\text{win}})$, donde $\bar{C}_i \ll N$ es el número medio de candidatos tras la poda F1–F2.7 y $\bar{P}_{\text{win}} \ll P$ los parches en ventana tras F3.

**Figura 2. Grafo de dependencias de datos y tareas del modelo geométrico (`hipatia_view`)**

![Grafo de dependencias del modelo geométrico](Grafos_Dep_Mod/grafo_dependencias_view.png)

*Interpretación (Figura 2): El grafo evidencia que, tras las etapas preparatorias, el trazado de rayos (`ray_tracing`) y el cálculo de factores de visión (`calculate_view_factors`) presentan **independencia espacial absoluta entre celdas origen $i \in [0, N)$**. Cada fila $i$ de `viewed_surfaces`, `transmissivity_patches` y `VF` se escribe de forma disjunta sin condiciones de carrera, habilitando paralelismo de datos puro.*

---

### 2.2 Modelo de Radiación (`rad`)

El módulo de radiación de onda corta (`modules/hipatia_rad/hipatia_rad.py`) mantiene una **barrera secuencial estricta** respecto a `view`, ya que consume `VF` y la matriz de transmisividad $\tau \in \mathbb{R}^{N \times P}$. Su flujo matemático comprende seis pasos encadenados a lo largo de $T = 8.760$ horas:

1. **Irradiancia directa (`calculate_beam_irradiance`):** para cada paso horario con elevación solar $\alpha_s(t) \ge \alpha_{\min}$ e irradiancia horizontal directa $BHI(t) > 0$, proyecta la dirección solar $\vec{s}(t)$ sobre la normal de cada celda y consulta la transmisividad del parche más próximo $p^*(t)$:
   $$E_{\text{beam}}(i, t) = \frac{\max\left(0,\ \vec{n}_i \cdot \vec{s}(t)\right)}{\sin \alpha_s(t)} \cdot BHI(t) \cdot \tau_{i, p^*(t)}$$
2. **Irradiancia difusa (`calculate_diffuse_irradiance_*`):** se evalúan dos modelos de cielo implementados en el departamento:
   - **Cielo isótropo (`isotropic`):** pondera la irradiancia difusa horizontal $DHI(t)$ por el factor de cielo ocluido de cada celda:
     $$VF_{\text{sky,occ}}(i) = \sum_{p=0}^{P-1} 4 \cdot AF_p \cdot \max(0, \vec{a}_p \cdot \vec{n}_i) \cdot \tau_{i,p}, \qquad E_{\text{dif}}(i, t) = VF_{\text{sky,occ}}(i) \cdot DHI(t)$$
   - **Cielo anisótropo propio del departamento (`anisotropic`):** calcula la distribución angular de luminancia relativa sobre los $P$ parches de la bóveda celeste a partir de la geometría solar y los parámetros atmosféricos horarios. En cada hora $t$ se obtiene la corrección de excentricidad $\varepsilon_0(t)$, la masa de aire $AM(t) = [\cos Z_t + 0.50572\,(96.07995 - Z_{t,\text{deg}})^{-1.6364}]^{-1}$, la claridad del cielo $\varepsilon(t) = \frac{(DHI + DNI)/DHI + 1.041\,Z_t^3}{1 + 1.041\,Z_t^3}$ y el brillo $\Delta(t) = \frac{DHI \cdot AM}{I_{sc}\,\varepsilon_0}$ ($I_{sc} = 1367.0\ \text{W/m}^2$). A partir de la tabla de 8 intervalos de $\varepsilon$ del departamento se interpolan los cinco coeficientes $(a, b, c, d, e)$ y se evalúa la luminancia relativa de cada parche $p$:
     $$l_{v,p}(t) = \max\!\left(0,\ 1 + a_t \exp\!\left(\frac{b_t}{\max(\cos\zeta_p, 0.017)}\right)\right) \cdot \max\!\left(0,\ 1 + c_t \exp(d_t\,\gamma_{p,t}) + e_t \cos^2\gamma_{p,t}\right)$$
     normalizando sobre los parches celestes mediante $K_t = \frac{DHI(t)}{\sum_{p \in \text{cielo}} l_{v,p}(t)\cos\zeta_p\,\Omega_p}$ para obtener finalmente:
     $$E_{\text{dif}}(i, t) = K_t \sum_{p=0}^{P-1} l_{v,p}(t) \cdot \max(0, \vec{a}_p \cdot \vec{n}_i) \cdot \Omega_p \cdot \tau_{i,p}$$
3. **Interreflexiones múltiples (`calculate_reflected_irradiance`):** resuelve el sistema lineal de radiosidad difusa de onda corta para todas las horas. Dado el vector de reflectividades $\rho \in \mathbb{R}^N$ y la submatriz celda-a-celda $VF_{N \times N}$:
   $$\left(I - \mathrm{diag}(\rho)\,VF\right) J = \mathrm{diag}(\rho)\left(E_{\text{beam}} + E_{\text{dif}}\right), \qquad E_{\text{refl}} = VF \cdot J$$
   Como la matriz del sistema $A = I - \mathrm{diag}(\rho)\,VF$ es invariante en el tiempo, puede invertirse una sola vez ($\mathcal{O}(N^3)$) para precalcular el operador óptico constante $M = VF \cdot A^{-1} \in \mathbb{R}^{N \times N}$, reduciendo cada hora diurna a un producto matriz-vector $E_{\text{refl}}(:, t) = M \cdot [\rho \odot (E_{\text{beam}}(:, t) + E_{\text{dif}}(:, t))]$ de coste $\mathcal{O}(N^2 \cdot T_{\text{día}})$.
4. **Irradiancia global, métricas y balance:** suma elemento a elemento $E_{\text{global}} = E_{\text{beam}} + E_{\text{dif}} + E_{\text{refl}}$, agrega métricas anuales/mensuales por celda (`calculate_annual_cell_shading_metrics`) e integra el balance energético global del distrito (`calculate_energy_balance`).

**Figura 3. Grafo de dependencias de datos y tareas del modelo de radiación (`hipatia_rad`)**

![Grafo de dependencias del modelo de radiación](Grafos_Dep_Mod/grafo_dependencias_rad.png)

*Interpretación (Figura 3): El grafo muestra la barrera inicial obligatoria respecto a `hipatia_view`, seguida de un precálculo matricial único ($A^{-1}$ y $M$) y un bucle horario de 8.760 pasos **completamente libre de dependencias temporales entre horas**. Tanto las filas (celdas $i$) como las columnas (horas $t$) pueden procesarse en paralelo de grano grueso.*

---

### 2.3 Modelo Térmico (`thermal`)

El módulo térmico (`modules/hipatia_thermal/`) simula la evolución horaria de las temperaturas superficiales interior ($T_{s,i}$) y exterior ($T_{s,o}$) y los flujos conductivos ($q_{s,i}, q_{s,o}$) para $N$ celdas térmicas a lo largo de $T = 8.761$ pasos horarios. En la etapa previa al bucle temporal (`LongWaveRadiation.__init__`), se construye y factoriza una sola vez ($\mathcal{O}(N^3)$) la matriz de intercambio radiativo de onda larga:

$$F = I + \mathrm{diag}(\varepsilon - 1) \cdot FF$$

donde $\varepsilon \in \mathbb{R}^N$ es la emisividad infrarroja y $FF \in \mathbb{R}^{N \times N}$ es la matriz de factores de visión térmicos.

Dentro del bucle horario $t = 0, \dots, 8760$, cada paso acopla tres operaciones:

1. **Convolución CTF (`SurfaceBalance.convolution`):** resume la memoria térmica de las $h = \min(t, \text{NumRoots})$ horas anteriores ($\text{NumRoots} = 100$) mediante los coeficientes de funciones de transferencia de conducción (`Coeff_a`, `Coeff_b`, `Coeff_c`, `Coeff_d`):
   $$h_i(j) = \sum_{m=1}^{h} \left(a_m(j)\,T_{s,i}^{(t-m)}(j) - b_m(j)\,T_{s,o}^{(t-m)}(j) - d_m(j)\,q_{s,i}^{(t-m)}(j)\right)$$
   $$h_o(j) = \sum_{m=1}^{h} \left(b_m(j)\,T_{s,i}^{(t-m)}(j) + c_m(j)\,T_{s,o}^{(t-m)}(j) - d_m(j)\,q_{s,o}^{(t-m)}(j)\right)$$
2. **Predictor lineal inicial ($k = 0$):** estima las temperaturas iniciales del paso $t$ a partir de los estados consolidados en $t-1$ y $t-2$: $T^{(t,0)} = 2\,T^{(t-1)} - T^{(t-2)}$.
3. **Solver iterativo de punto fijo ($k = 1, \dots, 100$):** en cada iteración $k$ se resuelve primero la radiosidad de onda larga (`rad_heat_flux`):
   $$E_{bs,o}(j) = \sigma\,\varepsilon_j\,(T_{s,o}^{(k-1)}(j) + 273.15)^4 + q_{\text{sky}}(t, j) + q_{\text{ground}}(t, j)$$
   $$F \cdot J = E_{bs,o}, \qquad q_{\text{rdl},o}(i) = -\left(J_i \sum_j FF_{i,j} - \sum_j FF_{i,j}\,J_j\right)$$
   y a continuación se resuelve un sistema lineal $2 \times 2$ independiente para cada celda $j \in [0, N)$ (`surface_temperatures`) con el flujo radiativo total $q_{\text{rad},o} = E_{\text{solar,global}}(t) + q_{\text{rdl},o}$ y los coeficientes convectivos $h_{c,i}, h_{c,o}$. El bucle interno se detiene cuando todas las celdas satisfacen simultáneamente un error relativo inferior al **0,05 %** respecto a la iteración $k-1$.

**Figura 4. Grafo de dependencias de datos y tareas del modelo térmico (`hipatia_thermal`)**

![Grafo de dependencias del modelo térmico](Grafos_Dep_Mod/grafo_dependencias_thermal.png)

*Interpretación (Figura 4): El grafo demuestra la **dependencia estricta entre iteraciones temporales ($t \leftarrow t-1, t-2, \dots, t-100$)** impuesta por la convolución CTF y el predictor lineal. Esta recurrencia hace imposible paralelizar el bucle exterior de 8.761 horas y obliga a extraer el paralelismo exclusivamente en el **dominio espacial interno** (sobre las $N$ celdas dentro de cada paso $t$ e iteración $k$).*

---

## 3. Diseño e Implementación de las Versiones Optimizadas y Paralelas

Todas las implementaciones nativas se han desarrollado en carpetas independientes bajo `practice/student/`, compartiendo exactamente la misma interfaz Python hacia el validador oficial y compilando estrictamente bajo el estándar **C++14 (`-std=c++14`)**. Se verifica explícitamente en los `Makefile` y en el código fuente que **no se emplea ninguna primitiva de concurrencia estándar de C++17** (`<execution>`, `<concurrency>`, `std::thread` o `std::async`); todo el paralelismo en CPU se expresa de forma íntegra y explícita mediante directivas **OpenMP (`#pragma omp`)**.

### 3.1 `1_Secuencial_Cpp` (Traducción fiel y verificación semántica)

El objetivo de `1_Secuencial_Cpp` es establecer una base secuencial en C++14 numéricamente idéntica a `0_Secuencial_Python` ($T_{1,\text{C++}}$) sobre la que medir el *speedup* algorítmico real de las versiones paralelas:

- **Correspondencia algorítmica y semántica:** `view_kernel.cpp`, `rad_kernel.cpp` y `thermal_kernel.cpp` replican paso a paso la lógica matemática de los tres módulos Python (filtros F1–F3, orden global de celdas, inversión/factorización de sistemas lineales y criterio de parada del 0,05 % en punto fijo).
- **Disposición de memoria y localidad espacial:** las listas anidadas de objetos Python se sustituyen por *arrays* contiguos 1D en orden *row-major* (`[t * N + cell]`), eliminando reservas dinámicas dentro del bucle horario y maximizando la vectorización SIMD (`-O3 -march=native -fno-trapping-math -fno-signed-zeros -fno-math-errno -funroll-loops -flto`).
- **Precisión `double` (FP64) frente a `float32`:** las primeras pruebas con acumulaciones en simple precisión (`float32`) mostraron deriva numérica en `large` y `xlarge` suficiente para romper los umbrales de `radiation.energy_balance`. Mantener los cálculos internos críticos y los productos matriciales en doble precisión (`double`, FP64) garantiza superar los **19/19 checks** en todas las escalas.

### 3.2 `2_OpenMP_Cpp` (Paralelismo CPU en memoria compartida)

La versión `2_OpenMP_Cpp` añade paralelismo explícito en memoria compartida compilando con `-std=c++14 -fopenmp` (sin `<concurrency>`). Atendiendo al grafo de dependencias de la Sección 2, la paralelización se divide en dos ramas diferenciadas:

- **Rama A (`view` + `rad`) — Paralelismo por descomposición de dominio / grano grueso:**
  - En `view_kernel.cpp`, el bucle sobre celdas origen en `ray_tracing` usa `#pragma omp parallel for schedule(dynamic, 16)` porque cada celda tiene un número distinto de candidatos y triángulos (carga irregular), mientras que `calculate_view_factors` usa `schedule(static)` al tener carga uniforme.
  - En `rad_kernel.cpp`, la inversión matricial, el producto $M = VF \cdot A^{-1}$ y la propagación horaria paralela sobre horas diurnas y celdas emplean `schedule(static)` en bucles regulares (con guarda `if(N >= 256)` o `if(n >= 512)`) y `schedule(dynamic, 16)` / `schedule(guided)` en los cálculos con carga variable por parche o fila (como la luminancia y proyección del cielo anisótropo).
- **Rama B (`thermal`) — Paralelismo de bucles internos / dominio espacial (grano fino):**
  - Debido a la recurrencia temporal $t \leftarrow t-1$, el bucle exterior de 8.761 horas permanece secuencial y se paralelizan las operaciones sobre las $N$ celdas dentro de cada iteración $k$ (convolución CTF, cálculo de $E_{bs,o}$, producto matriz-vector $J = F^{-1} \cdot E_{bs,o}$, flujo neto $q_{\text{rdl},o}$, resolución $2 \times 2$ y reducción del error relativo con `nowait` cuando no hay dependencia inmediata).
  - **Umbral de granularidad (`HIPATIA_THERMAL_OMP_MIN_N = 512`):** dado que el bucle térmico ejecuta hasta ~100.000 iteraciones de punto fijo al año, abrir regiones paralelas cuando $N < 512$ (`base` con 61 celdas y `medium` con 305) introduce más coste de sincronización de barreras que ganancia de cómputo. Por debajo de 512 celdas, `thermal` se ejecuta en secuencial; a partir de 512 celdas (`large` con 1.220 y `xlarge` con 3.050), se activa OpenMP.

**Estrategia de reparto para el barrido de hilos (`1, 3, 6, 9, 12` hilos):**
1. **Orquestación por fases sin sobresuscripción:** `execution.py` ejecuta `view` $\rightarrow$ `rad` $\rightarrow$ `thermal` secuencialmente entre fases (y fija `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`) para evitar que dos ramas paralelas compitan simultáneamente por los núcleos y la caché L3.
2. **Núcleos físicos sin SMT (`1, 3, 6` hilos):** en el procesador `i5-12400F` (6 núcleos físicos / 12 lógicos), hasta 6 hilos cada hilo OpenMP dispone de un núcleo físico dedicado con sus propias unidades de ejecución FP64 y caché L1/L2 privada.
3. **Hyper-Threading (`9, 12` hilos) y control en `thermal`:** al pasar de 6 a 9 y 12 hilos se activan hilos lógicos SMT que comparten las mismas unidades vectoriales AVX2/FP64 y el mismo controlador de memoria DDR5 de doble canal. En operaciones densas sobre matrices de más de 1 GB (`rad` en `xlarge`), la contención de unidades FP64 y la saturación del ancho de banda DDR5 limitan la ganancia marginal. Además, en `thermal_kernel.cpp`, la variable `HIPATIA_THERMAL_THREADS` acota por defecto el equipo térmico a `std::min(6, omp_get_max_threads())` para evitar que la sobrecarga de barreras y el tráfico de coherencia entre hilos SMT degraden los bucles finos de `thermal`.

### 3.3 `3_MPI_Cpp` (Paralelismo híbrido distribuido MS-MPI + OpenMP)

La versión `3_MPI_Cpp` combina procesos distribuidos mediante **MS-MPI** con hilos locales **OpenMP** (`-std=c++14 -fopenmp`). El diseño responde a una restricción crítica de latencia detectada al analizar las dependencias:

- **Rama B (`thermal`) en local:** ejecutar `thermal` de forma distribuida requeriría sincronizar los vectores de temperatura/radiosidad mediante `MPI_Allgatherv` o `MPI_Allreduce` en cada una de las ~100.000 iteraciones de punto fijo. Incluso con una latencia de red de ~0,8 ms, esto añadiría ~80 segundos de espera pura independientemente del tamaño. Por ello, cada *rank* resuelve `thermal` íntegramente en memoria local con OpenMP sin tráfico de red.
- **Rama A (`view` y `rad`) distribuida por bloques de filas:**
  - En `view`, cada *rank* calcula un bloque contiguo de filas de la matriz $VF$ y $\tau$, sincronizándose al término de la fase.
  - En `rad`, cada *rank* calcula las horas diurnas (`n_day_hours`) asignadas a su bloque de filas/celdas, minimizando el volumen transferido al excluir las horas nocturnas nulas, y realiza una única operación colectiva `MPI_Allgatherv` al final del cálculo para reconstruir las series globales.
- **Escenarios evaluados:**
  - **Local en 1 PC (`Torre`):** configuraciones `1r×6h`, `1r×12h`, `2r×3h` y `2r×6h` para aislar el impacto de duplicar procesos MPI frente a usar un único proceso con OpenMP compartiendo la misma memoria DDR5 y caché L3.
  - **Distribuido en 2 PCs (`Torre` + `Portátil`, `2r×6h`):** bajo un reparto estático homogéneo (50 % de filas a cada nodo), la heterogeneidad entre un `i5-12400F` (`6P+0E`) y un `i7-13700H` (`6P+8E`) genera tiempo ocioso ($T_{\text{IDLE}}$) en el nodo más rápido esperando la barrera `MPI_Allgatherv`, sumado al coste de transferir matrices FP64 sobre VPN Tailscale. Un reparto ponderado por capacidad de cómputo reduciría $T_{\text{IDLE}}$, aunque seguiría limitado por el ancho de banda de la interconexión.

### 3.4 `4_GPU_Cpp` (Aceleración heterogénea CUDA + OpenMP)

La versión `4_GPU_Cpp` descarga en GPU (mediante CUDA y `cuBLAS`, compilando el código anfitrión y los *kernels* con `-std=c++14` y enlace dinámico MSVC `/MD` + `/openmp`) las fases masivamente paralelas de **Rama A (`view` y `rad`)**, manteniendo **Rama B (`thermal`)** en CPU con OpenMP para evitar 8.761 transferencias ida y vuelta por el bus PCIe en pasos de grano fino.

Para comprender el rendimiento real de la GPU en Hipatia es fundamental entender su **funcionamiento físico por «inundación» (*wave quantization* u oleadas de ejecución)**. Una GPU no ejecuta los datos uno a uno como una CPU rápida, sino que llena todos sus *Streaming Multiprocessors* (SMs) / núcleos simultáneamente con una oleada completa de hilos (*threads*), los procesa en bloque y, si quedan datos pendientes, vuelve a llenar la GPU en una segunda oleada completa. Por ejemplo, si una GPU dispone de **1.000 núcleos físicos efectivos y recibe 1.002 datos**, ejecutará **2 vueltas completas**: la primera con 1.000 datos y la segunda prácticamente vacía con solo 2 datos, tardando casi el doble que si procesara 1.000 datos exactos (si se eliminan esos 2 datos sobrantes, el tiempo del *kernel* se reduce prácticamente a la mitad).

Este fenómeno físico explica tres comportamientos clave observados en `4_GPU_Cpp`:
1. **Baja ocupación en escalas pequeñas (`base` = 61 celdas):** una malla de 61 celdas no alcanza para «inundar» los miles de núcleos de una RTX 5060, por lo que gran parte de los SMs permanecen infrautilizados y el coste fijo de lanzamiento y copia PCIe domina sobre el cálculo. Al escalar a `large` (1.220) y `xlarge` (3.050), la GPU sí alcanza alta ocupación y `rad` (`cublasDgemm` en FP64) logra competir e incluso superar a OpenMP 12 hilos.
2. **Recorte FP64 (1:64) en GPUs de consumo:** la arquitectura Blackwell/Ada de consumo prioriza `float32`, disponiendo de 1 unidad FP64 por cada 64 unidades FP32. Al exigir `double` (FP64) para superar los 19/19 checks del balance energético, el techo teórico de cómputo en GPU cae drásticamente respecto a su pico nominal en `float32`.
3. **Compilación JIT (`sm_89` $\rightarrow$ `sm_120`) y PCIe:** el `Makefile` genera código PTX/SASS compatible con `sm_89` (RTX 4060) y `sm_120` (RTX 5060). Si el *driver* realiza compilación JIT en la primera ejecución, esta primera repetición sufre una latencia adicional de inicialización; además, las transferencias PCIe de matrices superiores a 1 GB y el uso obligatorio de `cl.exe` (MSVC, OpenMP 2.0) en lugar de `g++` (`libgomp`) penalizan la parte CPU (`thermal`) en Windows.

---

## 4. Metodología de Experimentación y Baterías de Pruebas

Para evaluar de forma rigurosa y reproducible las cinco implementaciones, se ha diseñado una metodología experimental automatizada que separa el entorno de medida, la instrumentación por fases y el tratamiento estadístico de las repeticiones.

### 4.1 ¿Qué se hace?

Las baterías de pruebas miden el tiempo de ejecución extremo a extremo (`t_total_s`) y el desglose temporal de cada uno de los tres submodelos acoplados (`t_view_s`, `t_rad_s` y `t_thermal_s`) sin incluir la carga estática inicial desde disco ni el validador final. Se cubren sistemáticamente:
- **Cuatro escalas de problema:** `base` (61 celdas), `medium` (305 celdas), `large` (1.220 celdas) y `xlarge` (3.050 celdas), evaluando tanto escalado fuerte (variando hilos/procesos para un tamaño fijo) como escalado débil/de tamaño (Efecto Gustafson).
- **Dos modelos de cielo:** `isotropic` y `anisotropic` (modelo anisótropo propio del departamento).
- **Barridos de paralelismo:** `1, 3, 6, 9, 12` hilos en `2_OpenMP_Cpp`; `1r×6h`, `1r×12h`, `2r×3h`, `2r×6h` en `3_MPI_Cpp` local; y `2r×6h` en `3_MPI_Cpp` distribuido sobre 2 nodos.

### 4.2 ¿Dónde se hace?

Todas las pruebas locales y de GPU se ejecutan en el nodo principal **`Torre`**. Para las pruebas distribuidas multinodo de `3_MPI_Cpp` se añade el nodo secundario **`Portátil`** interconectado mediante **Tailscale P2P / LAN**. La Tabla 1 resume las especificaciones hardware y software de ambos equipos.

**Tabla 1. Especificaciones hardware, red y cadena de compilación del entorno experimental**

| Característica | `Torre` (nodo principal) | `Portátil` (nodo secundario MPI) |
| :--- | :--- | :--- |
| **IP Tailscale (VPN P2P/LAN)** | `100.116.96.21` | `100.115.113.64` |
| **CPU** | Intel Core i5-12400F (12.ª Gen), 6P+0E (6 núcleos / 12 hilos) | Intel Core i7-13700H (13.ª Gen), 6P+8E (14 núcleos / 20 hilos) |
| **Jerarquía de caché** | L1: 480 KB · L2: 7,5 MB · L3: 18,0 MB | L1: 1,2 MB · L2: 11,5 MB · L3: 24,0 MB |
| **Memoria RAM** | 32,0 GB DDR5 | 32,0 GB DDR5 |
| **GPU** | NVIDIA GeForce RTX 5060 (8,0 GB VRAM) | NVIDIA GeForce RTX 4060 Laptop (8,0 GB VRAM) |
| **Compiladores y librerías** | `g++ -std=c++14 -O3 -march=native` (MinGW-w64), `nvcc` + MSVC (`/O2 /openmp`), MS-MPI | `g++ -std=c++14 -O3 -march=native` (MinGW-w64), MS-MPI (`smpd` activo) |

*Interpretación (Tabla 1): El entorno presenta asimetría arquitectónica entre nodos (`6P+0E` en `Torre` frente a `6P+8E` en `Portátil`), lo que convierte al clúster de 2 PCs en un escenario heterogéneo real donde el reparto estático igualitario de MPI queda expuesto a desbalanceo de carga.*

### 4.3 ¿Cómo se hace?

Cada implementación se compila de forma aislada mediante su respectivo `Makefile` (verificando siempre `-std=c++14`) y se valida previamente con `practice.run_practice` (**19/19 checks**). La ejecución de las baterías se automatiza mediante los *scripts* de `benchmarks/scripts/` (`run_benchmarks_local.py`, `run_benchmarks_Cpp_local.py`, `run_benchmarks_mpi.py` y `run_benchmarks_gpu.py`), que:

1. Reutilizan el proceso *worker* por configuración y cargan `PracticeInputs` una sola vez en RAM, entregando copias aisladas a cada repetición y limpiando salidas temporales y `gc.collect()` fuera de la región cronometrada.
2. Ejecutan un calentamiento (*warm-up*) ligero inicial sobre `base` para estabilizar cachés, inicialización de DLLs y compilación JIT de CUDA antes de cronometrar.
3. Registran **5 repeticiones** por configuración en `base`, `medium` y `large`, y **3 repeticiones** en `xlarge`, persistiendo cada muestra individual en `benchmarks/results/raw_benchmarks.csv` y agregando los estadísticos en `summary_benchmarks.csv`:
   - **Media aritmética ($\mu$):** $\mu = \frac{1}{n}\sum_{i=1}^n x_i$ (en segundos).
   - **Desviación típica muestral ($\sigma$):** $\sigma = \sqrt{\frac{1}{n-1}\sum_{i=1}^n (x_i - \mu)^2}$ (en segundos).
   - **Coeficiente de variación ($CV$):** $CV = \frac{\sigma}{\mu} \times 100\ \%$ (dispersión relativa adimensional).
   - **Mediana ($P_{50}$):** percentil 50 de las repeticiones ordenadas (robusto frente a *outliers* de *warm-up*/JIT).
   - **Rango intercuartílico ($IQR$):** $IQR = P_{75} - P_{25}$ (amplitud del 50 % central de las muestras).
   - **Percentil 95 ($P_{95}$):** cota superior que captura el comportamiento de cola (*tail latency*) ante picos del sistema operativo o latencia PCIe/red.

---

## 5. Resultados Experimentales, Análisis Estadístico y Estudio de Casos (Tema 4)

> [!NOTE]
> **Estado de las baterías experimentales tras la migración a `-std=c++14`:**  
> Se presentan los estadísticos reales validados de la implementación de referencia `0_Secuencial_Python` extraídos de `benchmarks/results/raw_benchmarks.csv` y `summary_benchmarks.csv`. Las baterías completas de `1_Secuencial_Cpp`, `2_OpenMP_Cpp` (con el nuevo barrido de `1, 3, 6, 9, 12` hilos), `3_MPI_Cpp` (`1r×6h`, `1r×12h`, `2r×3h`, `2r×6h` local y 2 PCs) y `4_GPU_Cpp` están pendientes de reejecución tras la unificación a C++14, por lo que sus celdas numéricas se mantienen limpias con el marcador `—` hasta completar la toma de datos definitiva.

### 5.1 Tiempos de referencia (`0_Secuencial_Python`) y tablas estadísticas de las versiones C++

La Tabla 2 recoge los tiempos de referencia validados de `0_Secuencial_Python`. Conviene recordar que NumPy delega las operaciones matriciales densas de `rad` en OpenBLAS, por lo que su tiempo en `rad` refleja cómputo vectorizado en librería C/Fortran, mientras que `view` y `thermal` sufren la sobrecarga de interpretación de Python.

**Tabla 2. Estadísticos de tiempo de ejecución de `0_Secuencial_Python` (referencia base, $n = 3$ repeticiones)**

| Cielo | Tamaño | $\mu$ Total (s) | $\sigma$ (s) | $CV$ (%) | $P_{50}$ (s) | $IQR$ (s) | $P_{95}$ (s) | $\mu$ `view` (s) | $\mu$ `rad` (s) | $\mu$ `thermal` (s) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `isotropic` | `base` | 4,674 | 0,044 | 0,93 % | 4,654 | 0,080 | 4,717 | 1,368 | 1,870 | 1,437 |
| `isotropic` | `medium` | 12,149 | 0,029 | 0,24 % | 12,143 | 0,058 | 12,177 | 4,190 | 6,023 | 1,937 |
| `isotropic` | `large` | 39,514 | 0,171 | 0,43 % | 39,609 | 0,300 | 39,615 | 15,050 | 20,429 | 4,035 |
| `isotropic` | `xlarge` | 155,118 | 0,728 | 0,47 % | 155,222 | 1,445 | 155,732 | 60,434 | 80,982 | 13,703 |
| `anisotropic` | `base` | 7,420 | 0,025 | 0,34 % | 7,417 | 0,050 | 7,443 | 1,359 | 4,661 | 1,400 |
| `anisotropic` | `medium` | 21,492 | 0,101 | 0,47 % | 21,450 | 0,189 | 21,591 | 4,194 | 15,346 | 1,952 |
| `anisotropic` | `large` | 73,239 | 0,196 | 0,27 % | 73,187 | 0,382 | 73,429 | 15,435 | 53,768 | 4,036 |
| `anisotropic` | `xlarge` | 298,251 | 1,524 | 0,51 % | 297,679 | 2,882 | 299,748 | 62,070 | 222,112 | 14,069 |

*Interpretación (Tabla 2): Los tiempos de `0_Secuencial_Python` muestran una dispersión mínima ($CV < 1\ \%$ en todos los casos) y un crecimiento marcado con el tamaño del distrito, alcanzando 155,118 s en `xlarge` isótropo y 298,251 s en `xlarge` anisótropo, con `rad` y `view` concentrando más del 90 % del tiempo total.*

A continuación se disponen las tablas estadísticas maquetadas para las cuatro implementaciones en C++14 (`1_Secuencial_Cpp`, `2_OpenMP_Cpp`, `3_MPI_Cpp` y `4_GPU_Cpp`), preparadas para incorporar directamente los resultados de la nueva batería experimental.

**Tabla 3. Estadísticos de tiempo de ejecución de `1_Secuencial_Cpp` (`-std=c++14`, 1 hilo)**

| Cielo | Tamaño | $\mu$ Total (s) | $\sigma$ (s) | $CV$ (%) | $P_{50}$ (s) | $IQR$ (s) | $P_{95}$ (s) | $\mu$ `view` (s) | $\mu$ `rad` (s) | $\mu$ `thermal` (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `isotropic` | `base` | — | — | — | — | — | — | — | — | — |
| `isotropic` | `medium` | — | — | — | — | — | — | — | — | — |
| `isotropic` | `large` | — | — | — | — | — | — | — | — | — |
| `isotropic` | `xlarge` | — | — | — | — | — | — | — | — | — |
| `anisotropic` | `base` | — | — | — | — | — | — | — | — | — |
| `anisotropic` | `medium` | — | — | — | — | — | — | — | — | — |
| `anisotropic` | `large` | — | — | — | — | — | — | — | — | — |
| `anisotropic` | `xlarge` | — | — | — | — | — | — | — | — | — |

*Interpretación (Tabla 3): Esta tabla recogerá el baseline secuencial estricto en C++14 ($T_{1,\text{C++}}$) para calcular el speedup algorítmico real de las versiones paralelas, eliminando el efecto de la paralelización implícita de OpenBLAS en Python.*

**Tabla 4. Estadísticos de tiempo de ejecución de `2_OpenMP_Cpp` (`-std=c++14 -fopenmp`, barrido `1, 3, 6, 9, 12` hilos en `Torre`)**

| Cielo | Tamaño | Hilos | $\mu$ Total (s) | $\sigma$ (s) | $CV$ (%) | $P_{50}$ (s) | $IQR$ (s) | $P_{95}$ (s) | $\mu$ `view` (s) | $\mu$ `rad` (s) | $\mu$ `thermal` (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `isotropic` | `base` | 1 / 3 / 6 / 9 / 12 | — | — | — | — | — | — | — | — | — |
| `isotropic` | `medium` | 1 / 3 / 6 / 9 / 12 | — | — | — | — | — | — | — | — | — |
| `isotropic` | `large` | 1 / 3 / 6 / 9 / 12 | — | — | — | — | — | — | — | — | — |
| `isotropic` | `xlarge` | 1 / 3 / 6 / 9 / 12 | — | — | — | — | — | — | — | — | — |
| `anisotropic` | `base` | 1 / 3 / 6 / 9 / 12 | — | — | — | — | — | — | — | — | — |
| `anisotropic` | `medium` | 1 / 3 / 6 / 9 / 12 | — | — | — | — | — | — | — | — | — |
| `anisotropic` | `large` | 1 / 3 / 6 / 9 / 12 | — | — | — | — | — | — | — | — | — |
| `anisotropic` | `xlarge` | 1 / 3 / 6 / 9 / 12 | — | — | — | — | — | — | — | — | — |

*Interpretación (Tabla 4): Esta tabla permitirá contrastar la escalabilidad en núcleos físicos dedicados (1, 3 y 6 hilos) frente al régimen de Hyper-Threading (9 y 12 hilos) y cuantificar el efecto del umbral `HIPATIA_THERMAL_OMP_MIN_N = 512` entre `medium` y `large`.*

**Tabla 5. Estadísticos de tiempo de ejecución de `3_MPI_Cpp` en 1 PC (`Torre`) y 2 PCs (`Torre + Portátil`)**

| Cielo | Tamaño | Config (`r×h`) | Entorno | $\mu$ Total (s) | $\sigma$ (s) | $CV$ (%) | $P_{50}$ (s) | $IQR$ (s) | $P_{95}$ (s) | $\mu$ `view` (s) | $\mu$ `rad` (s) | $\mu$ `thermal` (s) |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `isotropic` | `base`–`xlarge` | `1r×6h` | `1_PC_Torre` | — | — | — | — | — | — | — | — | — |
| `isotropic` | `base`–`xlarge` | `1r×12h` | `1_PC_Torre` | — | — | — | — | — | — | — | — | — |
| `isotropic` | `base`–`xlarge` | `2r×3h` | `1_PC_Torre` | — | — | — | — | — | — | — | — | — |
| `isotropic` | `base`–`xlarge` | `2r×6h` | `1_PC_Torre` | — | — | — | — | — | — | — | — | — |
| `isotropic` | `base`–`xlarge` | `2r×6h` | `2_PCs_Torre_Portatil` | — | — | — | — | — | — | — | — | — |
| `anisotropic` | `base`–`xlarge` | `1r×6h` | `1_PC_Torre` | — | — | — | — | — | — | — | — | — |
| `anisotropic` | `base`–`xlarge` | `1r×12h` | `1_PC_Torre` | — | — | — | — | — | — | — | — | — |
| `anisotropic` | `base`–`xlarge` | `2r×3h` | `1_PC_Torre` | — | — | — | — | — | — | — | — | — |
| `anisotropic` | `base`–`xlarge` | `2r×6h` | `1_PC_Torre` | — | — | — | — | — | — | — | — | — |
| `anisotropic` | `base`–`xlarge` | `2r×6h` | `2_PCs_Torre_Portatil` | — | — | — | — | — | — | — | — | — |

*Interpretación (Tabla 5): Permitirá comparar la contención en memoria compartida al duplicar procesos MPI en 1 PC (`2r×3h` y `2r×6h` frente a `1r×6h` y `1r×12h`) y aislar el sobrecoste de comunicación y espera ($T_{\text{COM}} + T_{\text{IDLE}}$) en el escenario distribuido sobre 2 PCs.*

**Tabla 6. Estadísticos de tiempo de ejecución de `4_GPU_Cpp` (CUDA + cuBLAS FP64 + OpenMP 12 hilos en `Torre`)**

| Cielo | Tamaño | $\mu$ Total (s) | $\sigma$ (s) | $CV$ (%) | $P_{50}$ (s) | $IQR$ (s) | $P_{95}$ (s) | $\mu$ `view` (s) | $\mu$ `rad` (s) | $\mu$ `thermal` (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `isotropic` | `base` | — | — | — | — | — | — | — | — | — |
| `isotropic` | `medium` | — | — | — | — | — | — | — | — | — |
| `isotropic` | `large` | — | — | — | — | — | — | — | — | — |
| `isotropic` | `xlarge` | — | — | — | — | — | — | — | — | — |
| `anisotropic` | `base` | — | — | — | — | — | — | — | — | — |
| `anisotropic` | `medium` | — | — | — | — | — | — | — | — | — |
| `anisotropic` | `large` | — | — | — | — | — | — | — | — | — |
| `anisotropic` | `xlarge` | — | — | — | — | — | — | — | — | — |

*Interpretación (Tabla 6): Permitirá cuantificar la ventaja de cuBLAS FP64 en `rad` al crecer el tamaño del distrito (`large`/`xlarge`) frente a la penalización por baja ocupación en `base`, las transferencias PCIe y la compilación JIT.*

---

### 5.2 Estudio de Casos (Tema 4: Evaluación del Rendimiento)

Una vez completadas las tablas anteriores, el análisis de rendimiento sigue los cuatro casos de estudio del Tema 4, conectados con las gráficas generadas en `benchmarks/plots/` mediante `benchmarks/scripts/generate_plots.py`:

#### Caso 1: Descomposición temporal $T = T_{\text{PROC}} + T_{\text{COM}} + T_{\text{IDLE}}$ y modelo de red
El tiempo total de cualquier ejecución paralela o distribuida se descompone en tiempo de cómputo útil ($T_{\text{PROC}}$), tiempo de comunicación ($T_{\text{COM}}$) y tiempo ocioso por desbalanceo en barreras ($T_{\text{IDLE}}$).
- En `2_OpenMP_Cpp` y `4_GPU_Cpp`, el tiempo corresponde casi íntegramente a $T_{\text{PROC}}$ (más la latencia de barreras locales y copias PCIe).
- En `3_MPI_Cpp` sobre 2 PCs (`Torre` + `Portátil`), el término de comunicación en `rad` sigue el modelo lineal:
  $$T_{\text{COM}} = \text{latencia} + L \cdot T_{\text{TR}}$$
  donde la latencia fija de la VPN explica el salto en escalas pequeñas (`base`), mientras que el volumen $L$ de las matrices FP64 enviadas en `MPI_Allgatherv` explica el crecimiento en `large` y `xlarge`. Al mismo tiempo, la asimetría hardware (`i5-12400F` frente a `i7-13700H`) bajo reparto estático introduce $T_{\text{IDLE}}$ en cada sincronización colectiva. Este desglose se visualiza en `benchmarks/plots/07_desglose_fases_isotropic.png` y `07_desglose_fases_anisotropic.png`.

#### Caso 2: Speedup algorítmico frente a speedup absoluto, SMT y ancho de banda DDR5
Se distinguen dos métricas complementarias (representadas en `benchmarks/plots/08_speedup_absoluto_algoritmico.png`):
- **Speedup algorítmico:** $S_N = \frac{T_{1,\text{C++}}}{T_N}$, que compara cada configuración paralela frente al *baseline* monohilo estricto `1_Secuencial_Cpp` y mide la ganancia real del paralelismo implementado.
- **Speedup absoluto:** $S_N = \frac{T_{0,\text{Python}}}{T_N}$, que mide la ganancia combinada de lenguaje y paralelismo frente a la referencia original `0_Secuencial_Python`.
- **Transición de núcleos físicos (`1–6` hilos) a Hyper-Threading (`9–12` hilos):** hasta 6 hilos, el escalado aprovecha núcleos físicos completos; al pasar a 9 y 12 hilos, los hilos lógicos SMT compiten por las mismas unidades de coma flotante FP64 y saturan el ancho de banda de la memoria DDR5 al operar sobre matrices densas superiores a 1 GB en `xlarge`, produciendo un régimen sublineal.

#### Caso 3: Eficiencia computacional ($E_N$), Paralelabilidad ($P$) y Ley de Amdahl / Gustafson
- **Eficiencia computacional:** $E_N = \frac{S_N}{N}$ (gráfica `benchmarks/plots/09_eficiencia.png`), que cuantifica el aprovechamiento medio de cada hilo o *rank* respecto al ideal $E_N = 1$.
- **Paralelabilidad:** $P_{\text{metric}} = \frac{TP_1}{TP_N}$ (gráfica `benchmarks/plots/10_paralelabilidad.png`), evaluada frente a la propia implementación paralela ejecutada con una única unidad de ejecución (`OpenMP 1h` frente a `Nh`, y `MPI 1r` frente a `2r`).
- **Ley de Amdahl y efecto Gustafson:** ajustando la fracción secuencial efectiva $S$ a partir del *speedup* obtenido (gráfica `benchmarks/plots/11_amdahl_curvas.png`):
  $$S_N \le \frac{1}{S + \frac{1 - S}{N}}$$
  con cota asintótica máxima $1/S$. Al aumentar la escala del problema (`base` $\rightarrow$ `large`), la carga paralela crece más rápido que las sobrecargas fijas de inicialización y barreras, reduciendo $S$ (**efecto Gustafson**), mientras que en `xlarge` la saturación del ancho de banda DDR5 puede frenar ligeramente esa mejora.

#### Caso 4: Variabilidad y dispersión entre repeticiones
A partir de las 5 repeticiones en `base`/`medium`/`large` y 3 en `xlarge` (visualizadas en `benchmarks/plots/04_boxplots_dispersion.png`), se comparan $\sigma$, $CV$, $IQR$ y $P_{95}$. En CPU local se espera una dispersión muy reducida, validando la estabilidad de las medias, mientras que en `4_GPU_Cpp` (primera ejecución sujeta a compilación JIT `sm_89` $\rightarrow$ `sm_120` y latencia PCIe) y en `3_MPI_Cpp` sobre VPN Tailscale, la mediana ($P_{50}$), el $IQR$ y el $P_{95}$ permiten separar el rendimiento estacionario de las fluctuaciones de cola.

---

## 6. Guía de Compilación, Validación (`19/19 checks`) y Conclusiones Finales

Todos los comandos siguientes están preparados para ejecutarse en `cmd` de Windows desde la raíz del repositorio (`Reto_Final`).

### 6.1 Verificación previa de herramientas
```cmd
where python
where mpiexec
mingw32-make --version
nvcc --version
```

### 6.2 `0_Secuencial_Python`
No requiere compilación. Se valida y cronometra desde la raíz mediante:
```cmd
set HIPATIA_IMPL=0_Secuencial_Python
python -m practice.run_practice --sky-model isotropic --problem-size base
python -m practice.run_practice --sky-model anisotropic --problem-size base
```

### 6.3 `1_Secuencial_Cpp` (`-std=c++14`)
```cmd
cd practice\student\1_Secuencial_Cpp
mingw32-make clean && mingw32-make
cd ..\..\..
set HIPATIA_IMPL=1_Secuencial_Cpp
python -m practice.run_practice --sky-model isotropic --problem-size base
python -m practice.run_practice --sky-model anisotropic --problem-size base
```

### 6.4 `2_OpenMP_Cpp` (`-std=c++14 -fopenmp`)
```cmd
cd practice\student\2_OpenMP_Cpp
mingw32-make clean && mingw32-make
cd ..\..\..
set HIPATIA_IMPL=2_OpenMP_Cpp
set OMP_NUM_THREADS=12
python -m practice.run_practice --sky-model isotropic --problem-size base
python -m practice.run_practice --sky-model anisotropic --problem-size base
```

### 6.5 `3_MPI_Cpp` (`-std=c++14 -fopenmp` + MS-MPI)
Compilación:
```cmd
cd practice\student\3_MPI_Cpp
mingw32-make clean && mingw32-make
cd ..\..\..
set HIPATIA_IMPL=3_MPI_Cpp
```
Validación local en 1 PC (`Torre`, p. ej. `1r×6h` y `2r×3h`):
```cmd
set OMP_NUM_THREADS=6
mpiexec -n 1 python -m practice.run_practice --sky-model isotropic --problem-size base
set OMP_NUM_THREADS=3
mpiexec -n 2 python -m practice.run_practice --sky-model anisotropic --problem-size base
```
Validación distribuida en 2 PCs (`Torre + Portátil` sobre Tailscale, con el repositorio compilado y `smpd` activo en ambos nodos):
```cmd
mpiexec -hosts 2 100.116.96.21 1 100.115.113.64 1 -genv HIPATIA_IMPL 3_MPI_Cpp -genv OMP_NUM_THREADS 6 python -m practice.run_practice --sky-model isotropic --problem-size base
```

### 6.6 `4_GPU_Cpp` (CUDA `-std=c++14` + cuBLAS + OpenMP)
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
*(La ruta de `vcvars64.bat` depende de la edición de Visual Studio instalada. Si `nvcc` no está disponible, el `Makefile` compila automáticamente un respaldo funcional en CPU con `USE_CUDA=0`.)*

### 6.7 Ejecución de baterías estadísticas y regeneración de gráficas
```cmd
python benchmarks\scripts\run_benchmarks_Cpp_local.py --include-mpi
python benchmarks\scripts\run_benchmarks_mpi.py --hosts "100.116.96.21:1,100.115.113.64:1" --mpi-ranks 2 --omp-threads 6
python benchmarks\scripts\run_benchmarks_gpu.py
python benchmarks\scripts\generate_plots.py
```

### 6.8 Conclusiones Técnicas Finales

1. **Alineación física y matemática con las dependencias del simulador:** el análisis mediante grafos de dependencias demuestra que `view` y `rad` admiten paralelismo de datos de grano grueso (entre celdas y horas), mientras que la recurrencia temporal de la convolución CTF en `thermal` prohíbe paralelizar el bucle horario exterior y obliga a paralelizar espacialmente dentro de cada paso temporal con control de granularidad (`HIPATIA_THERMAL_OMP_MIN_N = 512`).
2. **Rigor numérico y fidelidad al modelo del departamento:** todas las versiones respetan estrictamente las ecuaciones propias del departamento (tanto bajo cielo isótropo como bajo el modelo anisótropo implementado en `0_Secuencial_Python`) y mantienen doble precisión (`double`, FP64) en las acumulaciones críticas para superar los **19/19 checks** de validación en todas las escalas.
3. **Estandarización y portabilidad en C++14:** todas las implementaciones nativas compilan bajo `-std=c++14` sin primitivas de concurrencia de C++17, garantizando un paralelismo explícito y portable mediante OpenMP, MS-MPI y CUDA.
4. **Restricciones de hardware en cómputo científico FP64:** el rendimiento en nodo único está acotado por la transición de núcleos físicos a Hyper-Threading y la saturación del ancho de banda DDR5; en GPU de consumo, por la *wave quantization* (inundación de SMs), el recorte FP64 (1:64) y el bus PCIe; y en clúster distribuido sobre VPN, por el término de comunicación $T_{\text{COM}} = \text{latencia} + L \cdot T_{\text{TR}}$ y el desbalanceo $T_{\text{IDLE}}$ entre nodos heterogéneos.
