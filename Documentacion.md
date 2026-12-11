# Memoria Técnica: Optimización y Paralelización del Simulador Urbano Hipatia

**Autor:** Ángel Lucas Rubio (`angel.lucasrubio@alum.uca.es`) · **Asignatura:** Programación Paralela y Distribuida (PPD 2026/2027)  
**Repositorio (rama `entrega-final`):** <https://github.com/OroJackson01/reto-hipatia-ppd/tree/entrega-final>

---

## 1. Contexto del Proyecto y Arquitectura General del Simulador

La transición energética en entornos urbanos exige evaluar con precisión cómo interactúan la geometría de los edificios, la radiación solar incidente y la inercia térmica de los cerramientos a escala de distrito. El simulador **Hipatia**, cedido por el **Departamento de Termodinámica**, modela el comportamiento energético horario de distritos urbanos completos a lo largo de un año entero (**8.760 horas** en el cálculo radiativo y **8.761 estados horarios** —estado inicial más 8.760 horas— en el modelo térmico transitorio). Este nivel de detalle permite al **Departamento de Termodinámica** realizar estudios comparativos rigurosos sobre microclima urbano, sombreado mutuo y demanda térmica de edificaciones.

El propósito académico y técnico de este proyecto es aplicar de forma práctica los paradigmas y técnicas estudiados en la asignatura —programación secuencial optimizada, paralelismo en memoria compartida, paso de mensajes en memoria distribuida y aceleración heterogénea en GPU— sobre este problema físico real del **Departamento de Termodinámica**. Para que los resultados sigan siendo válidos en sus estudios comparativos, todas las implementaciones respetan estrictamente las ecuaciones matemáticas originales del departamento (sin sustituirlas nunca por modelos externos) y garantizan la equivalencia numérica exacta mediante los **19/19 checks** del validador oficial `practice.run_practice`.

Para garantizar la reproducibilidad y el aislamiento entre paradigmas de programación, el repositorio sigue una arquitectura modular en la que la infraestructura fija de carga, contratos y validación (`practice/infrastructure/`) invoca un único punto de entrada (`execute_models` en `practice/student/execution.py`), mientras que cada versión del simulador reside en su propio directorio independiente bajo `practice/student/`.

**Figura 1. Arquitectura general del simulador Hipatia y flujo de ejecución en la rama `entrega-final`**

```mermaid
flowchart TD
    A["Entradas oficiales<br/>(Geometría, clima 8.760 h, CTF)"] --> B["input_loader.py<br/>PracticeInputs"]
    B --> C["execution.py<br/>execute_models"]

    C --> D1["Rama A — view<br/>Filtros F1-F2.7, Ray Tracing F3, VF"]
    D1 -->|Barrera: VF y tau| D2["Rama A — rad<br/>Beam, Diffuse, M = VF*A^-1, Balance"]
    C --> E1["Rama B — thermal<br/>F^-1 + Bucle t=0..8760 (CTF + Punto Fijo)"]

    D2 --> F["ExecutionResults<br/>(Geometry, Radiation, Thermal)"]
    E1 --> F
    F --> G["validation.py<br/>Validador oficial (19/19 checks)"]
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
2. **Irradiancia difusa (`calculate_diffuse_irradiance_*`):** se evalúan dos modelos de cielo implementados por el **Departamento de Termodinámica**:
   - **Cielo isótropo (`isotropic`):** pondera la irradiancia difusa horizontal $DHI(t)$ por el factor de cielo ocluido de cada celda:
     $$VF_{\text{sky,occ}}(i) = \sum_{p=0}^{P-1} 4 \cdot AF_p \cdot \max(0, \vec{a}_p \cdot \vec{n}_i) \cdot \tau_{i,p}, \qquad E_{\text{dif}}(i, t) = VF_{\text{sky,occ}}(i) \cdot DHI(t)$$
   - **Cielo anisótropo propio del Departamento de Termodinámica (`anisotropic`):** calcula la distribución angular de luminancia relativa sobre los $P$ parches de la bóveda celeste a partir de la geometría solar y los parámetros atmosféricos horarios. En cada hora $t$ se obtiene la corrección de excentricidad $\varepsilon_0(t)$, la masa de aire $AM(t) = [\cos Z_t + 0.50572\,(96.07995 - Z_{t,\text{deg}})^{-1.6364}]^{-1}$, la claridad del cielo $\varepsilon(t) = \frac{(DHI + DNI)/DHI + 1.041\,Z_t^3}{1 + 1.041\,Z_t^3}$ y el brillo $\Delta(t) = \frac{DHI \cdot AM}{I_{sc}\,\varepsilon_0}$ ($I_{sc} = 1367.0\ \text{W/m}^2$). A partir de la tabla de 8 intervalos de $\varepsilon$ del departamento se interpolan los cinco coeficientes $(a, b, c, d, e)$ y se evalúa la luminancia relativa de cada parche $p$:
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

Todas las versiones nativas se han desarrollado en carpetas independientes bajo `practice/student/`, compartiendo exactamente la misma interfaz Python hacia el validador oficial y compilando estrictamente bajo el estándar **C++14 (`-std=c++14`)** para garantizar que **OpenMP (`#pragma omp`)** sea la única directiva de paralelismo utilizada en CPU.

### 3.1 `1_Secuencial_Cpp` (Traducción fiel y verificación semántica)

El objetivo de `1_Secuencial_Cpp` es establecer una base secuencial en C++14 numéricamente idéntica a `0_Secuencial_Python` ($T_{1,\text{C++}}$) sobre la que medir el *speedup* algorítmico real de las versiones paralelas, manteniendo intactas la sintaxis algorítmica, la semántica matemática y la precisión `double` (FP64):

- **Disposición contigua *row-major* en 1D:** las listas anidadas de objetos Python se sustituyen por *arrays* contiguos unidimensionales (`[t * N + cell]`). Al almacenar elementos adyacentes en direcciones contiguas de memoria, cada fallo de caché trae en una sola línea de caché múltiples celdas consecutivas, maximizando la localidad espacial y reduciendo los accesos a memoria principal.
- **Eliminación de reservas dinámicas dentro de bucles internos:** todos los *buffers* temporales se reservan una única vez fuera del bucle horario. Evitar llamadas repetidas a `malloc`/`new` o redimensionamientos de `std::vector` en las 8.760/8.761 iteraciones elimina la sobrecarga de llamadas al sistema operativo, la fragmentación del *heap* y las interrupciones de flujo.
- **Reordenación de bucles y vectorización SIMD:** los bucles internos se estructuran con paso unitario sobre la dimensión contigua y sin dependencias cruzadas entre iteraciones, permitiendo al compilador (`-O3 -march=native -fno-trapping-math -fno-signed-zeros -fno-math-errno -funroll-loops -flto`) emitir instrucciones vectoriales SIMD (AVX2/FMA) sobre múltiples datos simultáneamente.
- **Precisión `double` (FP64) frente a `float32`:** las primeras pruebas con acumulaciones en simple precisión (`float32`) mostraron deriva numérica en `large` y `xlarge` suficiente para romper los umbrales de `radiation.energy_balance`. Mantener los cálculos críticos y productos matriciales en doble precisión (`double`, FP64) garantiza superar los **19/19 checks** en todas las escalas.

### 3.2 `2_OpenMP_Cpp` (Paralelismo CPU en memoria compartida)

La versión `2_OpenMP_Cpp` añade paralelismo explícito en memoria compartida compilando con `-std=c++14 -fopenmp`. Atendiendo al grafo de dependencias de la Sección 2, la paralelización se divide en dos ramas diferenciadas:

- **Rama A (`view` + `rad`) — Descomposición de dominio / grano grueso:**
  - En `view_kernel.cpp`, el bucle sobre celdas origen en `ray_tracing` usa `#pragma omp parallel for schedule(dynamic, 16)` porque cada celda tiene un número distinto de candidatos y triángulos (carga irregular), mientras que `calculate_view_factors` usa `schedule(static)` al tener carga uniforme.
  - En `rad_kernel.cpp`, la inversión matricial, el producto $M = VF \cdot A^{-1}$ y la propagación horaria paralela sobre horas diurnas y celdas emplean `schedule(static)` en bucles regulares (con guarda `if(N >= 256)` o `if(n >= 512)`) y `schedule(dynamic, 16)` / `schedule(guided)` en los cálculos con carga variable por parche o fila (como la luminancia y proyección del cielo anisótropo).
- **Rama B (`thermal`) — Descomposición de dominio espacial (grano fino):**
  - Debido a la recurrencia temporal $t \leftarrow t-1$, el bucle exterior de 8.761 horas permanece secuencial. Únicamente al inicio de cada paso horario existe paralelismo funcional entre el cálculo de la convolución térmica CTF y el predictor lineal; a continuación, dentro del solver iterativo de punto fijo de cada hora, se aplica **descomposición de dominio espacial de grano fino** sobre las $N$ celdas en cada iteración $k$ (convolución CTF por celda, cálculo de $E_{bs,o}$, producto matriz-vector $J = F^{-1} \cdot E_{bs,o}$, flujo neto $q_{\text{rdl},o}$, resolución $2 \times 2$ y reducción del error relativo).
  - **Umbral de granularidad (`HIPATIA_THERMAL_OMP_MIN_N = 512`):** dado que el bucle térmico ejecuta hasta ~100.000 iteraciones de punto fijo al año, abrir regiones paralelas cuando $N_{\text{celdas}} < 512$ (`base` con 61 celdas y `medium` con 305) introduce más coste de creación y sincronización de barreras que ganancia de cómputo. Por debajo de 512 celdas, `thermal` se ejecuta en secuencial; a partir de 512 celdas (`large` con 1.220 y `xlarge` con 3.050), se activa OpenMP.

**Estrategia general de reparto de hilos en función de la arquitectura ($N$ núcleos / $2N$ hilos):**
1. **Procesadores de $1$ núcleo / $2$ hilos:** cuando las dos ramas se ejecutan de forma concurrente, se asigna $1$ hilo a la Rama A (`view` + `rad`) y $1$ hilo a la Rama B (`thermal`).
2. **Procesadores multinúcleo ($N$ núcleos / $2N$ hilos):** se reserva una fracción minoritaria de hilos para la Rama B (`thermal`, por ejemplo $\sim 1/3$ de los hilos disponibles, como $2$ hilos o acotado en `HIPATIA_THERMAL_THREADS`) dado que su granularidad fina es más sensible a la sobrecarga de barreras, y se asigna la mayoría restante ($\sim 2/3$ de los hilos) a la Rama A (`view` + `rad`), donde la independencia de datos permite escalar mejor. En el orquestador por fases (`execution.py`), cuando ambas ramas se ejecutan secuencialmente entre sí (`view` $\rightarrow$ `rad` $\rightarrow$ `thermal`), cada fase dispone de todo el presupuesto de hilos sin sobresuscripción ni competencia en la caché compartida.

### 3.3 `3_MPI_Cpp` (Paralelismo híbrido distribuido MS-MPI + OpenMP)

La versión `3_MPI_Cpp` combina procesos distribuidos mediante **MS-MPI** con hilos locales **OpenMP** (`-std=c++14 -fopenmp`). La arquitectura híbrida responde directamente a la estructura de dependencias del problema:

- **Rama B (`thermal`) en un único nodo:** el solver iterativo de `thermal` requiere sincronizar el vector de temperaturas y el criterio de convergencia en cada iteración de punto fijo dentro de las 8.761 horas (~100.000 sincronizaciones). Distribuir este bucle por red penalizaría severamente la ejecución; como principio de diseño distribuido, **no existe mejor latencia que cero**, por lo que cada *rank* resuelve `thermal` íntegramente en memoria local con OpenMP sin intercambio de mensajes entre nodos.
- **Rama A (`view` y especialmente `rad`) distribuida por bloques de filas:** tanto el trazado de rayos como la propagación horaria de radiación presentan paralelismo de datos puro por filas (celdas). Cada proceso MPI calcula de forma autónoma un bloque contiguo de filas de $VF$, $\tau$ y las irradiancias diurnas (`n_day_hours`), realizando una única operación colectiva `MPI_Allgatherv` al finalizar para reconstruir las matrices globales y escalar el cómputo en clústeres de nodos homogéneos.

### 3.4 `4_GPU_Cpp` (Aceleración heterogénea CUDA + OpenMP)

La versión `4_GPU_Cpp` descarga en GPU (mediante CUDA y `cuBLAS`, compilando con `-std=c++14` y enlace dinámico `/MD` + `/openmp`) la **Rama A (`view` y `rad`)**, manteniendo la **Rama B (`thermal`)** en CPU con OpenMP:

- **Por qué la Rama A encaja en GPU y la Rama B no:** en la Rama A, tanto el trazado geométrico de rayos y cálculo de factores de visión (`view_kernel`) como las multiplicaciones matriciales densas de radiación (`cublasDgemm` en `rad_kernel`) operan sobre miles de celdas y pares independientes con alta intensidad aritmética, ideales para la arquitectura masivamente paralela de la GPU. Por el contrario, la Rama B (`thermal`) presenta recurrencia temporal estricta ($t \to t+1$) con hasta 100 iteraciones de punto fijo por hora; ejecutarla en GPU obligaría a realizar miles de lanzamientos de *kernel* con poca carga por paso y continuas transferencias ida y vuelta por el bus PCIe.
- **Funcionamiento físico por «inundación» (*wave quantization* u oleadas de ejecución):** una GPU no procesa los datos uno a uno como un núcleo de CPU rápido, sino que llena todos sus *Streaming Multiprocessors* (SMs) / núcleos simultáneamente con una oleada completa de hilos (*threads*), los ejecuta en bloque y, si quedan datos pendientes, vuelve a llenar la GPU en una nueva oleada completa. Con capacidad para **$1.000$ datos simultáneos**, procesar **$1.002$ datos** obliga a dar **$2$ vueltas completas**: la primera con $1.000$ datos y la segunda dejando $998$ unidades ociosas para procesar solo $2$ datos, mientras que reducir a $1.000$ datos reduce el tiempo del *kernel* prácticamente a la mitad.
- **Recorte FP64 (1:64) y compilación JIT:** en GPUs de consumo, la proporción de unidades de doble precisión (FP64) frente a FP32 es 1:64. Al exigir `double` (FP64) para preservar el balance energético (19/19 checks), el techo de cómputo en GPU se reduce respecto a su pico nominal en `float32`, sumado a la posible compilación JIT del PTX (`sm_89` $\rightarrow$ `sm_120`) en la primera ejecución y al coste de las transferencias PCIe.
- **Reflexión de diseño y trabajo futuro (umbral de ocupación de oleada):** al dividir un problema de $N$ celdas entre la capacidad de núcleos de la GPU, cualquier resto de la división —ya sea $0{,}9999$ o $0{,}0001$ de vuelta— fuerza una oleada adicional completa en la GPU (*tail effect*). Por limitaciones de alcance y tiempo del proyecto, en esta versión se envía la totalidad de las $N$ celdas a la GPU; no obstante, una optimización híbrida natural consistiría en fijar un **umbral de ocupación de oleada** (por ejemplo, $0{,}5$): si el resto de la última vuelta supera dicho umbral se lanza la oleada extra en GPU, y si queda por debajo se delega ese pequeño remanente a CPU con OpenMP, combinando ambos resultados al finalizar.

---

## 4. Metodología de Experimentación y Baterías de Pruebas

Para evaluar de forma rigurosa y reproducible las cinco implementaciones, se ha diseñado una metodología experimental automatizada que separa el entorno de medida, los escenarios ejecutados, la instrumentación por fases y el tratamiento estadístico de las repeticiones.

### 4.1 ¿Qué se hace?

Las baterías de pruebas miden el tiempo de ejecución extremo a extremo (`t_total_s`) y el desglose temporal de cada uno de los tres submodelos acoplados (`t_view_s`, `t_rad_s` y `t_thermal_s`) sin incluir la carga estática inicial desde disco ni el validador final. Se cubren sistemáticamente:
- **Cuatro escalas de problema:** `base` (61 celdas), `medium` (305 celdas), `large` (1.220 celdas) y `xlarge` (3.050 celdas), evaluando tanto escalado fuerte (variando hilos/procesos para un tamaño fijo) como escalado de tamaño (Efecto Gustafson).
- **Dos modelos de cielo:** `isotropic` y `anisotropic` (modelo anisótropo propio del **Departamento de Termodinámica**).
- **Escenarios y barridos evaluados:**
  - `1_Secuencial_Cpp`: ejecución monohilo en `Torre`.
  - `2_OpenMP_Cpp`: barrido de `1, 3, 6, 9, 12` hilos en `Torre`.
  - `3_MPI_Cpp` local en 1 PC (`Torre`): configuraciones `1r×6h`, `1r×12h`, `2r×3h` y `2r×6h` para aislar la contención al duplicar procesos sobre la misma memoria DDR5 y caché L3.
  - `3_MPI_Cpp` distribuido en 2 PCs (`Torre + Portátil`): configuración `2r×6h` con reparto estático homogéneo (50 % de filas por nodo) sobre red Tailscale.
  - `4_GPU_Cpp`: ejecución híbrida GPU (`RTX 5060`) + CPU OpenMP (`12` hilos) en `Torre`.

### 4.2 ¿Dónde se hace?

Todas las pruebas locales y de GPU se ejecutan en el nodo principal **`Torre`**. Para las pruebas distribuidas multinodo de `3_MPI_Cpp` se incorpora el nodo secundario **`Portátil`** interconectado mediante **Tailscale P2P / LAN**. La Tabla 1 resume las especificaciones hardware y software de ambos equipos.

**Tabla 1. Especificaciones hardware, red y cadena de compilación del entorno experimental**

| Característica | `Torre` (nodo principal) | `Portátil` (nodo secundario MPI) |
| :--- | :--- | :--- |
| **IP Tailscale (VPN P2P/LAN)** | `100.116.96.21` | `100.115.113.64` |
| **CPU** | Intel Core i5-12400F (12.ª Gen), 6P+0E (6 núcleos / 12 hilos) | Intel Core i7-13700H (13.ª Gen), 6P+8E (14 núcleos / 20 hilos) |
| **Jerarquía de caché** | L1: 480 KB · L2: 7,5 MB · L3: 18,0 MB | L1: 1,2 MB · L2: 11,5 MB · L3: 24,0 MB |
| **Memoria RAM** | 32,0 GB DDR5 | 32,0 GB DDR5 |
| **GPU** | NVIDIA GeForce RTX 5060 (8,0 GB VRAM) | NVIDIA GeForce RTX 4060 Laptop (8,0 GB VRAM) |
| **Compiladores y librerías** | `g++ -std=c++14 -O3 -march=native` (MinGW-w64), `nvcc` + MSVC (`/O2 /openmp`), MS-MPI | `g++ -std=c++14 -O3 -march=native` (MinGW-w64), MS-MPI (`smpd` activo) |

*Interpretación (Tabla 1): El entorno presenta asimetría arquitectónica entre nodos (`6P+0E` en `Torre` frente a `6P+8E` en `Portátil`), lo que convierte al clúster de 2 PCs en un escenario heterogéneo real donde el reparto estático igualitario de MPI queda expuesto a desbalanceo de carga ($T_{\text{IDLE}}$).*

### 4.3 ¿Cómo se hace?

Cada implementación se compila de forma aislada mediante su respectivo `Makefile` (verificando siempre `-std=c++14`) y se valida previamente con `practice.run_practice` (**19/19 checks**). La ejecución de las baterías se automatiza mediante los *scripts* de `benchmarks/scripts/` (`run_benchmarks_local.py`, `run_benchmarks_Cpp_local.py`, `run_benchmarks_mpi.py` y `run_benchmarks_gpu.py`), que:

1. Reutilizan el proceso *worker* por configuración y cargan `PracticeInputs` una sola vez en RAM, entregando copias aisladas a cada repetición y limpiando salidas temporales y `gc.collect()` fuera de la región cronometrada.
2. Ejecutan un calentamiento (*warm-up*) ligero inicial sobre `base` para estabilizar cachés, inicialización de DLLs y compilación JIT antes de cronometrar.
3. Registran **$n = 3$ repeticiones** cronometradas por configuración (con opción a ampliar a 5 en `base`–`large`), persistiendo cada muestra individual en `benchmarks/results/raw_benchmarks.csv` y agregando los estadísticos en `summary_benchmarks.csv`:
   - **Media aritmética ($\mu$):** $\mu = \frac{1}{n}\sum_{i=1}^n x_i$ (en segundos).
   - **Desviación típica muestral ($\sigma$):** $\sigma = \sqrt{\frac{1}{n-1}\sum_{i=1}^n (x_i - \mu)^2}$ (en segundos).
   - **Coeficiente de variación ($CV$):** $CV = \frac{\sigma}{\mu} \times 100\ \%$ (dispersión relativa adimensional).
   - **Mediana ($P_{50}$):** percentil 50 de las repeticiones ordenadas (robusto frente a *outliers* de *warm-up*/JIT).
   - **Rango intercuartílico ($IQR$):** $IQR = P_{75} - P_{25}$ (amplitud del 50 % central de las muestras).
   - **Percentil 95 ($P_{95}$):** cota superior calculada por interpolación lineal que captura el comportamiento de cola (*tail latency*).

---

## 5. Resultados Experimentales, Análisis Estadístico y Estudio de Casos (Tema 4)

> [!NOTE]
> **Estado de las baterías experimentales bajo `-std=c++14`:**  
> Ya están medidos y consolidados en `benchmarks/results/raw_benchmarks.csv` y `summary_benchmarks.csv` los estadísticos reales de `0_Secuencial_Python`, `1_Secuencial_Cpp`, `2_OpenMP_Cpp` (`1, 3, 6, 9, 12` hilos) y `3_MPI_Cpp` en local (`1r×6h`, `1r×12h`, `2r×3h`, `2r×6h`). Quedan únicamente **pendientes de reejecución `4_GPU_Cpp` y `3_MPI_Cpp` distribuido en 2 PCs**, cuyas filas se mantienen con `—` en esta versión preliminar para revisión.

### 5.1 Tiempos de referencia y tablas estadísticas consolidadas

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

*Interpretación (Tabla 2): Los tiempos de `0_Secuencial_Python` muestran una dispersión mínima ($CV < 1\ \%$) y alcanzan 155,118 s en `xlarge` isótropo y 298,251 s en `xlarge` anisótropo, con `rad` y `view` concentrando más del 90 % del tiempo total.*

La Tabla 3 presenta el *baseline* secuencial estricto en C++14 (`1_Secuencial_Cpp`, 1 único hilo), indispensable para evaluar el *speedup* algorítmico real sin la paralelización implícita de OpenBLAS.

**Tabla 3. Estadísticos de tiempo de ejecución de `1_Secuencial_Cpp` (`-std=c++14`, 1 hilo en `Torre`, $n = 3$)**

| Cielo | Tamaño | $\mu$ Total (s) | $\sigma$ (s) | $CV$ (%) | $P_{50}$ (s) | $IQR$ (s) | $P_{95}$ (s) | $\mu$ `view` (s) | $\mu$ `rad` (s) | $\mu$ `thermal` (s) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `isotropic` | `base` | 5,104 | 0,071 | 1,40 % | 5,090 | 0,141 | 5,172 | 1,606 | 3,449 | 0,049 |
| `isotropic` | `medium` | 19,318 | 0,085 | 0,44 % | 19,324 | 0,169 | 19,392 | 4,836 | 13,615 | 0,868 |
| `isotropic` | `large` | 110,018 | 3,704 | 3,37 % | 108,151 | 6,664 | 113,671 | 17,001 | 65,919 | 27,099 |
| `isotropic` | `xlarge` | 608,922 | 2,531 | 0,42 % | 608,065 | 4,840 | 611,400 | 69,557 | 342,192 | 197,173 |
| `anisotropic` | `base` | 8,153 | 0,217 | 2,67 % | 8,216 | 0,421 | 8,320 | 1,631 | 6,477 | 0,045 |
| `anisotropic` | `medium` | 29,133 | 0,131 | 0,45 % | 29,185 | 0,246 | 29,226 | 4,721 | 23,556 | 0,855 |
| `anisotropic` | `large` | 145,209 | 1,807 | 1,24 % | 144,414 | 3,341 | 146,991 | 17,153 | 101,063 | 26,992 |
| `anisotropic` | `xlarge` | 767,217 | 1,480 | 0,19 % | 766,734 | 2,839 | 768,664 | 69,820 | 501,552 | 195,844 |

*Interpretación (Tabla 3): En un único hilo estricto, `1_Secuencial_Cpp` acelera drásticamente `thermal` en `base` (0,049 s frente a 1,437 s en Python) y `medium`, pero en `xlarge` el cálculo matricial denso en 1 hilo (608,922 s isótropo y 767,217 s anisótropo) queda por detrás de OpenBLAS multihilo, estableciendo la referencia exacta $T_{1,\text{C++}}$.*

La Tabla 4 recoge el barrido completo de hilos (`1, 3, 6, 9, 12`) en `2_OpenMP_Cpp` sobre `Torre` (`i5-12400F`, 6 núcleos físicos / 12 hilos lógicos).

**Tabla 4. Estadísticos de tiempo de ejecución de `2_OpenMP_Cpp` (`-std=c++14 -fopenmp`, barrido `1, 3, 6, 9, 12` hilos en `Torre`, $n = 3$)**

| Cielo | Tamaño | Hilos | $\mu$ Total (s) | $\sigma$ (s) | $CV$ (%) | $P_{50}$ (s) | $IQR$ (s) | $P_{95}$ (s) | $\mu$ `view` (s) | $\mu$ `rad` (s) | $\mu$ `thermal` (s) |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `isotropic` | `base` | 1 | 4,477 | 0,023 | 0,52 % | 4,487 | 0,043 | 4,493 | 1,057 | 3,359 | 0,061 |
| `isotropic` | `base` | 3 | 3,091 | 0,021 | 0,67 % | 3,095 | 0,041 | 3,108 | 1,039 | 1,987 | 0,065 |
| `isotropic` | `base` | 6 | 2,654 | 0,003 | 0,10 % | 2,655 | 0,005 | 2,656 | 1,028 | 1,562 | 0,063 |
| `isotropic` | `base` | 9 | 2,596 | 0,020 | 0,79 % | 2,601 | 0,040 | 2,613 | 1,036 | 1,497 | 0,064 |
| `isotropic` | `base` | 12 | 2,620 | 0,017 | 0,65 % | 2,623 | 0,034 | 2,635 | 1,037 | 1,519 | 0,065 |
| `isotropic` | `medium` | 1 | 17,632 | 0,061 | 0,35 % | 17,602 | 0,111 | 17,693 | 2,782 | 13,920 | 0,930 |
| `isotropic` | `medium` | 3 | 11,190 | 0,093 | 0,83 % | 11,141 | 0,165 | 11,281 | 2,687 | 7,571 | 0,931 |
| `isotropic` | `medium` | 6 | 9,197 | 0,033 | 0,36 % | 9,194 | 0,066 | 9,227 | 2,655 | 5,617 | 0,925 |
| `isotropic` | `medium` | 9 | 9,170 | 0,063 | 0,68 % | 9,180 | 0,124 | 9,222 | 2,652 | 5,589 | 0,929 |
| `isotropic` | `medium` | 12 | 9,366 | 0,039 | 0,41 % | 9,357 | 0,076 | 9,404 | 2,644 | 5,798 | 0,925 |
| `isotropic` | `large` | 1 | 102,982 | 0,206 | 0,20 % | 103,060 | 0,389 | 103,130 | 9,687 | 66,259 | 27,037 |
| `isotropic` | `large` | 3 | 58,499 | 0,333 | 0,57 % | 58,531 | 0,664 | 58,787 | 9,296 | 37,699 | 11,504 |
| `isotropic` | `large` | 6 | 48,306 | 0,334 | 0,69 % | 48,438 | 0,627 | 48,542 | 9,148 | 29,784 | 9,375 |
| `isotropic` | `large` | 9 | 48,513 | 0,138 | 0,28 % | 48,536 | 0,273 | 48,628 | 9,109 | 30,227 | 9,178 |
| `isotropic` | `large` | 12 | 49,958 | 0,279 | 0,56 % | 50,024 | 0,546 | 50,181 | 9,089 | 31,407 | 9,461 |
| `isotropic` | `xlarge` | 1 | 587,317 | 4,578 | 0,78 % | 589,588 | 8,269 | 590,243 | 41,107 | 348,340 | 197,869 |
| `isotropic` | `xlarge` | 3 | 341,642 | 0,818 | 0,24 % | 342,050 | 1,475 | 342,163 | 38,729 | 213,704 | 89,209 |
| `isotropic` | `xlarge` | 6 | 309,461 | 4,935 | 1,59 % | 306,708 | 8,641 | 314,313 | 40,387 | 190,594 | 78,480 |
| `isotropic` | `xlarge` | 9 | 295,509 | 0,699 | 0,24 % | 295,133 | 1,237 | 296,197 | 38,103 | 179,668 | 77,738 |
| `isotropic` | `xlarge` | 12 | 303,928 | 0,306 | 0,10 % | 303,931 | 0,612 | 304,203 | 38,452 | 187,287 | 78,189 |
| `anisotropic` | `base` | 1 | 7,403 | 0,047 | 0,64 % | 7,379 | 0,085 | 7,449 | 1,044 | 6,294 | 0,064 |
| `anisotropic` | `base` | 3 | 4,877 | 0,008 | 0,17 % | 4,876 | 0,016 | 4,885 | 1,033 | 3,782 | 0,062 |
| `anisotropic` | `base` | 6 | 4,209 | 0,004 | 0,09 % | 4,211 | 0,007 | 4,212 | 1,030 | 3,115 | 0,064 |
| `anisotropic` | `base` | 9 | 4,077 | 0,020 | 0,48 % | 4,086 | 0,036 | 4,091 | 1,024 | 2,988 | 0,066 |
| `anisotropic` | `base` | 12 | 4,062 | 0,018 | 0,45 % | 4,069 | 0,034 | 4,074 | 1,030 | 2,969 | 0,062 |
| `anisotropic` | `medium` | 1 | 27,584 | 0,119 | 0,43 % | 27,593 | 0,237 | 27,688 | 2,813 | 23,836 | 0,934 |
| `anisotropic` | `medium` | 3 | 16,228 | 0,032 | 0,20 % | 16,234 | 0,064 | 16,255 | 2,693 | 12,599 | 0,935 |
| `anisotropic` | `medium` | 6 | 13,328 | 0,051 | 0,38 % | 13,328 | 0,102 | 13,374 | 2,654 | 9,742 | 0,932 |
| `anisotropic` | `medium` | 9 | 13,009 | 0,132 | 1,02 % | 12,936 | 0,232 | 13,139 | 2,654 | 9,438 | 0,918 |
| `anisotropic` | `medium` | 12 | 13,087 | 0,018 | 0,13 % | 13,092 | 0,034 | 13,100 | 2,645 | 9,501 | 0,941 |
| `anisotropic` | `large` | 1 | 140,679 | 2,516 | 1,79 % | 139,908 | 4,852 | 143,133 | 9,993 | 103,643 | 27,043 |
| `anisotropic` | `large` | 3 | 74,085 | 0,403 | 0,54 % | 74,153 | 0,798 | 74,420 | 9,386 | 53,236 | 11,463 |
| `anisotropic` | `large` | 6 | 60,153 | 0,555 | 0,92 % | 60,414 | 1,014 | 60,518 | 9,235 | 41,559 | 9,359 |
| `anisotropic` | `large` | 9 | 59,183 | 0,176 | 0,30 % | 59,110 | 0,328 | 59,357 | 9,265 | 40,668 | 9,250 |
| `anisotropic` | `large` | 12 | 60,968 | 0,656 | 1,08 % | 60,895 | 1,306 | 61,581 | 9,455 | 42,205 | 9,308 |
| `anisotropic` | `xlarge` | 1 | 733,428 | 0,843 | 0,11 % | 733,600 | 1,659 | 734,115 | 41,802 | 496,177 | 195,449 |
| `anisotropic` | `xlarge` | 3 | 404,023 | 0,959 | 0,24 % | 403,608 | 1,778 | 404,968 | 39,952 | 275,113 | 88,958 |
| `anisotropic` | `xlarge` | 6 | 348,193 | 0,547 | 0,16 % | 348,103 | 1,082 | 348,711 | 39,539 | 230,259 | 78,396 |
| `anisotropic` | `xlarge` | 9 | 334,465 | 0,211 | 0,06 % | 334,346 | 0,368 | 334,672 | 39,652 | 217,383 | 77,429 |
| `anisotropic` | `xlarge` | 12 | 340,926 | 0,311 | 0,09 % | 341,078 | 0,563 | 341,127 | 39,866 | 223,000 | 78,060 |

*Interpretación (Tabla 4): Se observa una caída pronunciada hasta los 6 núcleos físicos (de 587,317 s a 309,461 s en `xlarge` isótropo) y una clara activación del umbral `HIPATIA_THERMAL_OMP_MIN_N = 512` a partir de `large` (donde `thermal` baja de 27,04 s a 9,38 s). El mejor tiempo global lo alcanza **9 hilos** (295,509 s en `xlarge` isótropo y 334,465 s en anisótropo), mientras que subir a 12 hilos empeora ligeramente por la contención SMT en unidades FP64 y ancho de banda DDR5.*

La Tabla 5 recoge los resultados consolidados de `3_MPI_Cpp` en 1 PC (`Torre`) bajo las cuatro configuraciones locales, junto con las filas reservadas para la ejecución distribuida en 2 PCs (`Torre + Portátil`).

**Tabla 5. Estadísticos de tiempo de ejecución de `3_MPI_Cpp` en 1 PC (`Torre`, $n = 3$) y 2 PCs (`Torre + Portátil`)**

| Cielo | Tamaño | Config (`r×h`) | Entorno | $\mu$ Total (s) | $\sigma$ (s) | $CV$ (%) | $P_{50}$ (s) | $IQR$ (s) | $P_{95}$ (s) | $\mu$ `view` (s) | $\mu$ `rad` (s) | $\mu$ `thermal` (s) |
| :--- | :--- | :---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `isotropic` | `base` | `1r×6h` | `1_PC_Torre` | 2,658 | 0,010 | 0,39 % | 2,661 | 0,020 | 2,666 | 1,035 | 1,558 | 0,065 |
| `isotropic` | `base` | `1r×12h` | `1_PC_Torre` | 2,610 | 0,009 | 0,34 % | 2,607 | 0,017 | 2,619 | 1,032 | 1,515 | 0,063 |
| `isotropic` | `base` | `2r×3h` | `1_PC_Torre` | 3,050 | 0,033 | 1,08 % | 3,068 | 0,058 | 3,070 | 1,080 | 1,902 | 0,067 |
| `isotropic` | `base` | `2r×6h` | `1_PC_Torre` | 2,941 | 0,037 | 1,26 % | 2,924 | 0,068 | 2,978 | 1,084 | 1,788 | 0,070 |
| `isotropic` | `base`–`xlarge` | `2r×6h` | `2_PCs_Torre_Portatil` | — | — | — | — | — | — | — | — | — |
| `isotropic` | `medium` | `1r×6h` | `1_PC_Torre` | 9,218 | 0,020 | 0,21 % | 9,214 | 0,039 | 9,237 | 2,671 | 5,608 | 0,938 |
| `isotropic` | `medium` | `1r×12h` | `1_PC_Torre` | 9,408 | 0,105 | 1,12 % | 9,466 | 0,185 | 9,471 | 2,635 | 5,837 | 0,937 |
| `isotropic` | `medium` | `2r×3h` | `1_PC_Torre` | 13,085 | 0,164 | 1,25 % | 13,147 | 0,309 | 13,202 | 2,812 | 9,300 | 0,972 |
| `isotropic` | `medium` | `2r×6h` | `1_PC_Torre` | 12,446 | 0,148 | 1,19 % | 12,459 | 0,296 | 12,575 | 2,814 | 8,669 | 0,964 |
| `isotropic` | `large` | `1r×6h` | `1_PC_Torre` | 48,277 | 0,281 | 0,58 % | 48,428 | 0,497 | 48,448 | 9,134 | 29,698 | 9,446 |
| `isotropic` | `large` | `1r×12h` | `1_PC_Torre` | 50,200 | 0,161 | 0,32 % | 50,173 | 0,318 | 50,353 | 9,159 | 31,613 | 9,428 |
| `isotropic` | `large` | `2r×3h` | `1_PC_Torre` | 84,068 | 0,855 | 1,02 % | 83,775 | 1,634 | 84,905 | 9,694 | 53,835 | 20,539 |
| `isotropic` | `large` | `2r×6h` | `1_PC_Torre` | 81,132 | 0,946 | 1,17 % | 80,928 | 1,859 | 82,040 | 9,525 | 51,434 | 20,172 |
| `isotropic` | `xlarge` | `1r×6h` | `1_PC_Torre` | 310,777 | 3,488 | 1,12 % | 309,366 | 6,534 | 314,212 | 40,721 | 191,792 | 78,265 |
| `isotropic` | `xlarge` | `1r×12h` | `1_PC_Torre` | 304,216 | 0,404 | 0,13 % | 304,266 | 0,803 | 304,560 | 38,323 | 187,382 | 78,512 |
| `isotropic` | `xlarge` | `2r×3h` | `1_PC_Torre` | 516,638 | 2,462 | 0,48 % | 515,362 | 4,400 | 519,065 | 40,609 | 324,236 | 151,793 |
| `isotropic` | `xlarge` | `2r×6h` | `1_PC_Torre` | 496,015 | 4,594 | 0,93 % | 496,275 | 9,177 | 500,054 | 40,419 | 311,956 | 143,640 |
| `anisotropic` | `base` | `1r×6h` | `1_PC_Torre` | 4,219 | 0,006 | 0,13 % | 4,221 | 0,011 | 4,224 | 1,031 | 3,126 | 0,063 |
| `anisotropic` | `base` | `1r×12h` | `1_PC_Torre` | 4,046 | 0,023 | 0,56 % | 4,036 | 0,042 | 4,068 | 1,025 | 2,956 | 0,064 |
| `anisotropic` | `base` | `2r×3h` | `1_PC_Torre` | 5,052 | 0,031 | 0,60 % | 5,052 | 0,061 | 5,079 | 1,090 | 3,897 | 0,065 |
| `anisotropic` | `base` | `2r×6h` | `1_PC_Torre` | 4,850 | 0,048 | 0,99 % | 4,861 | 0,094 | 4,888 | 1,101 | 3,682 | 0,067 |
| `anisotropic` | `base`–`xlarge` | `2r×6h` | `2_PCs_Torre_Portatil` | — | — | — | — | — | — | — | — | — |
| `anisotropic` | `medium` | `1r×6h` | `1_PC_Torre` | 13,297 | 0,012 | 0,09 % | 13,294 | 0,023 | 13,308 | 2,656 | 9,723 | 0,918 |
| `anisotropic` | `medium` | `1r×12h` | `1_PC_Torre` | 13,132 | 0,055 | 0,42 % | 13,116 | 0,107 | 13,186 | 2,641 | 9,562 | 0,930 |
| `anisotropic` | `medium` | `2r×3h` | `1_PC_Torre` | 18,840 | 0,127 | 0,68 % | 18,856 | 0,253 | 18,948 | 2,811 | 15,080 | 0,948 |
| `anisotropic` | `medium` | `2r×6h` | `1_PC_Torre` | 17,607 | 0,206 | 1,17 % | 17,584 | 0,410 | 17,799 | 2,778 | 13,861 | 0,968 |
| `anisotropic` | `large` | `1r×6h` | `1_PC_Torre` | 60,285 | 0,282 | 0,47 % | 60,306 | 0,562 | 60,531 | 9,278 | 41,663 | 9,344 |
| `anisotropic` | `large` | `1r×12h` | `1_PC_Torre` | 60,528 | 0,435 | 0,72 % | 60,282 | 0,758 | 60,955 | 9,281 | 41,931 | 9,316 |
| `anisotropic` | `large` | `2r×3h` | `1_PC_Torre` | 102,476 | 1,567 | 1,53 % | 101,677 | 2,811 | 104,021 | 9,810 | 72,170 | 20,496 |
| `anisotropic` | `large` | `2r×6h` | `1_PC_Torre` | 96,726 | 0,878 | 0,91 % | 97,147 | 1,597 | 97,297 | 9,777 | 67,004 | 19,945 |
| `anisotropic` | `xlarge` | `1r×6h` | `1_PC_Torre` | 348,939 | 1,092 | 0,31 % | 349,151 | 2,153 | 349,834 | 39,696 | 231,067 | 78,176 |
| `anisotropic` | `xlarge` | `1r×12h` | `1_PC_Torre` | 340,701 | 0,350 | 0,10 % | 340,769 | 0,689 | 340,987 | 39,512 | 223,185 | 78,004 |
| `anisotropic` | `xlarge` | `2r×3h` | `1_PC_Torre` | 589,443 | 2,569 | 0,44 % | 589,014 | 5,084 | 591,881 | 43,446 | 392,799 | 153,197 |
| `anisotropic` | `xlarge` | `2r×6h` | `1_PC_Torre` | 563,438 | 0,918 | 0,16 % | 563,882 | 1,667 | 564,032 | 42,319 | 377,069 | 144,049 |

*Interpretación (Tabla 5): En un mismo nodo (`1_PC_Torre`), ejecutar 2 procesos MPI (`2r×3h` o `2r×6h`) duplica el tráfico y la contención sobre el controlador de memoria DDR5 y la caché L3 frente a un único proceso con OpenMP (`1r×6h` o `1r×12h`), incrementando el tiempo en `xlarge` isótropo de 304,216 s (`1r×12h`) a 496,015 s (`2r×6h`).*

La Tabla 6 reserva la estructura estadística para los resultados definitivos de `4_GPU_Cpp` tras su reejecución bajo `-std=c++14`.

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

*Interpretación (Tabla 6): Permitirá cuantificar la ventaja de cuBLAS FP64 en `rad` al crecer el tamaño del distrito (`large`/`xlarge`) frente a la baja ocupación en `base`, las transferencias PCIe y la compilación JIT.*

---

### 5.2 Estudio de Casos (Tema 4: Evaluación del Rendimiento)

A partir de los datos consolidados en `benchmarks/results/` y las gráficas regeneradas en `benchmarks/plots/` mediante `benchmarks/scripts/generate_plots.py`, se analizan los cuatro casos de estudio del Tema 4.

#### Caso 1: Descomposición temporal $T = T_{\text{PROC}} + T_{\text{COM}} + T_{\text{IDLE}}$ y modelo de red

El tiempo total de ejecución se descompone en cómputo útil ($T_{\text{PROC}}$), comunicación ($T_{\text{COM}}$) y tiempo ocioso por desbalanceo ($T_{\text{IDLE}}$). En `2_OpenMP_Cpp`, el tiempo corresponde casi íntegramente a $T_{\text{PROC}}$, dominado por `rad` (alrededor del 60–66 % en `xlarge`) y por `thermal` (~23–26 % en `xlarge`), mientras que `view` supone ~11–13 %. En `3_MPI_Cpp` sobre 1 PC (`2r×3h` y `2r×6h`), el incremento respecto a `1r×6h` / `1r×12h` no proviene de la red, sino de la contención por el ancho de banda DDR5 al duplicar matrices en RAM. Cuando se incorporen las mediciones de 2 PCs (`Torre + Portátil`), el término de red seguirá el modelo $T_{\text{COM}} = \text{latencia} + L \cdot T_{\text{TR}}$ junto con $T_{\text{IDLE}}$ derivado de la asimetría entre nodos.

**Figura 5. Desglose temporal por fases (`view`, `rad`, `thermal`) en cielo isótropo**

![Desglose de fases en cielo isótropo](benchmarks/plots/07_desglose_fases_isotropic.png)

*Interpretación (Figura 5): Muestra el peso dominante de `rad` y `thermal` en escalas `large` y `xlarge` bajo cielo isótropo, así como la reducción de `thermal` al activarse OpenMP por encima de 512 celdas.*

**Figura 6. Desglose temporal por fases (`view`, `rad`, `thermal`) en cielo anisótropo**

![Desglose de fases en cielo anisótropo](benchmarks/plots/07_desglose_fases_anisotropic.png)

*Interpretación (Figura 6): Confirma que en el modelo anisótropo propio del departamento la fase `rad` absorbe una proporción aún mayor del cómputo total, reforzando la rentabilidad de paralelizar la Rama A.*

#### Caso 2: Speedup algorítmico frente a speedup absoluto, SMT y ancho de banda DDR5

Se distinguen el **speedup algorítmico** ($S_N = T_{1,\text{C++}} / T_N$, frente a `1_Secuencial_Cpp`) y el **speedup absoluto** ($S_N = T_{0,\text{Python}} / T_N$, frente a `0_Secuencial_Python`). En `2_OpenMP_Cpp`, el speedup algorítmico alcanza **2,06×** en `xlarge` isótropo con **9 hilos** (`608,922 s` $\rightarrow$ `295,509 s`) y **2,29×** en `xlarge` anisótropo (`767,217 s` $\rightarrow$ `334,465 s`), llegando a **2,45×** en `large` anisótropo con 9 hilos. Hasta 6 hilos, los hilos ocupan los 6 núcleos físicos dedicados del `i5-12400F`; entre 6 y 9 hilos se logra una mejora marginal adicional (~4 %), pero al pasar a **12 hilos** el tiempo empeora ligeramente (`303,928 s` en `xlarge` isótropo y `340,926 s` en anisótropo) debido a la contención de hilos lógicos SMT sobre las mismas unidades FP64 y la saturación del ancho de banda DDR5 al operar sobre matrices superiores a 1 GB.

**Figura 7. Comparativa de speedup absoluto y speedup algorítmico**

![Speedup absoluto y algorítmico](benchmarks/plots/08_speedup_absoluto_algoritmico.png)

*Interpretación (Figura 7): Evidencia un régimen claramente sublineal en el speedup algorítmico (≈2,0–2,45×) y un speedup absoluto moderado frente a Python porque NumPy delega `rad` en OpenBLAS multihilo.*

#### Caso 3: Eficiencia computacional ($E_N$), Paralelabilidad ($P$) y Ley de Amdahl / Gustafson

La eficiencia computacional ($E_N = S_N / N$) en `2_OpenMP_Cpp` desciende desde ~0,55–0,65 con 3 hilos hasta **0,33–0,40** con 6 hilos y **0,17–0,20** con 12 hilos. Evaluando la **paralelabilidad** ($P_{\text{metric}} = TP_1 / TP_N$, comparando `2_OpenMP_Cpp` con $N$ hilos frente a `2_OpenMP_Cpp` con 1 hilo), se ajusta la fracción secuencial efectiva $S$ de la Ley de Amdahl ($S_N \le \frac{1}{S + (1-S)/N}$): en cielo isótropo, $S$ disminuye de **0,548** (`base`, cota $1/S = 1{,}83\times$) a **0,438** (`large`, cota $2{,}28\times$), y en anisótropo de **0,508** (`base`, cota $1{,}97\times$) a **0,382** (`large`, cota $2{,}62\times$), confirmando el **efecto Gustafson** (la carga paralela crece más rápido que las sobrecargas fijas). En `xlarge`, $S$ repunta ligeramente (**0,474** isótropo, **0,416** anisótropo) por la saturación de memoria DDR5. En `3_MPI_Cpp` local, añadir un segundo *rank* produce $P_{\text{metric}} < 1$ por contención de memoria.

**Figura 8. Eficiencia computacional ($E_N = S_N / N$) en OpenMP y MPI**

![Eficiencia OpenMP y MPI](benchmarks/plots/09_eficiencia.png)

*Interpretación (Figura 8): Muestra la caída progresiva de eficiencia en OpenMP al activar Hyper-Threading y la penalización de eficiencia en MPI local al duplicar procesos sobre un mismo nodo.*

**Figura 9. Paralelabilidad ($P = TP_1 / TP_N$) en OpenMP y MPI**

![Paralelabilidad OpenMP y MPI](benchmarks/plots/10_paralelabilidad.png)

*Interpretación (Figura 9): Confirma crecimiento monótono en OpenMP hasta 9 hilos y degradación ($P < 1$) al pasar a 2 *ranks* en `3_MPI_Cpp` sobre un único nodo.*

**Figura 10. Ajuste experimental a las curvas de la Ley de Amdahl**

![Curvas de Amdahl](benchmarks/plots/11_amdahl_curvas.png)

*Interpretación (Figura 10): Ilustra el desplazamiento hacia arriba de la cota asintótica $1/S$ entre `base` y `large` (efecto Gustafson) y el techo impuesto por el ancho de banda de memoria en `xlarge`.*

#### Caso 4: Variabilidad y dispersión entre repeticiones

En todas las implementaciones medidas en `Torre` (`0_Secuencial_Python`, `1_Secuencial_Cpp`, `2_OpenMP_Cpp` y `3_MPI_Cpp` local), la dispersión entre repeticiones es mínima: el coeficiente de variación $CV$ se sitúa por debajo del **1,6 %** en la práctica totalidad de configuraciones (con valores típicos entre 0,10 % y 0,80 %, y un máximo puntual de 3,37 % en `1_Secuencial_Cpp` `large` isótropo), validando la estabilidad de $\mu$ y $P_{50}$. Este apartado se completará con el análisis de cola ($IQR$ y $P_{95}$) de `4_GPU_Cpp` (efecto *warm-up*/JIT) y `3_MPI_Cpp` en 2 PCs cuando finalicen sus baterías.

**Figura 11. Diagramas de cajas (boxplots) de dispersión entre repeticiones**

![Boxplots de dispersión](benchmarks/plots/04_boxplots_dispersion.png)

*Interpretación (Figura 11): Verifica la reproducibilidad y estrecha variabilidad de las mediciones en CPU local a lo largo de todas las escalas y configuraciones.*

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
No requiere compilación. Se valida desde la raíz mediante:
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
set OMP_NUM_THREADS=9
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

1. **Alineación física y matemática con las dependencias del simulador:** el análisis mediante grafos de dependencias demuestra que `view` y `rad` admiten paralelismo de datos de grano grueso (entre celdas y horas), mientras que la recurrencia temporal de la convolución CTF en `thermal` prohíbe paralelizar el bucle horario exterior y obliga a aplicar descomposición espacial de grano fino dentro de cada paso temporal con control de granularidad (`HIPATIA_THERMAL_OMP_MIN_N = 512`).
2. **Rigor numérico y fidelidad al modelo del Departamento de Termodinámica:** todas las versiones respetan estrictamente las ecuaciones propias del **Departamento de Termodinámica** (tanto bajo cielo isótropo como bajo el modelo anisótropo implementado en `0_Secuencial_Python`) y mantienen doble precisión (`double`, FP64) en las acumulaciones críticas para superar los **19/19 checks** de validación en todas las escalas.
3. **Estandarización y portabilidad en C++14:** todas las implementaciones nativas compilan bajo `-std=c++14` utilizando OpenMP como única directiva de paralelismo en CPU, junto con MS-MPI y CUDA.
4. **Rendimiento real consolidado en nodo único:** con los datos medidos bajo `-std=c++14`, `2_OpenMP_Cpp` con **9 hilos** obtiene el mejor tiempo global (`295,509 s` en `xlarge` isótropo y `334,465 s` en anisótropo, con un speedup algorítmico de hasta **2,45×** en `large` anisótropo), demostrando que sobrepasar los núcleos físicos hacia 12 hilos SMT satura las unidades FP64 y el ancho de banda DDR5, y que duplicar procesos MPI en un solo nodo penaliza por contención de memoria. Las conclusiones definitivas sobre aceleración heterogénea (`4_GPU_Cpp`) y escalado multinodo (`3_MPI_Cpp` en 2 PCs) se completarán al finalizar sus respectivas baterías pendientes.
