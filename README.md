# Práctica de optimización y orquestación de Hipatia

La práctica está dividida deliberadamente en código fijo y código modificable.

```text
Capturas -> infrastructure/input_loader.py
                       |
                       v
             student/execution.py
               /              \
     geometría -> radiación    térmico
               \              /
                       v
             infrastructure/validation.py
```

## Qué puede modificar el alumnado

Dentro del código suministrado, el alumnado puede modificar únicamente
`practice/student/`. Esta carpeta contiene los puntos de integración:

- `geometry_model.py`: frontera del modelo geométrico.
- `radiation_model.py`: frontera del modelo de radiación de onda corta.
- `thermal_model.py`: adaptador entre el corrector y el modelo térmico.
- `execution.py`: orden de ejecución, paralelización o distribución.

El alumnado puede añadir carpetas propias, como `src/` o `cpp/`, para las
implementaciones en C/C++ y los archivos de compilación y ejecución. El código
fuente de la entrega se recoge en `practice/student/` y en las carpetas que se
hayan añadido.

Las funciones públicas y los tipos de retorno definidos en
`infrastructure/contracts.py` forman el contrato con el corrector. El código
inicial es una implementación Python secuencial válida. Puede sustituirse por
una integración con C/C++, incluyendo la exportación de `District`, siempre que
se conserve ese contrato al devolver los resultados.

Geometría y radiación constituyen una rama ordenada: radiación consume el
`District` enriquecido por geometría. El modelo térmico recibe una entrada
independiente y puede ejecutarse simultáneamente con la rama anterior.

## Dónde están los modelos matemáticos

Las implementaciones Python de `modules/` son la referencia oficial y deben
conservarse intactas:

- `modules/hipatia_view/`: modelo geométrico.
- `modules/hipatia_rad/`: modelo de radiación de onda corta.
- `modules/hipatia_thermal/`: modelo térmico y su bucle anual.

Los ficheros de `practice/student/` son adaptadores y puntos de orquestación.
Pueden sustituirse por puentes hacia C/C++, pero no contienen ya el cálculo
térmico completo.

## Qué no debe modificarse

`practice/infrastructure/` se encarga de:

1. Leer las capturas y reconstruir las entradas.
2. Llamar una sola vez a `student.execution.execute_models`.
3. Recoger los tres resultados.
4. Compararlos con las referencias oficiales.
5. Emitir un informe de corrección independiente de la implementación.

La validación no acepta resultados escritos por el código del alumno: examina
los objetos devueltos por el contrato y las referencias oficiales.

## Ejecución

Desde la raíz del proyecto y dentro un entorno Python 3.11 o 3.12:

```powershell
python -m practice.run_practice
```

Para ejecutar Rad y Thermal con cielo anisótropo:

```powershell
python -m practice.run_practice --sky-model anisotropic
```

Para estudiar el rendimiento y la escalabilidad en función del tamaño del problema (`base`, `medium`, `large`, `xlarge`):

```powershell
python -m practice.run_practice --problem-size medium
python -m practice.run_practice --sky-model anisotropic --problem-size large
```

| Nivel (`--problem-size`) | Celdas urbanas ($N$) | Parches ($P$, resolución) | Pasos horarios ($T$) | Celdas térmicas ($N_{\text{th}}$) | Propósito principal |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `base` *(por defecto)* | $1.416$ ($1\times$) | $2.282$ (`high`) | $8.760$ | $61$ ($1\times$) | Validación oficial contra las referencias exactas (`details.npz` y CSVs). |
| `medium` | $2.832$ ($2\times$) | $4.652$ (`super-high`) | $8.760$ | $305$ ($5\times$) | Punto de transición donde el paralelismo amortiza la sobrecarga de comunicación/creación. |
| `large` | $5.664$ ($4\times$) | $9.362$ (`ultra`) | $8.760$ | $1.220$ ($20\times$) | Evaluación de escalabilidad (Ley de Gustafson) y aceleración en GPU. |
| `xlarge` | $11.328$ ($8\times$) | $21.242$ (`extreme`) | $8.760$ | $3.050$ ($50\times$) | Prueba de estrés de memoria, caché y balanceo dinámico de carga. |

La opción `--sky-model` selecciona ambos modelos: `isotropic` usa cielo
isótropo en Rad y Thermal; `anisotropic` usa `anisotropic-perez` en Rad y las
entradas anisótropas de Thermal. La geometría es común y las dos ramas siguen
siendo independientes. El validador selecciona las referencias del caso elegido.

El informe de corrección se guarda por defecto en
`practice/outputs/report.json`. La plantilla no incluye cronómetros ni métricas
de rendimiento: decidir qué regiones medir y calcular speedup, eficiencia y
otras métricas forma parte del trabajo del alumnado.

## Datos incluidos en la distribución

- Entrada geométrica compacta: `data/geometry/district.before_view.zip`.
- Entradas térmicas: `data/thermal/<modelo>/input/`.
- Referencias geométricas: `data/references/geometry/`.
- Referencia radiativa: `data/references/radiation/global_irradiance.csv`.
- Referencia radiativa anisótropa: `data/references/radiation/anisotropic/global_irradiance.csv`.
- En el caso base, `energy_balance.json` contiene los seis términos esperados
  del balance anual en MWh de cada cielo.
- Para `medium`, `large` y `xlarge`, las referencias geométricas están en
  `data/references/<tamaño>/geometry/` y las radiativas en
  `data/references/<tamaño>/radiation/<cielo>/`.
- Referencias térmicas: `data/thermal/<modelo>/expected/`.

La entrada geométrica contiene directamente el `District` posterior al
preprocesamiento y anterior a Hipatia View. No se incluyen geometría bruta,
factorías de importación, visualizaciones ni estados intermedios innecesarios.
Los conjuntos térmicos solo conservan las matrices consumidas por el modelo.

## Validación de resultados

Una ejecución completa correcta produce 19 comprobaciones: tres geométricas,
seis radiativas y diez térmicas. Se exigen formas exactas, índices coherentes y
valores reales finitos; también se comprueban las componentes radiativas,
métricas mensuales y anuales, suma global y coherencia del balance energético.

Los ficheros `details.npz` y `details.json` de cada carpeta de referencias
geométricas o radiativas amplían las salidas de modelo completo, con precisión
numérica y checksum SHA-256. El caso base conserva sus CSV. En los tamaños
mayores el validador compara todos los valores por bloques de celdas con
las referencias numéricas del tamaño y cielo correspondientes. Comprueba
los identificadores, las horas, la geometría, las componentes y métricas
radiativas, y los seis términos del balance en MWh. Las referencias térmicas
se comparan con las diez salidas esperadas del cielo elegido, reutilizando
el caso base por cada bloque térmico independiente.

El corrector lee las referencias oficiales con `allow_pickle=False`. La
corrección de las entregas se realiza con la copia del corrector y de las
referencias que custodia el profesorado.

La comparación radiativa de precisión completa utiliza `atol=1e-4 W/m²` y
`rtol=1e-6`. En el CSV de un decimal se añade el margen de cuantización de
`0,05 W/m²`. El balance usa `atol=0,05 MWh` y `rtol=1e-6`. Las salidas térmicas
usan `atol=1e-8` y `rtol=1e-9`; la convergencia debe coincidir exactamente y los
contadores deben ser enteros entre 1 y 100, con diferencia máxima de una
iteración respecto a la referencia. Los contadores pueden representarse como
flotantes integrales para facilitar la interoperabilidad con C/C++.

Las entradas térmicas y sus referencias deben contener todas las matrices
obligatorias con formas y tipos coherentes. Un checksum válido no sustituye
estas comprobaciones. El informe JSON no admite `NaN` ni infinitos.

La lógica matemática de Hipatia, incluida la térmica, se conserva. Las
comprobaciones certifican equivalencia con el algoritmo suministrado, no una
revisión o corrección de su formulación física.

## Alternativas en CPU y GPU

Estudie qué partes de los modelos o qué modelos completos pueden ejecutarse
en GPU. Cuando disponga de hardware compatible, implemente las alternativas
que considere adecuadas y compárelas con CPU paralela. Puede explorar también
ejecución híbrida CPU-GPU, distribución entre equipos y otros repartos de
recursos, conservando los contratos y el mismo validador.

Documente cada decisión y compare la versión secuencial nativa, CPU paralela
y las variantes GPU o híbridas desarrolladas. Distinga el tiempo de los
núcleos del tiempo completo con transferencias CPU-GPU, preparación,
sincronización y recolección de resultados. Espere a que el trabajo GPU
termine antes de detener las medidas. No se presupone que la GPU sea más
rápida: explique también los resultados desfavorables. Si no dispone de GPU,
justifique la limitación y compare otras alternativas accesibles sin presentar
estimaciones como mediciones.

