# Modelo de identificación de voz para la asistencia automatizada

Este documento es la especificación completa del proyecto de entrenamiento y evaluación del modelo. Se puede entregar tal cual a Claude Code con la instrucción: «Construye lo que describe este archivo». El proyecto debe quedar listo para que, cuando lleguen las grabaciones de la página de enrolamiento, solo haya que copiarlas a una carpeta y ejecutar un comando.

## 1. Objetivo

Construir un proyecto en Python que, a partir de las grabaciones de voz de los compañeros, entrene un modelo propio capaz de decir quién habló al responder «presente», con una decisión de tres posibles resultados: marcar presente, pedir que se repita la llamada, o no marcar nada. Además, debe permitir medir qué tan bien funciona, primero con una sesión de grabaciones de prueba y luego con una toma de asistencia real en el aula.

## 2. Datos de entrada

La carpeta `datos/grabaciones/` recibe tal cual la carpeta `grabaciones/` que genera la página de enrolamiento:

```
datos/grabaciones/
├── sesion1/                      # entrenamiento
│   └── apellido_nombre/
│       ├── presente_01.wav ... presente_08.wav
│       ├── frase_01.wav, frase_02.wav
│       ├── nombre_01.wav, nombre_02.wav
│       ├── descartadas/          # se ignora siempre
│       └── metadatos.json
└── sesion2/                      # prueba (otro día)
```

Datos adicionales opcionales:

- `datos/desconocidos/`: audios `.wav` de voces no inscritas, risas, conversaciones y ruido de aula. Si hay suficientes, el modelo aprende una clase «desconocido».
- `datos/ruido_aula/`: audios `.wav` de ruido de fondo del salón, usados para el aumento de datos.
- `datos/prueba_aula/`: la grabación continua de la asistencia en el aula, hecha con el celular de Renzo y copiada a mano a esta carpeta (no pasa por la página de enrolamiento). Puede venir en `.m4a`, `.mp3`, `.aac`, `.ogg`, `.opus`, `.amr` o `.wav`. Solo se usa para probar, nunca para entrenar.

Formato esperado de los audios: WAV, mono, 16 kHz, 16 bits. Si llega otro formato, el proyecto lo convierte al cargarlo y avisa.

El nombre de la carpeta de cada estudiante es su identificador. Además existe `datos/estudiantes.csv` con la lista oficial del salón (columnas `id`, `apellidos`, `nombres`, `apellido1` y `apellido2`); el `id` coincide con el nombre de la carpeta. Sirve para saber qué estudiantes del salón no tienen grabaciones. Solo una parte del salón grabó su voz. El archivo `metadatos.json` puede traer el identificador anónimo del dispositivo (`dispositivo_id`); si no existe, se usa «desconocido».

## 3. Reglas de diseño que no se pueden romper

- **Sin fuga de datos.** El aumento de datos se aplica solo al conjunto de entrenamiento. Validación, sesión 2 y la toma del aula nunca se aumentan ni se usan para entrenar.
- **Todo es reproducible.** Una semilla en la configuración controla las particiones y el aumento.
- **Todo en local.** No se envía ningún audio ni huella a servicios externos. Lo único que se descarga de internet es el modelo base de voz, una sola vez, y después funciona sin conexión.
- **Datos biométricos protegidos.** Incluir un `.gitignore` que excluya `datos/`, `salidas/` y los `.wav` y `.joblib`, para no subirlos por accidente a un repositorio.
- **La decisión no se ajusta mirando la prueba final.** Los umbrales se calibran con validación o con la sesión 2, nunca con la toma del aula.
- **Mensajes, reportes y documentación en español neutro, con tildes y signos correctos.**
- **Costo cero.** Solo software libre y gratuito.

## 4. Tecnología

| Parte | Elección | Motivo |
| --- | --- | --- |
| Lenguaje | Python 3.10 o superior | Es el mismo que usará el panel de asistencia |
| Embeddings de voz | ECAPA-TDNN preentrenado de SpeechBrain (`speechbrain/spkrec-ecapa-voxceleb`), con salida de 192 dimensiones | Es un modelo base probado para reconocer hablantes, gratuito y que funciona bien con pocas muestras por persona |
| Clasificador propio | scikit-learn (regresión logística por defecto; también SVM y red MLP) | Se entrena en segundos en una laptop sin tarjeta gráfica |
| Audio | `soundfile`, `librosa`, `scipy` | Carga, recorte y filtrado |
| Alternativa ligera | Extractor basado en MFCC | Solo sirve para probar el flujo completo sin descargar el modelo base; no se usa para resultados reales |
| Conversión de audio de celular | `ffmpeg` (programa gratuito, se instala aparte del entorno de Python) | Los celulares graban en `.m4a` u otros formatos comprimidos que hay que convertir a WAV de 16 kHz, mono |
| Configuración | Archivo `config.yaml` | Todos los parámetros en un solo lugar |

Dependencias: `numpy`, `scipy`, `scikit-learn`, `pandas`, `soundfile`, `librosa`, `joblib`, `pyyaml`, `tqdm`, `matplotlib`, `torch`, `torchaudio`, `speechbrain`.

Por qué un modelo base más un clasificador propio: con unas 12 grabaciones por persona, una red entrenada desde cero aprende mal. El modelo base ya sabe distinguir voces y el clasificador propio aprende a quién corresponde cada voz del grupo. Sigue siendo un modelo entrenado con las voces de los compañeros. Como mejora opcional futura, se puede afinar el modelo base con las grabaciones del grupo.

## 5. Estructura del proyecto

```
modelo_asistencia/
├── README.md                    # instrucciones de uso en español
├── requirements.txt
├── config.yaml
├── .gitignore
├── datos/                       # se llena con las grabaciones
├── salidas/                     # modelo, métricas y caché (se crea sola)
├── asistencia/
│   ├── __init__.py
│   ├── config.py                # carga de config.yaml y rutas
│   ├── audio.py                 # carga, recorte de silencio y validación
│   ├── aumento.py               # ruido, eco, voces de fondo, filtros, volumen
│   ├── embeddings.py            # extractores: ecapa y mfcc
│   ├── datos.py                 # manifiesto y partición entrenamiento/validación
│   ├── clasificador.py          # entrenamiento, calibración y regla de decisión
│   └── metricas.py              # exactitud, falsos aceptados/rechazados, matrices
├── preparar_datos.py
├── entrenar.py
├── calibrar.py
├── evaluar.py
├── segmentar_asistencia.py
├── predecir.py
└── pruebas/
    ├── generar_voces_sinteticas.py
    └── probar_todo.py           # prueba de humo de todo el flujo
```

## 6. Configuración (`config.yaml`)

Las rutas relativas se calculan desde la carpeta del archivo. Parámetros y valores por defecto:

| Sección | Parámetro | Valor por defecto | Para qué sirve |
| --- | --- | --- | --- |
| `audio` | `frecuencia_hz` | 16000 | Frecuencia de trabajo |
| `audio` | `recortar_silencio` | true | Recorta el silencio sobrante antes de analizar |
| `audio` | `margen_s` | 0.3 | Margen que se conserva antes y después de la voz |
| `audio` | `umbral_silencio_db` | 35 | Qué tan por debajo del pico se considera silencio |
| `audio` | `largo_minimo_s` | 0.5 | Los audios más cortos se rellenan con silencio |
| `rutas` | `grabaciones`, `sesion_entrenamiento`, `sesion_prueba`, `desconocidos`, `ruido_aula`, `salidas` | `datos/grabaciones`, `sesion1`, `sesion2`, `datos/desconocidos`, `datos/ruido_aula`, `salidas` | Ubicaciones |
| `embeddings` | `backend` | `ecapa` | `ecapa` o `mfcc` (solo pruebas) |
| `embeddings` | `dispositivo` | `auto` | `auto` (usa la tarjeta gráfica si existe y, si no, la CPU), `cpu` o `cuda` |
| `aumento` | `copias_por_audio` | 4 | Copias aumentadas por cada audio de entrenamiento |
| `aumento` | `ganancia_db` | [-10, 6] | Rango de cambio de volumen |
| `aumento` | `prob_reverberacion`, `rt60_s` | 0.5, [0.2, 0.8] | Eco de salón |
| `aumento` | `prob_filtro_dispositivo` | 0.5 | Simula micrófonos de celulares distintos |
| `aumento` | `prob_ruido`, `snr_ruido_db` | 0.8, [5, 25] | Ruido de fondo |
| `aumento` | `prob_voces_fondo`, `snr_voces_db`, `voces_fondo` | 0.5, [5, 20], [2, 4] | Voces de otros compañeros a bajo volumen |
| `clasificador` | `tipo` | `logreg` | `logreg`, `svm` o `mlp` |
| `validacion` | `clips_por_estudiante` | 2 | Tomas de «presente» reservadas para validar |
| `decision` | `falsos_aceptados_max` | 0.01 | Tasa máxima de asistencia falsa al calibrar |
| `decision` | `min_desconocidos` | 10 | Mínimo de audios para crear la clase «desconocido» |
| `decision` | `margen_candidatos` | 0.15 | Diferencia mínima de probabilidad entre el mejor candidato y el siguiente cuando varios estudiantes comparten el apellido llamado (valor inicial, a calibrar) |
| (raíz) | `semilla` | 42 | Semilla de reproducibilidad |

El proyecto funciona igual sin tarjeta gráfica y con NVIDIA. El entrenamiento del clasificador siempre corre en la CPU. Si se pide `cuda` y no hay tarjeta, el programa vuelve a la CPU con un aviso en español. Los perfiles de ejecución se explican en la sección 8.7 de `contexto_sistema_asistencia.md`.

## 7. Módulos

### `audio.py`

- Cargar un WAV como arreglo de números a 16 kHz, mono; si el archivo trae otra frecuencia o más canales, convertirlo.
- Recortar el silencio sobrante dejando el margen configurado, y rellenar con silencio si el audio queda más corto que el largo mínimo.
- Función de información de un archivo: frecuencia, canales, duración, nivel de volumen en decibelios y porcentaje de muestras saturadas.
- El mismo preprocesamiento se aplica siempre en entrenamiento, validación, prueba y uso real.

### `aumento.py`

Funciones que reciben un audio y devuelven una versión modificada, combinadas al azar según las probabilidades de la configuración:

- cambio de volumen;
- reverberación simulada: respuesta de eco generada con ruido que decae exponencialmente según un tiempo RT60 aleatorio;
- filtro paso banda con cortes aleatorios, para imitar micrófonos de celulares distintos;
- ruido de fondo (ruido blanco, rosa o, si existe, fragmentos de `datos/ruido_aula/`) a una relación señal-ruido aleatoria;
- voces de fondo: mezcla de entre 2 y 4 fragmentos de **otros** estudiantes a bajo volumen. Nunca se mezcla la voz del propio estudiante.

### `embeddings.py`

- Extractor `ecapa`: carga el modelo de SpeechBrain desde `salidas/modelos_base/` (descarga la primera vez) y devuelve un vector de 192 dimensiones por audio. Debe soportar tanto `speechbrain.inference.speaker` como la ruta antigua `speechbrain.pretrained` según la versión instalada.
- Extractor `mfcc`: promedio y desviación de coeficientes MFCC más desviación de sus deltas. Solo para probar el flujo.
- Ambos tienen la misma interfaz: reciben un audio y devuelven un vector.

### `datos.py`

- Recorrer `datos/grabaciones/<sesion>/<estudiante>/*.wav` ignorando la subcarpeta `descartadas/` y producir una tabla con: ruta, sesión, estudiante, tipo (`presente`, `frase` o `nombre`), índice y dispositivo.
- Partición: por cada estudiante, reservar `clips_por_estudiante` tomas de tipo «presente» al azar como validación; el resto es entrenamiento. Si un estudiante tiene muy pocas tomas (menos de 4 más las reservadas), no se reserva ninguna y se avisa.
- Cargar los audios de `datos/desconocidos/` como clase aparte (`__desconocido__`), con 80 % para entrenar y 20 % para validar.

### `clasificador.py`

- `crear_clasificador`: construye un `Pipeline` de scikit-learn con estandarización, normalización L2 y el clasificador elegido (con probabilidades).
- Clase `ModeloAsistencia`, que se guarda completa en un archivo `.joblib` e incluye: lista de clases, el pipeline, los centroides normalizados de cada clase (promedio de sus vectores), los umbrales calibrados y la configuración de embeddings y audio usada. Métodos:
  - probabilidades por clase para un vector;
  - similitud de coseno con el centroide de cada clase;
  - decisión (sección 9).
- Función de decisión por lotes, usada tanto en entrenamiento como en evaluación, para que haya una sola regla en todo el proyecto.
- Función de calibración de umbrales (sección 10).

### `metricas.py`

Recibe una tabla con tres columnas por audio: la verdad (estudiante real o vacío si era una voz no inscrita), el estudiante que marcó el sistema (o vacío) y la decisión tomada. Calcula:

| Métrica | Definición |
| --- | --- |
| Exactitud de identificación | Porcentaje de audios de estudiantes inscritos que el sistema marcó con el estudiante correcto |
| Falsos aceptados | Audios en los que el sistema marcó a alguien que no era quien habló (incluye voces no inscritas); se informa como porcentaje del total |
| Falsos rechazados | Audios de estudiantes inscritos que quedaron como «desconocido» |
| Repeticiones pedidas | Porcentaje de audios con decisión «repetir» |

Además: matriz de confusión, tabla de exactitud por estudiante (de peor a mejor) y desglose por cualquier columna de grupo, como dispositivo o zona del aula.

## 8. Scripts y comandos

Todos aceptan `--config` para indicar otro archivo de configuración y escriben mensajes de progreso en español.

| Comando | Qué hace | Salidas |
| --- | --- | --- |
| `python preparar_datos.py` | Revisa las grabaciones antes de entrenar (ver abajo) | `salidas/manifiesto_<sesion>.csv` y `salidas/reporte_datos.txt` |
| `python entrenar.py` | Entrena el modelo con la sesión de entrenamiento y lo valida | `salidas/modelo.joblib`, `salidas/metricas_validacion.json`, `salidas/matriz_confusion_validacion.csv` |
| `python calibrar.py --sesion sesion2` | Recalibra los umbrales con otra sesión, sin volver a entrenar | `salidas/modelo.joblib` actualizado y un informe de calibración |
| `python evaluar.py ...` | Mide el modelo con una sesión o con una toma del aula etiquetada | Carpeta `salidas/evaluacion_<nombre>/` con resultados, resumen y matrices |
| `python segmentar_asistencia.py audio.wav` | Corta una grabación larga de la asistencia en segmentos y genera la plantilla de etiquetado | Carpeta de segmentos y `verdad_plantilla.csv` |
| `python predecir.py audio.wav --llamado id1,id2` | Decide sobre un solo audio | Resultado en formato JSON en pantalla |

### `preparar_datos.py`

Escanea las sesiones y revisa cada archivo. Debe reportar, en lenguaje claro:

- cantidad de estudiantes y de tomas por estudiante, marcando a quienes no tienen las 12 esperadas (8 «presente», 2 frase, 2 nombre);
- estudiantes de `datos/estudiantes.csv` que no tienen carpeta de grabaciones (sin huella de voz) y carpetas que no aparecen en la lista (probable error al escribir el nombre);
- audios con frecuencia distinta de 16 kHz o con más de un canal (se convertirán);
- duraciones fuera de rango (presente de 0,4 a 4 s, frase de 2 a 10 s, nombre de 1 a 6 s);
- audios con volumen demasiado bajo o con más de 1 % de muestras saturadas;
- aviso de efecto dispositivo si cada estudiante tiene un dispositivo distinto.

No modifica ningún archivo original.

### `entrenar.py`

1. Cargar configuración, extractor de embeddings y datos de la sesión de entrenamiento; si no hay datos, mostrar un mensaje que explique dónde copiarlos.
2. Particionar en entrenamiento y validación (opción `--usar-todo` para entrenar con todo, pensada para el modelo final una vez que los umbrales estén ajustados).
3. Cargar y preprocesar cada audio una sola vez.
4. Generar los vectores del conjunto de entrenamiento: el audio original más `copias_por_audio` copias aumentadas, con las voces de fondo tomadas de otros estudiantes.
5. Entrenar el clasificador; si hay audios desconocidos suficientes, incluir la clase `__desconocido__`.
6. Calcular los vectores de validación (sin aumentar), calibrar umbrales y calcular métricas de validación.
7. Guardar el modelo y los reportes. Mostrar un resumen final con exactitud, falsos aceptados, falsos rechazados y repeticiones.

Opciones útiles: `--backend` para sobrescribir el extractor, `--copias` para sobrescribir las copias de aumento.

### `calibrar.py`

Carga el modelo existente, calcula vectores de la sesión indicada (sin aumentar), recalcula los umbrales con la regla de la sección 10 y guarda el modelo actualizado conservando el anterior como copia. Sirve porque la validación del entrenamiento tiene muy pocos audios por estudiante y los umbrales que salen de ahí son provisionales.

### `evaluar.py`

Dos modos de uso:

1. **Por sesión:** `python evaluar.py --sesion sesion2`. Cada audio de la carpeta es una prueba; la verdad es el nombre de su carpeta. Por defecto solo usa los tipos `presente` y `nombre` (opción `--tipos` para cambiarlos). Con `--desconocidos-prueba carpeta` se agregan voces no inscritas, cuya verdad es «ninguno».
2. **Por toma del aula:** `python evaluar.py --csv verdad.csv`. El CSV tiene las columnas `archivo`, `estudiante_verdad` y, opcionalmente, `llamado` (uno o varios identificadores separados por `;` cuando se llamó por apellido), `zona` y `dispositivo`. En `estudiante_verdad`: el identificador del estudiante, `ninguno` si fue una persona sin huella de voz (aunque esté en la lista del salón), una voz no inscrita o ruido, y `profesor` o `ignorar` para segmentos que no deben contarse (esos se excluyen del cálculo).

Se evalúa en tres escenarios, cada uno con su resumen:

| Escenario | Qué prueba |
| --- | --- |
| Libre | El sistema decide sin saber a quién se llamó |
| Con nombre llamado | El sistema recibe el nombre del llamado como pista |
| Suplantación | Se da al sistema el nombre de otro estudiante distinto de quien habló, para medir qué porcentaje de veces lo acepta como presente (debe ser lo más bajo posible) |

El resumen se imprime en pantalla y se guarda como JSON y CSV, con el desglose por estudiante y por grupo (zona del aula o dispositivo).

### `segmentar_asistencia.py`

Recibe la grabación continua de la asistencia y la corta en segmentos de voz con detección de energía. Acepta los formatos habituales de un celular (`.m4a`, `.mp3`, `.aac`, `.ogg`, `.opus`, `.amr` y `.wav`): primero la convierte con `ffmpeg` a WAV de 16 kHz, mono, sin cambiar el volumen ni aplicar filtros, y deja el archivo convertido junto a los segmentos. Si `ffmpeg` no está instalado, muestra un mensaje en español que explique cómo instalarlo y no continúa. La detección usa estos criterios: duración mínima de 0,25 s, unión de pausas menores a 0,3 s y descarte de segmentos largos que no sean una respuesta breve. Escribe cada segmento como WAV y una plantilla `verdad_plantilla.csv` con las columnas `archivo`, `inicio_s`, `fin_s`, `estudiante_verdad`, `llamado` y `zona`, con las tres últimas vacías para que Renzo las complete a mano (o con ayuda de la planilla del ayudante). Los segmentos de la voz del profesor se marcarán `profesor`.

### `predecir.py`

Recibe un audio y opcionalmente el estudiante llamado o una lista de candidatos separados por comas (cuando el profesor llama por apellido y varios estudiantes lo comparten), aplica el mismo preprocesamiento y muestra en JSON: decisión, estudiante, confianza, similitud, nombre llamado, probabilidad del nombre llamado y las tres mejores opciones. Debe poder importarse como función desde el futuro panel de asistencia.

## 9. Regla de decisión

Una sola regla para todo el proyecto. Para cada audio se toma la clase con mayor probabilidad (`p`) y su similitud de coseno con el centroide (`s`):

| Condición | Decisión | Qué significa |
| --- | --- | --- |
| La mejor clase es `__desconocido__` | `desconocido` | No se marca a nadie |
| `p` ≥ umbral alto y `s` ≥ umbral de similitud, y el estudiante coincide con el llamado (o no hay llamado) | `presente` | Se marca presente |
| `p` ≥ umbral alto y `s` ≥ umbral de similitud, pero el estudiante no es el llamado | `otro_estudiante` | Respondió alguien distinto del llamado; el panel decide qué hacer |
| `p` ≥ umbral bajo (sin cumplir lo anterior) | `repetir` | Se repite la llamada a ese estudiante |
| Cualquier otro caso | `desconocido` | No se marca a nadie |

Cuando el llamado es un conjunto de candidatos (el profesor llama por apellido y varios estudiantes lo comparten), la regla se aplica así: las probabilidades se normalizan de nuevo solo entre los candidatos inscritos; si el mejor candidato supera el umbral alto y le saca al siguiente al menos `margen_candidatos`, la decisión es `presente`; si dos candidatos quedan muy parecidos, la decisión es `repetir`; si la voz coincide mejor con un estudiante fuera del conjunto, es `otro_estudiante`. Si ninguno de los candidatos tiene huella de voz, el sistema no puede verificar y devuelve `sin_huella`, para que el profesor confirme a mano.

El «estudiante marcado» es el identificado cuando la decisión es `presente` u `otro_estudiante`; en las demás decisiones no hay marca.

## 10. Calibración de umbrales

Se hace con audios que no se usaron para entrenar, sin aumentarlos:

1. **Umbral de similitud:** el percentil 5 de las similitudes de los audios con su propio estudiante, menos 0,02. Así el 95 % de las voces correctas lo supera.
2. **Umbral alto:** se recorre una rejilla de 0,30 a 0,99. Se elige el valor más bajo con el que los falsos aceptados (audios en que se marcó a alguien incorrecto, incluidos desconocidos si los hay) no superen `falsos_aceptados_max`. Si ningún valor lo logra, se usa 0,99 y se muestra una advertencia.
3. **Umbral bajo:** el mayor entre 0,25 y la mitad del umbral alto.

Advertencia que el programa debe mostrar al calibrar con la validación del entrenamiento: «Hay pocos audios por estudiante; los umbrales son provisionales. Recalibra con la sesión 2 usando `calibrar.py`.»

## 11. Pruebas del propio proyecto

Para que el flujo se pueda verificar sin tener todavía las grabaciones reales:

- **`pruebas/generar_voces_sinteticas.py`**: genera voces artificiales (sonido armónico con tono y resonancias propias de cada «estudiante», con variaciones entre tomas y ruido) para unos 20 estudiantes, con la misma estructura de carpetas de la sección 2: sesión 1, sesión 2 (con más ruido y otro filtro, como si fuera otro dispositivo), algunas voces desconocidas y una grabación continua de «asistencia» con silencios. Solo sirve para comprobar que el código funciona, no para medir calidad real.
- **`pruebas/probar_todo.py`**: ejecuta en una carpeta temporal, con el extractor `mfcc` para no descargar nada, la cadena completa: generar datos, preparar, entrenar, calibrar, evaluar por sesión, segmentar la asistencia, evaluar con CSV y predecir un audio. Debe terminar con un mensaje claro de éxito o fallo, y fallar si el flujo se rompe.

## 12. Cómo se usa con las grabaciones reales

1. Copiar la carpeta `grabaciones/` de la página a `datos/grabaciones/`.
2. `python preparar_datos.py` y revisar `salidas/reporte_datos.txt`; regrabar a quien tenga problemas.
3. `python entrenar.py` y revisar las métricas de validación.
4. Cuando llegue la sesión 2 (otro día): `python calibrar.py --sesion sesion2` y luego `python evaluar.py --sesion sesion2`.
5. Para la prueba en el aula, el modelo y los umbrales ya no se tocan: grabar la asistencia con el celular, copiar el archivo a `datos/prueba_aula/`, `python segmentar_asistencia.py datos/prueba_aula/asistencia.m4a`, completar el CSV de verdad y `python evaluar.py --csv verdad.csv`.
6. Opcional, al final: `python entrenar.py --usar-todo` para el modelo definitivo, y después probar con una toma nueva del aula, no con las anteriores.

## 13. Riesgos y notas

| Riesgo | Qué hacer |
| --- | --- |
| Pocas grabaciones por estudiante | Aumento de datos, modelo base preentrenado y recalibración con la sesión 2 |
| El modelo aprende el celular en lugar de la voz | Se guarda el dispositivo de cada grabación; `evaluar.py` desglosa por dispositivo; el filtro de dispositivo del aumento reduce el problema |
| «Presente» dura menos de un segundo y con más de 40 voces se confunden | Mirar la matriz de confusión y la exactitud por estudiante; agregar la clase «desconocido» y más tomas a quienes se confunden |
| Primera ejecución de `ecapa` sin internet | Necesita descargar el modelo base una vez; se puede copiar la carpeta `salidas/modelos_base/` a otra computadora |
| Cifras de validación poco confiables | Con unas 2 tomas de validación por estudiante, las cifras son orientativas; las que cuentan son las de la sesión 2 y las del aula |
| Solo una parte del salón tiene huella de voz | El sistema devuelve `sin_huella` y el profesor confirma a mano; las voces de quienes no grabaron sirven como prueba de falsos aceptados; conviene una segunda ronda de enrolamiento |
| Una grabación o imitación engaña al sistema | Queda fuera del alcance; el escenario de suplantación solo mide el caso de un compañero que responde por otro |

## 14. Criterios de aceptación

- [ ] `python pruebas/probar_todo.py` termina con éxito en una computadora sin tarjeta gráfica.
- [ ] Con las grabaciones copiadas en `datos/grabaciones/`, el entrenamiento se ejecuta con un solo comando.
- [ ] El aumento de datos nunca se aplica a validación, sesión 2 ni toma del aula (verificable con una prueba que lo compruebe).
- [ ] `preparar_datos.py` detecta y reporta audios incompletos, con formato incorrecto, muy bajos o saturados.
- [ ] El modelo guardado incluye umbrales calibrados y el extractor usado, y `predecir.py` funciona solo con ese archivo.
- [ ] `evaluar.py` entrega exactitud, falsos aceptados, falsos rechazados, repeticiones, matriz de confusión, exactitud por estudiante y escenario de suplantación.
- [ ] `segmentar_asistencia.py` acepta un `.m4a` grabado con un celular, lo convierte a WAV de 16 kHz mono y produce los segmentos y una plantilla de verdad lista para completar.
- [ ] Todo el código y los mensajes están en español neutro con tildes correctas, y el `README.md` explica cada paso.
- [ ] Ningún audio ni huella sale de la computadora.

## 15. Fuera del alcance de este proyecto

El reconocimiento de la palabra «presente» (para ignorar ruido y conversaciones), la captura en vivo con micrófonos de ambiente, la lógica de repetir la llamada y el panel web de asistencia son las fases siguientes. Este proyecto solo entrena, calibra y evalúa la identificación del hablante, y deja `predecir.py` listo para integrarse después.
