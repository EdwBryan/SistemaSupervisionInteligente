# Página de grabación de voces desde el celular – Proyecto de asistencia por voz

Este documento es la especificación completa para construir la página de enrolamiento. Se puede entregar tal cual a Claude Code (o a cualquier asistente de programación) con la instrucción: «Construye lo que describe este archivo».

## 1. Objetivo

Construir una página web pensada para el celular, que guíe a cada compañero paso a paso para grabar su voz, y que envíe cada audio, ya etiquetado, a la laptop de Renzo, donde se guarda en una carpeta local. Los compañeros usan su propio celular; Renzo solo mantiene corriendo el servidor en su laptop.

Resultado esperado por estudiante: 12 audios en formato WAV, mono, 16 kHz, 16 bits, organizados por estudiante y por sesión de grabación, más un archivo con los datos del dispositivo usado.

## 2. Cómo funciona

```
Celular del estudiante  --https-->  Túnel de Cloudflare  -->  Laptop de Renzo
(navegador + micrófono)             (gratis, sin cuenta)      (servidor + carpeta grabaciones/)
```

1. Renzo ejecuta un solo comando en su laptop que levanta el servidor y abre un túnel con `cloudflared`.
2. El túnel entrega una dirección pública `https://algo.trycloudflare.com`. El `https` es indispensable: los navegadores del celular solo permiten usar el micrófono en páginas seguras.
3. Renzo comparte esa dirección (y el PIN) por WhatsApp o con un código QR.
4. Cada compañero abre el enlace en su celular, graba y cada audio viaja directo a la laptop de Renzo.

La laptop debe quedarse encendida, con la pantalla activa y con internet mientras dure la sesión de grabación. Si el túnel se corta y se reinicia, la dirección cambia y hay que compartir la nueva.

## 3. Reglas de diseño que no se pueden romper

- **Los audios se guardan solo en la laptop de Renzo.** No usar bases de datos externas ni almacenamiento en la nube. El túnel solo transporta los audios hasta la laptop; no se guardan en ningún servicio.
- **Consentimiento antes de grabar.** Nadie puede grabar sin marcar la casilla de consentimiento. Se guarda la fecha y hora de la aceptación.
- **Audio sin procesar.** Al pedir el micrófono, solicitar `echoCancellation: false`, `noiseSuppression: false` y `autoGainControl: false`. Estos filtros alteran la voz y dañan la huella de voz. Algunos navegadores de celular (en especial Safari en iPhone) pueden ignorar estas opciones, así que hay que registrar en los metadatos qué ajustes quedaron realmente aplicados (`track.getSettings()`).
- **Interfaz pensada primero para el celular:** botones grandes, texto legible, una sola indicación por pantalla, uso con una mano.
- **Todo el texto de la interfaz en español neutro, con tildes y signos correctos.**
- **Costo cero.** Solo software libre y gratuito.

## 4. Tecnología

| Parte | Elección | Motivo |
| --- | --- | --- |
| Servidor | Python 3.10 o superior con FastAPI y Uvicorn | Rápido de montar y es el mismo lenguaje del proyecto de modelo |
| Página | Un solo `index.html` con JavaScript sin frameworks, diseño adaptable a pantallas pequeñas | Carga rápido con datos móviles |
| Captura de audio | Web Audio API (`AudioContext` más `AudioWorklet`) | Permite obtener audio sin comprimir; `MediaRecorder` genera audio con pérdida y no sirve |
| Conversión | En el navegador: remuestreo a 16 kHz con `OfflineAudioContext` y codificación a WAV PCM de 16 bits | El servidor solo guarda el archivo; no necesita `ffmpeg` |
| Cola de envío | IndexedDB en el celular, con reintentos automáticos | Si la señal falla, la toma no se pierde y se reenvía sola |
| Túnel | `cloudflared` en modo «quick tunnel» | Gratuito, no requiere cuenta ni dominio y entrega `https` |
| Código QR | Librería `qrcode` de Python | Para mostrar el QR del enlace en pantalla |

Dependencias de Python: `fastapi`, `uvicorn`, `python-multipart`, `qrcode`.

## 5. Estructura del proyecto

```
registro_voces/
├── lanzar.py                # inicia servidor y túnel, muestra enlace y QR
├── servidor.py              # API y archivos estáticos
├── requirements.txt
├── estaticos/
│   ├── index.html           # página de grabación (móvil)
│   ├── admin.html           # panel de avance
│   ├── grabador.js          # captura, remuestreo y codificación WAV
│   ├── cola.js              # cola de envío con IndexedDB y reintentos
│   └── guion.js             # lista de indicaciones a grabar
├── estudiantes.csv          # lista del salón (una columna: nombre completo)
└── grabaciones/             # se crea sola
    ├── sesion1/
    │   └── apellido_nombre/
    │       ├── presente_01.wav
    │       ├── ...
    │       ├── frase_01.wav
    │       ├── nombre_01.wav
    │       ├── descartadas/
    │       └── metadatos.json
    └── sesion2/
```

## 6. Flujo del estudiante (en el celular)

1. **Pantalla de inicio.** El estudiante elige su nombre en una lista desplegable (de `estudiantes.csv`) o escribe nombre y apellidos si no aparece. El nombre se normaliza para la carpeta: minúsculas, sin tildes, espacios convertidos en guiones bajos (por ejemplo, `Pérez Gómez, Ana` pasa a `perez_gomez_ana`). Si esa persona ya completó la sesión, la página avisa «Este nombre ya tiene todas las grabaciones. ¿Eres tú y quieres repetirlas?» para evitar que alguien pise las grabaciones de otro.
2. **Consentimiento.** Se muestra este texto y una casilla obligatoria:

   > Autorizo que mi voz sea grabada y usada únicamente para el proyecto de asistencia por voz del curso de Percepción Computacional. Los audios se guardan solo en la computadora del responsable del proyecto. Puedo pedir en cualquier momento que mis grabaciones se eliminen.

3. **Consejos antes de empezar.** Una pantalla corta: «Busca un lugar sin mucho ruido, usa siempre el mismo celular, no cubras el micrófono con la mano y no uses audífonos con micrófono».
4. **Permiso del micrófono y prueba.** Se pide el permiso del navegador, se muestra una barra de nivel en vivo y un botón «Probar». Si el volumen es muy bajo o saturado, se muestra un aviso claro. También se activa la API Wake Lock para que la pantalla no se apague durante la grabación.
5. **Grabación guiada** de 12 indicaciones (sección 7). Cada indicación muestra: qué decir en letra grande, cómo colocarse, el avance («Indicación 5 de 12») y los botones «Grabar», «Detener», «Escuchar» y «Repetir esta toma».
6. **Validación automática de cada toma** (sección 8). Si falla, se pide repetirla antes de continuar.
7. **Envío.** Al aceptar cada toma, entra a la cola de envío y se sube de inmediato. Un indicador discreto muestra «Enviado» o «Reintentando…». Si no hay señal, la toma queda en el celular y se envía cuando vuelva la conexión.
8. **Pantalla final.** «Se enviaron 12 de 12 grabaciones. ¡Gracias!». La página no deja cerrar la sesión como completa mientras haya tomas pendientes de envío.

Si el estudiante cierra la página a la mitad, al volver y elegir su nombre se retoma desde la primera indicación que falte.

## 7. Guion de grabación (12 indicaciones)

Todas las tomas se hacen en modo manual y a una sola distancia: con el celular en la mano, a unos 30 cm de la boca. No hay modo automático ni cuenta regresiva. La variación de distancia y de ruido se resuelve después, con aumento de datos y con la prueba en el salón real.

**Bloque A: 8 veces «presente»**

Indicación: «Pulsa "Grabar", di "presente" con voz natural, como al responder la lista, y pulsa "Detener". Cambia un poco el tono en cada toma: tranquilo, más fuerte, con prisa.»

Nombres de archivo: `presente_01.wav` hasta `presente_08.wav`.

**Bloque B: 2 frases cortas (unos 5 segundos cada una)**

1. «Estoy participando en una prueba de reconocimiento de voz para el curso.»
2. «Cuando el profesor pasa lista, respondo con claridad y con voz natural.»

Nombres de archivo: `frase_01.wav` y `frase_02.wav`.

**Bloque C: 2 veces el nombre seguido de «presente»**

Indicación: «Di tu nombre y luego "presente", como cuando el profesor te llama.» Por ejemplo: «Ana Pérez... presente».

Nombres de archivo: `nombre_01.wav` y `nombre_02.wav`.

## 8. Validación de cada toma

Se hace en el navegador antes de enviar:

| Tipo | Duración válida | Otras reglas |
| --- | --- | --- |
| «Presente» | De 0,4 a 4 segundos | Debe haber voz detectable (nivel RMS mayor al umbral de silencio) |
| Frase | De 2 a 10 segundos | Igual que arriba |
| Nombre y «presente» | De 1 a 6 segundos | Igual que arriba |

Avisos que se muestran sin bloquear (el estudiante decide si repite):

- «Se escucha muy bajo, acércate un poco o habla más fuerte.»
- «El audio se saturó, aléjate un poco o baja la voz.»

No normalizar el volumen de los audios: se guardan tal como se capturaron. Solo se recorta el silencio sobrante, dejando 0,3 segundos antes y después de la voz detectada.

## 9. Datos del dispositivo (importante para el modelo)

Cada celular suena distinto, y si cada estudiante usa un teléfono diferente, el modelo podría aprender «qué celular es» en lugar de «quién habla». Para poder detectar y corregir ese problema, `metadatos.json` guarda por estudiante:

- nombre original, sesión, fecha y hora del consentimiento;
- modelo del dispositivo y navegador (cadena `userAgent`);
- frecuencia de muestreo original del micrófono;
- ajustes realmente aplicados al audio (`echoCancellation`, `noiseSuppression`, `autoGainControl`);
- un identificador anónimo del dispositivo (generado al azar y guardado en el celular);
- lista de archivos con su duración y nivel de volumen.

Regla de uso: cada estudiante debe grabar las 12 tomas con el mismo celular, para que su huella sea coherente. Si graba la sesión 2 con otro celular, mejor: sirve para comprobar que el sistema funciona con dispositivos distintos.

## 10. API del servidor

| Método y ruta | Función |
| --- | --- |
| `GET /api/estudiantes` | Devuelve la lista de `estudiantes.csv` (vacía si no existe) |
| `GET /api/progreso?sesion=1&estudiante=<slug>` | Devuelve qué archivos ya existen, para retomar |
| `POST /api/subir` | Recibe un audio WAV con campos: `sesion`, `estudiante`, `tipo` (`presente`, `frase` o `nombre`), `indice`. Guarda el archivo con el nombre de la sección 7 |
| `POST /api/consentimiento` | Guarda en `metadatos.json` la fecha, hora, texto aceptado y datos del dispositivo |
| `GET /admin` | Panel de avance (sección 11) |

Reglas de seguridad de `POST /api/subir` y del resto de la API:

- Todas las rutas (excepto la página de inicio) exigen el PIN en una cabecera. El servidor rechaza con error 401 cualquier petición sin PIN correcto.
- Limitar la cantidad de intentos fallidos de PIN por dirección IP (por ejemplo, 10 por minuto).
- Sanitizar `estudiante` y `tipo` para impedir rutas con `..` o barras.
- Aceptar solo WAV (cabecera `RIFF/WAVE`), de 16 kHz, mono, 16 bits, y rechazar archivos mayores a 2 MB.
- No sobrescribir una toma existente sin que el estudiante pida repetirla; al repetir, guardar la nueva y mover la anterior a `descartadas/`.
- Limitar el total de espacio usado en `grabaciones/` (por ejemplo, 2 GB) para evitar llenar el disco.

## 11. Panel de avance (`/admin`)

Una tabla simple, protegida con un PIN de administrador distinto al de los estudiantes, que muestre por estudiante: cuántas de las 12 tomas tiene en la sesión actual, si dio consentimiento, el dispositivo usado y la fecha de la última grabación. Debe incluir:

- un resaltado para quienes están incompletos o no aparecen;
- un botón «Descargar todo en .zip» de la sesión elegida;
- un botón «Eliminar estudiante» que borre su carpeta completa (cumple el derecho de borrado a pedido);
- un botón «Mostrar QR del enlace», que dibuja el código QR de la dirección pública vigente para proyectarlo en el salón.

## 12. Sesiones y lanzamiento

- La sesión se elige con la dirección: `?sesion=1` para entrenamiento y `?sesion=2` para prueba. Por defecto, la sesión 1.
- Dos PIN: uno para estudiantes (4 a 6 dígitos) y otro de administrador. Se definen al iniciar: `python lanzar.py --pin 4821 --pin-admin 9370`.

### Script `lanzar.py`

Debe hacer, en este orden:

1. Verificar que `cloudflared` está instalado; si no, imprimir cómo instalarlo y salir.
2. Iniciar `uvicorn` en `localhost:8000`.
3. Iniciar `cloudflared tunnel --url http://localhost:8000` como proceso secundario.
4. Leer la salida de `cloudflared`, extraer la dirección `https://....trycloudflare.com` y mostrarla en la terminal junto con un código QR.
5. Imprimir el mensaje listo para copiar y pegar en WhatsApp (sección 13).
6. Al cerrar con Ctrl+C, detener ambos procesos limpiamente.

### Instalación de `cloudflared` (gratis, sin cuenta)

- Windows: `winget install --id Cloudflare.cloudflared`
- Mac: `brew install cloudflared`
- Linux: descargar el paquete desde la página oficial de Cloudflare.

## 13. Mensaje para los compañeros (para pegar en WhatsApp)

> Hola, para el proyecto de asistencia por voz necesito grabar tu voz. Toma unos 3 minutos.
> 1. Abre este enlace en tu celular: [ENLACE]
> 2. Escribe el PIN: [PIN]
> 3. Elige tu nombre, acepta el consentimiento y sigue las indicaciones.
>
> Consejos: busca un lugar sin ruido, usa siempre el mismo celular, no uses audífonos y no cubras el micrófono. Graba las 12 indicaciones de una vez. Si algo falla, avísame.

## 14. Riesgos del uso de celulares y cómo se reducen

| Riesgo | Mitigación |
| --- | --- |
| Cada celular suena distinto y el modelo aprende el dispositivo en lugar de la voz | Cada estudiante usa un solo celular, se guardan los datos del dispositivo, se usan más de un celular en la sesión de prueba y se aplica aumento de datos |
| Algunos navegadores ignoran la desactivación de filtros de audio | Registrar los ajustes aplicados y comparar resultados por dispositivo; si un modelo de celular aplica filtros muy fuertes, regrabar a esa persona con otro teléfono |
| Se corta la señal mientras graban | Cola de envío con reintentos; la sesión no se da por completa hasta que todo se envió |
| Alguien sin permiso sube archivos | PIN, límite de intentos, validación estricta del formato y límite de espacio |
| La dirección del túnel cambia si se reinicia | Mostrar el nuevo enlace y QR en `lanzar.py` y en `/admin`; avisar al grupo |
| La laptop se duerme o pierde internet | Desactivar la suspensión durante la sesión y probar la conexión antes |
| Un estudiante graba con el nombre de otro | Lista cerrada de nombres, aviso si el nombre ya está completo y conservación de las tomas anteriores en `descartadas/` |

## 15. Criterios de aceptación

- [ ] Un estudiante completa las 12 tomas desde el celular en menos de 3 minutos.
- [ ] La página funciona en Chrome de Android y en Safari de iPhone.
- [ ] Todos los WAV guardados son mono, 16 kHz y 16 bits (verificable con `soxi` o `ffprobe`).
- [ ] No es posible grabar sin aceptar el consentimiento ni sin el PIN correcto.
- [ ] Si se corta el internet a la mitad, las tomas pendientes se envían solas al volver la conexión.
- [ ] Si se cierra la página, al volver se retoma desde la toma que falta.
- [ ] Una toma repetida no borra la anterior: queda en `descartadas/`.
- [ ] `metadatos.json` incluye los datos del dispositivo y los ajustes de audio aplicados.
- [ ] `/admin` muestra el avance correcto, descarga el .zip, elimina a un estudiante y muestra el QR.
- [ ] `python lanzar.py` levanta servidor y túnel con un solo comando y muestra enlace, QR y mensaje para WhatsApp.
- [ ] Ningún audio se guarda fuera de la laptop (el túnel solo lo transporta).

## 16. Fuera del alcance de esta página

El entrenamiento del modelo, el reconocimiento de «presente» y el panel de asistencia en vivo son fases posteriores del proyecto. Esta página solo se encarga de recolectar y ordenar los audios.
