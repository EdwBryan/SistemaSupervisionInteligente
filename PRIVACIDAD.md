# Términos, condiciones y protección de datos personales

Versión 1.0 · 2026-11-26

## Términos y condiciones

**Quiénes somos.** El Sistema de Supervisión Inteligente es un **proyecto académico** de estudiantes de
Ingeniería de Sistemas para el curso de Percepción Computacional. No es un producto comercial ni un servicio
oficial de la universidad.

**Para qué sirve.** Apoyar al docente en la supervisión de un examen de práctica: registrar la asistencia por voz,
detectar objetos no permitidos (celular, audífonos) y estimar el estado del alumno en esa captura.

**Qué datos usa.**

| Dato | Cuándo se toma | Dónde queda |
|---|---|---|
| Imagen de video | Solo cuando un objeto no permitido se ve 5 s seguidos (alerta) | `video/alertas/` (en esta laptop) |
| Imagen mejorada y análisis | Al procesar cada alerta | `resultados/` (en esta laptop) |
| Voz y nombre | Al registrar la voz y al pasar lista | `resultados/voces/` y la lista de asistencia |
| Aceptación de estos términos | Al pulsar *Aceptar* | `resultados/consentimientos.csv` (fecha, tipo de acceso; sin IP ni nombre) |

**Lo que el sistema NO hace.**

- No graba video continuo: el video en vivo no se guarda, solo la foto de la alerta.
- No envía datos a terceros ni a la nube. Todo se procesa y guarda en la laptop del docente.
- No sube imágenes ni voces al repositorio de código (`.gitignore`).
- **No sanciona a nadie.** La predicción es una estimación experimental, entrenada en parte con datos
  sintéticos. Siempre la revisa el docente (*Revisión del docente*) y puede marcarla como falsa.

**Consentimiento.** Para usar el sistema hay que aceptar estos términos. Quien maneja la sesión confirma además
que las personas que aparecen en cámara o micrófono fueron **informadas y dieron su consentimiento**. Se puede
retirar el consentimiento en cualquier momento: se dejan de tomar datos y se borran los ya tomados.

**Derechos del titular (ARCO).** Cualquier alumno puede pedir al equipo o al docente **acceder** a sus datos,
**rectificarlos**, **cancelarlos** (borrarlos) u **oponerse** a su uso. Las capturas se borran desde
*Imágenes → Borrar capturas*.

**Conservación.** Los datos se usan solo durante el curso y se borran al terminar el ciclo académico.

## Leyes que se aplican

| Norma | Qué dice | Cómo nos afecta |
|---|---|---|
| **Constitución Política del Perú, art. 2, incisos 6 y 7** | Derecho a la intimidad, a la voz y a la imagen propias, y a que los servicios informáticos no difundan información que la afecte | La imagen y la voz del alumno le pertenecen |
| **Código Civil, art. 15** | La imagen y la voz de una persona no pueden aprovecharse sin su autorización expresa | Hace falta autorización antes de grabar |
| **Ley N.° 29733, Ley de Protección de Datos Personales** | Principios de legalidad, consentimiento, finalidad, proporcionalidad, calidad y seguridad. Los **datos biométricos** (rostro, voz) son **datos sensibles**: su tratamiento exige consentimiento **por escrito** | Pantalla de consentimiento, finalidad declarada y datos mínimos |
| **Reglamento de la Ley 29733 (D.S. N.° 016-2024-JUS)** | Reemplazó al D.S. 003-2013-JUS. Refuerza las medidas de seguridad, la notificación de incidentes y la figura del oficial de datos personales | Medidas de seguridad y registro de aceptaciones |
| **Ley N.° 31814**, que promueve el uso de la inteligencia artificial | Uso de la IA de forma ética, transparente y responsable, respetando los derechos de las personas | Revisión humana y transparencia sobre el modelo |
| Referencia internacional: **Reglamento (UE) 2024/1689 de IA** | Prohíbe inferir emociones de personas en centros educativos (salvo por razones médicas o de seguridad) | Por eso el análisis de emociones queda como experimento académico y no se usa para decidir |

La autoridad que vela por estos derechos en el Perú es la **Autoridad Nacional de Protección de Datos Personales**
(Ministerio de Justicia y Derechos Humanos).

## Normas ISO de referencia

| Norma | Tema | Qué tomamos de ella |
|---|---|---|
| **ISO/IEC 27001** (NTP-ISO/IEC 27001 en el Perú) | Sistema de gestión de seguridad de la información | Acceso con clave, link temporal y datos solo en la laptop |
| **ISO/IEC 27002** | Controles de seguridad, incluido el de *privacidad y protección de datos personales* | Borrado de capturas y separación de datos y código |
| **ISO/IEC 27701** | Gestión de la privacidad (extensión de 27001) | Registro de consentimientos y derechos ARCO |
| **ISO/IEC 29100** | Marco de privacidad: consentimiento, finalidad, minimización, transparencia | Solo se guarda la foto de la alerta, no el video |
| **ISO/IEC 42001** | Sistema de gestión de inteligencia artificial | Revisión del docente y aviso de que el modelo es experimental |

## Cómo lo cumple el sistema

1. **Consentimiento previo:** nadie entra a la página sin aceptar los términos. Cada aceptación queda registrada.
2. **Rostros difuminados:** en pantalla y en el video en vivo los rostros se muestran borrosos. Los modelos
   analizan la imagen original, pero las personas que miran la página no ven las caras.
3. **Minimización:** solo se guarda la foto cuando hay una alerta, no la grabación completa.
4. **Acceso controlado:** las visitas por internet necesitan una clave, y el link cambia en cada inicio.
5. **Datos locales:** nada se sube a la nube ni al repositorio.
6. **Revisión humana:** el resultado es una sugerencia; el docente decide y puede marcar la alerta como falsa.
7. **Derecho al olvido:** las capturas y sus análisis se pueden borrar desde la página.

> **Límite honesto:** el difuminado ubica la cabeza con el modelo de pose YOLO (nariz, ojos y orejas) y, como
> respaldo, con detección clásica de rostros (Haar). Puede fallar con caras muy pequeñas o tapadas, así que es
> una medida de apoyo y no reemplaza al consentimiento.
