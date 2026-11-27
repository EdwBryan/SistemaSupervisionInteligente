# Modelo de identificación de voz para la asistencia automatizada

Proyecto que entrena, calibra y evalúa un modelo que identifica quién habló
al responder «presente», a partir de las grabaciones hechas con la página de
enrolamiento. Ver la especificación completa en `../docs/modelo_asistencia_voz.md`.

## 1. Instalación

```
cd modelo_asistencia
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
python verificar_entorno.py
```

`verificar_entorno.py` revisa versiones, si hay tarjeta gráfica disponible,
si `ffmpeg` está instalado y termina con una lista de problemas (si los hay)
y cómo resolverlos.

## 2. Copiar las grabaciones

Copia la carpeta `grabaciones/` que genera la página de enrolamiento a
`datos/grabaciones/` (debe quedar `datos/grabaciones/sesion1/...`). Copia
también la lista oficial del salón a `datos/estudiantes.csv`.

## 3. Revisar los datos

```
python preparar_datos.py
```

Revisa `salidas/reporte_datos.txt`: cuántas tomas tiene cada estudiante, qué
estudiantes de la lista no tienen huella de voz, qué carpetas no se
relacionan con nadie de la lista (probable error al escribir el nombre), y
problemas de formato, duración o volumen. No modifica ningún archivo
original. Regraba a quien tenga problemas antes de continuar.

## 4. Entrenar

```
python entrenar.py
```

Entrena el modelo con la sesión de entrenamiento, reserva un par de tomas
por estudiante para validar, calibra los umbrales y guarda:

- `salidas/modelo.joblib`: el modelo completo (clasificador, centroides,
  umbrales, extractor usado).
- `salidas/metricas_validacion.json`, `salidas/matriz_confusion_validacion.csv`
  y `salidas/exactitud_por_estudiante_validacion.csv`.

Con pocos audios por estudiante, estas métricas son solo orientativas.

## 5. Cuando llegue la sesión 2 (otro día)

```
python calibrar.py --sesion sesion2
python evaluar.py --sesion sesion2
```

`calibrar.py` recalcula los umbrales sin volver a entrenar. `evaluar.py`
mide el modelo en tres escenarios: libre, con el nombre llamado como pista,
y suplantación (medir qué tan seguido acepta a alguien distinto de quien
habló).

## 6. Prueba en el aula

```
python segmentar_asistencia.py datos/prueba_aula/asistencia.m4a
```

Convierte el audio con `ffmpeg`, lo corta en segmentos y genera
`verdad_plantilla.csv` para completar a mano (quién habló en cada segmento,
a quién se llamó y en qué zona). Luego:

```
python evaluar.py --csv datos/prueba_aula/<segmentos>/verdad_completa.csv
```

El modelo y los umbrales no se tocan para esta prueba final.

## 7. Usar un solo audio (para integrarlo después en el panel)

```
python predecir.py audio.wav --llamado perez_gomez_ana,perez_lopez_juan
```

Imprime en JSON la decisión, el estudiante, la confianza, la similitud y las
tres mejores opciones. `predecir.py` puede importarse como función desde el
futuro panel de asistencia.

## 8. Probar el proyecto sin datos reales

```
python pruebas/probar_todo.py
```

Genera voces artificiales y corre toda la cadena en una carpeta temporal,
con el extractor `mfcc` (no descarga nada). Solo sirve para comprobar que el
código funciona, no para medir calidad real.

## Reglas importantes

- El aumento de datos solo se aplica al conjunto de entrenamiento.
- Los umbrales se calibran con validación o con la sesión 2, nunca con la
  prueba del aula.
- Todo corre en local: lo único que se descarga de internet es el modelo
  base de voz (ECAPA-TDNN de SpeechBrain), una sola vez.
- `datos/`, `salidas/`, los `.wav` y los `.joblib` están excluidos en
  `.gitignore` para no subir audios ni modelos por accidente.
