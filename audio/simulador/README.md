# Simulador de aula (Fase 2)

Prueba el procesamiento completo (segmentación, fusión de canales y
decisión) sin necesitar celulares ni un salón real.

```
python simulador/generar_escenario.py
python simulador/simular_asistencia.py
```

`generar_escenario.py` arma varios "eventos de llamada" usando audio REAL
de estudiantes ya inscritos (tomado, cuando existe, de las tomas que
`entrenar.py` reservó para validación — nunca vistas en el entrenamiento,
para que la prueba sea honesta). Cada respuesta se copia a 2-4 archivos
("canales") con distinta ganancia, ruido y filtro, simulando celulares en
distintas posiciones del aula. Incluye a propósito:

- apellidos compartidos por varios estudiantes (`Flores`, `Rodriguez`,
  `Ruiz`), para probar que la voz desambigua entre los candidatos;
- una respuesta libre, sin llamado previo;
- un llamado a alguien sin huella de voz (debe dar `sin_huella`);
- una respuesta de un estudiante con poca exactitud conocida (debe pedir
  `repetir`, no marcar presente por error);
- un llamado sin respuesta (debe quedar `ausente` al cerrar la sesión).

`simular_asistencia.py` corre los eventos en orden, fija el llamado a mano
en cada uno (el reconocimiento automático del apellido del profesor es de
la Fase 5), y al final imprime y guarda en `escenario/resultado.json` el
estado de los 27 estudiantes del curso y la exactitud en los casos con
verdad conocida.

Para generar un escenario distinto (otra semilla, otra carpeta de salida):

```
python simulador/generar_escenario.py --salida otra_carpeta --semilla 123
python simulador/simular_asistencia.py --escenario otra_carpeta
```
