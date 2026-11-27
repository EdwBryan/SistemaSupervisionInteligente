// Lista de las 12 indicaciones que se graban por estudiante y por sesión.

export const ARCHIVOS_ESPERADOS = [
  "presente_01.wav", "presente_02.wav", "presente_03.wav", "presente_04.wav",
  "presente_05.wav", "presente_06.wav", "presente_07.wav", "presente_08.wav",
  "frase_01.wav", "frase_02.wav",
  "nombre_01.wav", "nombre_02.wav",
];

const TONOS_PRESENTE = [
  "con voz tranquila",
  "un poco más fuerte",
  "como con prisa",
  "con tu voz normal",
  "tranquilo otra vez",
  "fuerte otra vez",
  "con prisa otra vez",
  "con tu voz habitual",
];

const FRASES = [
  "Estoy participando en una prueba de reconocimiento de voz para el curso.",
  "Cuando el profesor pasa lista, respondo con claridad y con voz natural.",
];

function indicacionesPresente() {
  return TONOS_PRESENTE.map((tono, i) => ({
    tipo: "presente",
    indice: i + 1,
    archivo: `presente_${String(i + 1).padStart(2, "0")}.wav`,
    titulo: '"presente"',
    instruccion: `Pulsa "Grabar", di "presente" ${tono}, como al responder la lista, y pulsa "Detener".`,
    posicion: "Con el celular en la mano, a unos 30 cm de la boca.",
    duracionMin: 0.4,
    duracionMax: 4,
  }));
}

function indicacionesFrase() {
  return FRASES.map((frase, i) => ({
    tipo: "frase",
    indice: i + 1,
    archivo: `frase_${String(i + 1).padStart(2, "0")}.wav`,
    titulo: "Frase corta",
    instruccion: `Lee en voz alta: «${frase}»`,
    posicion: "Con el celular en la mano, a unos 30 cm de la boca.",
    duracionMin: 2,
    duracionMax: 10,
  }));
}

function indicacionesNombre() {
  return [1, 2].map((i) => ({
    tipo: "nombre",
    indice: i,
    archivo: `nombre_${String(i).padStart(2, "0")}.wav`,
    titulo: "Nombre y «presente»",
    instruccion:
      'Di tu nombre y luego "presente", como cuando el profesor te llama. Por ejemplo: «Ana Pérez... presente».',
    posicion: "Con el celular en la mano, a unos 30 cm de la boca.",
    duracionMin: 1,
    duracionMax: 6,
  }));
}

export function obtenerGuion() {
  return [...indicacionesPresente(), ...indicacionesFrase(), ...indicacionesNombre()];
}
