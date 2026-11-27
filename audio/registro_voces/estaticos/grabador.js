// Captura de audio sin procesar (Web Audio API + AudioWorklet), remuestreo a
// 16 kHz y codificación a WAV PCM de 16 bits. No se usa MediaRecorder porque
// genera audio comprimido con pérdida.

const FRECUENCIA_DESTINO = 16000;
const UMBRAL_SILENCIO = 0.01;
const PADDING_SEGUNDOS = 0.3;
const UMBRAL_BAJO = 0.02;
const PROPORCION_SATURADA = 0.01;

let contextoAudio = null;
let flujoMicrofono = null;
let nodoFuente = null;
let nodoWorklet = null;
let nodoGananciaCero = null;
let fragmentos = [];
let ajustesReales = {};
let bloqueoPantalla = null;

export async function pedirPermisoMicrofono() {
  flujoMicrofono = await navigator.mediaDevices.getUserMedia({
    audio: {
      echoCancellation: false,
      noiseSuppression: false,
      autoGainControl: false,
      channelCount: 1,
    },
  });
  const pista = flujoMicrofono.getAudioTracks()[0];
  ajustesReales = pista.getSettings ? pista.getSettings() : {};
  contextoAudio = new (window.AudioContext || window.webkitAudioContext)();
  await contextoAudio.audioWorklet.addModule("/estaticos/worklet-captura.js");
  try {
    bloqueoPantalla = await navigator.wakeLock?.request("screen");
  } catch (_error) {
    bloqueoPantalla = null;
  }
  return { ajustesReales, frecuenciaOriginal: contextoAudio.sampleRate };
}

document.addEventListener("visibilitychange", async () => {
  if (document.visibilityState === "visible" && contextoAudio && !bloqueoPantalla) {
    try {
      bloqueoPantalla = await navigator.wakeLock?.request("screen");
    } catch (_error) {
      bloqueoPantalla = null;
    }
  }
});

export function nivelEnVivo(callback) {
  if (!contextoAudio || !flujoMicrofono) return () => {};
  const analizador = contextoAudio.createAnalyser();
  analizador.fftSize = 1024;
  const fuente = contextoAudio.createMediaStreamSource(flujoMicrofono);
  fuente.connect(analizador);
  const datos = new Float32Array(analizador.fftSize);
  let activo = true;
  function cuadro() {
    if (!activo) return;
    analizador.getFloatTimeDomainData(datos);
    let suma = 0;
    for (let i = 0; i < datos.length; i++) suma += datos[i] * datos[i];
    callback(Math.sqrt(suma / datos.length));
    requestAnimationFrame(cuadro);
  }
  cuadro();
  return () => {
    activo = false;
    fuente.disconnect();
  };
}

export function iniciarGrabacion() {
  if (!contextoAudio || !flujoMicrofono) {
    throw new Error("Primero pide permiso del micrófono.");
  }
  fragmentos = [];
  nodoFuente = contextoAudio.createMediaStreamSource(flujoMicrofono);
  nodoWorklet = new AudioWorkletNode(contextoAudio, "captura-pcm");
  nodoGananciaCero = contextoAudio.createGain();
  nodoGananciaCero.gain.value = 0;
  nodoWorklet.port.onmessage = (evento) => fragmentos.push(evento.data);
  nodoFuente.connect(nodoWorklet);
  nodoWorklet.connect(nodoGananciaCero);
  nodoGananciaCero.connect(contextoAudio.destination);
}

export function detenerGrabacion() {
  if (nodoFuente) nodoFuente.disconnect();
  if (nodoWorklet) nodoWorklet.disconnect();
  if (nodoGananciaCero) nodoGananciaCero.disconnect();
  const total = fragmentos.reduce((acumulado, f) => acumulado + f.length, 0);
  const buffer = new Float32Array(total);
  let posicion = 0;
  for (const fragmento of fragmentos) {
    buffer.set(fragmento, posicion);
    posicion += fragmento.length;
  }
  fragmentos = [];
  return { muestras: buffer, frecuenciaOriginal: contextoAudio.sampleRate };
}

export function liberarTodo() {
  if (flujoMicrofono) {
    flujoMicrofono.getTracks().forEach((pista) => pista.stop());
    flujoMicrofono = null;
  }
  if (bloqueoPantalla) {
    bloqueoPantalla.release?.();
    bloqueoPantalla = null;
  }
  if (contextoAudio) {
    contextoAudio.close();
    contextoAudio = null;
  }
}

async function remuestrear(muestras, frecuenciaOriginal) {
  if (frecuenciaOriginal === FRECUENCIA_DESTINO) return muestras;
  const duracion = muestras.length / frecuenciaOriginal;
  const contextoOffline = new OfflineAudioContext(
    1,
    Math.ceil(duracion * FRECUENCIA_DESTINO),
    FRECUENCIA_DESTINO
  );
  const bufferOriginal = contextoOffline.createBuffer(1, muestras.length, frecuenciaOriginal);
  bufferOriginal.copyToChannel(muestras, 0);
  const fuente = contextoOffline.createBufferSource();
  fuente.buffer = bufferOriginal;
  fuente.connect(contextoOffline.destination);
  fuente.start(0);
  const renderizado = await contextoOffline.startRendering();
  return renderizado.getChannelData(0);
}

function calcularRms(muestras) {
  let suma = 0;
  for (let i = 0; i < muestras.length; i++) suma += muestras[i] * muestras[i];
  return Math.sqrt(suma / muestras.length);
}

function calcularProporcionSaturada(muestras) {
  let recortadas = 0;
  for (let i = 0; i < muestras.length; i++) {
    if (Math.abs(muestras[i]) >= 0.98) recortadas++;
  }
  return recortadas / muestras.length;
}

function recortarSilencio(muestras, frecuencia) {
  let inicio = 0;
  let fin = muestras.length - 1;
  while (inicio < muestras.length && Math.abs(muestras[inicio]) < UMBRAL_SILENCIO) inicio++;
  while (fin > inicio && Math.abs(muestras[fin]) < UMBRAL_SILENCIO) fin--;
  const relleno = Math.round(PADDING_SEGUNDOS * frecuencia);
  inicio = Math.max(0, inicio - relleno);
  fin = Math.min(muestras.length - 1, fin + relleno);
  if (fin <= inicio) return muestras;
  return muestras.slice(inicio, fin + 1);
}

function codificarWav(muestras, frecuencia) {
  const bytesPorMuestra = 2;
  const buffer = new ArrayBuffer(44 + muestras.length * bytesPorMuestra);
  const vista = new DataView(buffer);

  function escribirTexto(desplazamiento, texto) {
    for (let i = 0; i < texto.length; i++) vista.setUint8(desplazamiento + i, texto.charCodeAt(i));
  }

  escribirTexto(0, "RIFF");
  vista.setUint32(4, 36 + muestras.length * bytesPorMuestra, true);
  escribirTexto(8, "WAVE");
  escribirTexto(12, "fmt ");
  vista.setUint32(16, 16, true);
  vista.setUint16(20, 1, true);
  vista.setUint16(22, 1, true);
  vista.setUint32(24, frecuencia, true);
  vista.setUint32(28, frecuencia * bytesPorMuestra, true);
  vista.setUint16(32, bytesPorMuestra, true);
  vista.setUint16(34, 16, true);
  escribirTexto(36, "data");
  vista.setUint32(40, muestras.length * bytesPorMuestra, true);

  let desplazamiento = 44;
  for (let i = 0; i < muestras.length; i++) {
    const s = Math.max(-1, Math.min(1, muestras[i]));
    vista.setInt16(desplazamiento, s < 0 ? s * 32768 : s * 32767, true);
    desplazamiento += 2;
  }
  return new Blob([buffer], { type: "audio/wav" });
}

export async function procesarGrabacion(muestras, frecuenciaOriginal) {
  const remuestreadas = await remuestrear(muestras, frecuenciaOriginal);
  const recortadas = recortarSilencio(remuestreadas, FRECUENCIA_DESTINO);
  const nivelRms = calcularRms(recortadas);
  const duracion = recortadas.length / FRECUENCIA_DESTINO;
  const blob = codificarWav(recortadas, FRECUENCIA_DESTINO);
  return {
    blob,
    duracion,
    nivelRms,
    muyBajo: nivelRms < UMBRAL_BAJO,
    saturado: calcularProporcionSaturada(recortadas) > PROPORCION_SATURADA,
  };
}

export function obtenerAjustesReales() {
  return ajustesReales;
}
