// Convierte este celular en un micrófono en vivo: captura audio sin
// procesar y lo envía por WebSocket binario en bloques de ~30 ms
// (sección 8.2 de contexto_sistema_asistencia.md). El servidor remuestrea
// a 16 kHz; aquí se manda a la frecuencia nativa del celular para no tener
// que resamplear en tiempo real dentro del navegador.

let contextoAudio = null;
let flujoMicrofono = null;
let nodoWorklet = null;
let websocket = null;
let bloqueoPantalla = null;
let detenerManual = false;
let reintentoProgramado = null;

async function pedirBloqueoPantalla() {
  try {
    bloqueoPantalla = await navigator.wakeLock?.request("screen");
  } catch (_error) {
    bloqueoPantalla = null;
  }
}

document.addEventListener("visibilitychange", async () => {
  if (document.visibilityState === "visible" && websocket && !bloqueoPantalla) {
    await pedirBloqueoPantalla();
  }
});

export async function conectar(pin, nombreCanal, onNivel, onEstado) {
  detenerManual = false;

  flujoMicrofono = await navigator.mediaDevices.getUserMedia({
    audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false, channelCount: 1 },
  });
  contextoAudio = new (window.AudioContext || window.webkitAudioContext)();
  await contextoAudio.audioWorklet.addModule("/cliente_celular/worklet-streaming.js");
  await pedirBloqueoPantalla();

  const fuente = contextoAudio.createMediaStreamSource(flujoMicrofono);
  nodoWorklet = new AudioWorkletNode(contextoAudio, "streaming-pcm");
  const gananciaCero = contextoAudio.createGain();
  gananciaCero.gain.value = 0;
  fuente.connect(nodoWorklet);
  nodoWorklet.connect(gananciaCero);
  gananciaCero.connect(contextoAudio.destination);

  nodoWorklet.port.onmessage = (evento) => {
    const bloque = evento.data;
    let suma = 0;
    for (let i = 0; i < bloque.length; i++) suma += bloque[i] * bloque[i];
    onNivel(Math.sqrt(suma / bloque.length));
    if (websocket && websocket.readyState === WebSocket.OPEN) {
      websocket.send(bloque.buffer);
    }
  };

  function abrirSocket() {
    const protocolo = location.protocol === "https:" ? "wss:" : "ws:";
    websocket = new WebSocket(`${protocolo}//${location.host}/ws/microfono`);
    websocket.binaryType = "arraybuffer";
    websocket.onopen = () => {
      websocket.send(JSON.stringify({ pin, canal: nombreCanal, frecuencia_hz: contextoAudio.sampleRate }));
      onEstado("conectado");
    };
    websocket.onclose = () => {
      if (detenerManual) return;
      onEstado("reconectando");
      reintentoProgramado = setTimeout(abrirSocket, 2000);
    };
    websocket.onerror = () => websocket.close();
  }
  abrirSocket();
}

export function desconectar() {
  detenerManual = true;
  if (reintentoProgramado) clearTimeout(reintentoProgramado);
  if (websocket) {
    websocket.onclose = null;
    websocket.close();
    websocket = null;
  }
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
