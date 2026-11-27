// Junta el audio crudo del micrófono en bloques de ~30 ms y los entrega al
// hilo principal, para enviarlos por WebSocket sin acumular demasiado
// retraso ni mandar un mensaje por cada bloque de 128 muestras.
class StreamingPCM extends AudioWorkletProcessor {
  constructor() {
    super();
    this.fragmentos = [];
    this.muestrasAcumuladas = 0;
    this.tamanoBloque = Math.round(sampleRate * 0.03);
  }

  process(inputs) {
    const entrada = inputs[0];
    if (entrada && entrada[0] && entrada[0].length) {
      this.fragmentos.push(entrada[0].slice(0));
      this.muestrasAcumuladas += entrada[0].length;
      if (this.muestrasAcumuladas >= this.tamanoBloque) {
        const combinado = new Float32Array(this.muestrasAcumuladas);
        let posicion = 0;
        for (const fragmento of this.fragmentos) {
          combinado.set(fragmento, posicion);
          posicion += fragmento.length;
        }
        this.port.postMessage(combinado);
        this.fragmentos = [];
        this.muestrasAcumuladas = 0;
      }
    }
    return true;
  }
}

registerProcessor("streaming-pcm", StreamingPCM);
