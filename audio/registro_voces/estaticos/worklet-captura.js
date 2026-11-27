// AudioWorkletProcessor que entrega el audio crudo (sin comprimir) del micrófono
// al hilo principal, en bloques de Float32Array.
class CapturaPCM extends AudioWorkletProcessor {
  process(inputs) {
    const entrada = inputs[0];
    if (entrada && entrada[0] && entrada[0].length) {
      this.port.postMessage(entrada[0].slice(0));
    }
    return true;
  }
}

registerProcessor("captura-pcm", CapturaPCM);
