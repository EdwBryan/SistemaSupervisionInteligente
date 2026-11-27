// Cola de envío en IndexedDB: si no hay señal, la toma queda guardada en el
// celular y se reintenta sola hasta que se confirme la subida.

const NOMBRE_BD = "cola_grabaciones";
const VERSION_BD = 1;
const ALMACEN = "pendientes";

function abrirBD() {
  return new Promise((resolver, rechazar) => {
    const peticion = indexedDB.open(NOMBRE_BD, VERSION_BD);
    peticion.onupgradeneeded = () => {
      const bd = peticion.result;
      if (!bd.objectStoreNames.contains(ALMACEN)) {
        bd.createObjectStore(ALMACEN, { keyPath: "clave" });
      }
    };
    peticion.onsuccess = () => resolver(peticion.result);
    peticion.onerror = () => rechazar(peticion.error);
  });
}

export async function encolar(item) {
  const bd = await abrirBD();
  return new Promise((resolver, rechazar) => {
    const transaccion = bd.transaction(ALMACEN, "readwrite");
    transaccion.objectStore(ALMACEN).put(item);
    transaccion.oncomplete = () => resolver();
    transaccion.onerror = () => rechazar(transaccion.error);
  });
}

export async function obtenerPendientes() {
  const bd = await abrirBD();
  return new Promise((resolver, rechazar) => {
    const transaccion = bd.transaction(ALMACEN, "readonly");
    const peticion = transaccion.objectStore(ALMACEN).getAll();
    peticion.onsuccess = () => resolver(peticion.result);
    peticion.onerror = () => rechazar(peticion.error);
  });
}

async function quitarDeCola(clave) {
  const bd = await abrirBD();
  return new Promise((resolver, rechazar) => {
    const transaccion = bd.transaction(ALMACEN, "readwrite");
    transaccion.objectStore(ALMACEN).delete(clave);
    transaccion.oncomplete = () => resolver();
    transaccion.onerror = () => rechazar(transaccion.error);
  });
}

let procesando = false;
let manejadorEstado = () => {};

export function alCambiarEstado(fn) {
  manejadorEstado = fn;
}

export async function procesarCola(pin) {
  if (procesando) return;
  procesando = true;
  try {
    const pendientes = await obtenerPendientes();
    for (const item of pendientes) {
      manejadorEstado({ clave: item.clave, estado: "enviando" });
      try {
        const forma = new FormData();
        forma.append("sesion", item.sesion);
        forma.append("nombre_completo", item.nombreCompleto);
        forma.append("tipo", item.tipo);
        forma.append("indice", item.indice);
        forma.append("duracion", item.duracion);
        forma.append("nivel_rms", item.nivelRms);
        forma.append("archivo", item.blob, item.archivo);
        const respuesta = await fetch("/api/subir", {
          method: "POST",
          headers: { "X-Pin": pin },
          body: forma,
        });
        if (!respuesta.ok) throw new Error(`error ${respuesta.status}`);
        await quitarDeCola(item.clave);
        manejadorEstado({ clave: item.clave, estado: "enviado" });
      } catch (_error) {
        manejadorEstado({ clave: item.clave, estado: "reintentando" });
      }
    }
  } finally {
    procesando = false;
  }
}

export function iniciarEnvioAutomatico(pin, intervaloMs = 5000) {
  procesarCola(pin);
  const id = setInterval(() => procesarCola(pin), intervaloMs);
  window.addEventListener("online", () => procesarCola(pin));
  return () => clearInterval(id);
}
