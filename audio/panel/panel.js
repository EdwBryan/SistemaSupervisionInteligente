// Panel web del profesor (sección 8.5 de contexto_sistema_asistencia.md):
// recibe el estado por WebSocket y empuja las acciones (iniciar/terminar
// sesión, llamado a mano, confirmar una marca) por la API REST del
// servidor. No hace ningún cálculo propio: solo muestra lo que ya decidió
// el servidor.
//
// La pestaña "Video" se conecta al bus de eventos (sección 9) como un
// oyente más — igual que haría el programa del grupo de video — y muestra
// lo que publiquen ahí. No afecta la asistencia para nada.

let pin = "";
let websocketPanel = null;
let websocketBus = null;
let detenerManual = false;
let reintentoPanelProgramado = null;
let reintentoBusProgramado = null;

const elPantallaEntrada = document.getElementById("pantalla-entrada");
const elApp = document.getElementById("app");
const elEstadoConexionEntrada = document.getElementById("estado-conexion-entrada");
const elEstadoConexion = document.getElementById("estado-conexion");
const elBotonIniciar = document.getElementById("boton-iniciar");
const elBotonTerminar = document.getElementById("boton-terminar");
const elContadores = document.getElementById("contadores");
const elLlamadoActual = document.getElementById("llamado-actual");
const elCanales = document.getElementById("canales");
const elCuerpoTabla = document.getElementById("cuerpo-tabla");
const elNombreCursoEntrada = document.getElementById("nombre-curso-entrada");
const elNombreCurso = document.getElementById("nombre-curso");
const elListaEventosVideo = document.getElementById("lista-eventos-video");

document.getElementById("boton-entrar").addEventListener("click", () => {
  const campo = document.getElementById("campo-pin");
  pin = campo.value.trim();
  if (!pin) return;
  elPantallaEntrada.hidden = true;
  elApp.hidden = false;
  detenerManual = false;
  conectarWebSocketPanel();
  conectarWebSocketBus();
});

// Navegación de la barra lateral (Asistencia / Video)
for (const boton of document.querySelectorAll(".enlace-nav")) {
  boton.addEventListener("click", () => {
    for (const otro of document.querySelectorAll(".enlace-nav")) otro.classList.remove("activo");
    boton.classList.add("activo");
    const vistaElegida = boton.dataset.vista;
    for (const vista of document.querySelectorAll(".vista")) {
      vista.classList.toggle("activa", vista.id === `vista-${vistaElegida}`);
    }
  });
}

function conectarWebSocketPanel() {
  const protocolo = location.protocol === "https:" ? "wss:" : "ws:";
  websocketPanel = new WebSocket(`${protocolo}//${location.host}/ws/panel?pin=${encodeURIComponent(pin)}`);

  websocketPanel.addEventListener("open", () => {
    elEstadoConexion.textContent = "Conectado.";
  });
  websocketPanel.addEventListener("message", (evento) => {
    try {
      renderizar(JSON.parse(evento.data));
    } catch (_error) {
      // mensaje que no es el estado del panel (no debería llegar ninguno); se ignora
    }
  });
  websocketPanel.addEventListener("close", () => {
    elEstadoConexion.textContent = "Sin conexión, reintentando…";
    if (!detenerManual) {
      reintentoPanelProgramado = setTimeout(conectarWebSocketPanel, 2000);
    }
  });
  websocketPanel.addEventListener("error", () => websocketPanel.close());
}

function conectarWebSocketBus() {
  // Mismo bus que usaría el programa de video (sección 9): el panel es
  // solo un oyente más, no publica nada propio.
  const protocolo = location.protocol === "https:" ? "wss:" : "ws:";
  websocketBus = new WebSocket(`${protocolo}//${location.host}/bus?pin=${encodeURIComponent(pin)}`);

  websocketBus.addEventListener("message", (evento) => {
    try {
      mostrarEventoVideo(JSON.parse(evento.data));
    } catch (_error) {
      // evento que no se pudo leer como JSON; se ignora
    }
  });
  websocketBus.addEventListener("close", () => {
    if (!detenerManual) {
      reintentoBusProgramado = setTimeout(conectarWebSocketBus, 2000);
    }
  });
  websocketBus.addEventListener("error", () => websocketBus.close());
}

function mostrarEventoVideo(evento) {
  // Solo interesan los eventos del grupo de video aquí; los propios
  // (audio.llamado, audio.asistencia) ya se ven en la pestaña Asistencia.
  if (!evento.tipo || !evento.tipo.startsWith("video.")) return;

  const avisoVacio = elListaEventosVideo.querySelector(".aviso-vacio");
  if (avisoVacio) avisoVacio.remove();

  const hora = evento.t ? new Date(evento.t).toLocaleTimeString() : "";
  const camposConocidos = new Set(["tipo", "fuente", "t"]);
  const camposExtra = Object.entries(evento)
    .filter(([clave]) => !camposConocidos.has(clave))
    .map(([clave, valor]) => `<span class="campo">${clave}: ${JSON.stringify(valor)}</span>`)
    .join("");

  const div = document.createElement("div");
  div.className = "evento-video";
  div.innerHTML = `<span class="hora">${hora}</span> — <span class="tipo">${evento.tipo}</span>${camposExtra}`;
  elListaEventosVideo.prepend(div);
}

async function llamarApi(ruta, cuerpo) {
  const respuesta = await fetch(ruta, {
    method: "POST",
    headers: { "Content-Type": "application/json", "X-Pin": pin },
    body: JSON.stringify(cuerpo || {}),
  });
  if (!respuesta.ok) {
    throw new Error(`${ruta} respondió ${respuesta.status}`);
  }
  return respuesta.json();
}

elBotonIniciar.addEventListener("click", async () => {
  try {
    await llamarApi("/api/sesion/iniciar");
    elBotonIniciar.disabled = true;
    elBotonTerminar.disabled = false;
  } catch (_error) {
    alert("No se pudo iniciar la sesión. Revisa el PIN.");
  }
});

elBotonTerminar.addEventListener("click", async () => {
  try {
    await llamarApi("/api/sesion/terminar");
    elBotonIniciar.disabled = false;
    elBotonTerminar.disabled = true;
  } catch (_error) {
    alert("No se pudo terminar la sesión.");
  }
});

async function confirmarManual(estudianteId, presente) {
  try {
    await llamarApi("/api/confirmar", { estudiante: estudianteId, presente });
  } catch (_error) {
    alert("No se pudo guardar la confirmación manual.");
  }
}

async function fijarLlamadoManual(estudianteId) {
  // Modo de respaldo manual (sección 8.4): si el reconocimiento del
  // apellido del profesor falla, fijar el llamado actual desde aquí con
  // un clic.
  try {
    await llamarApi("/api/llamado", { candidatos: [estudianteId] });
  } catch (_error) {
    alert("No se pudo fijar el llamado.");
  }
}

const ETIQUETAS_ESTADO = {
  pendiente: "Pendiente",
  presente: "Presente",
  repetir: "Repetir",
  sin_huella: "Sin huella",
  ausente: "Ausente",
};

function formatearHora(horaMarcaS) {
  if (horaMarcaS === null || horaMarcaS === undefined) return "—";
  const minutos = Math.floor(horaMarcaS / 60);
  const segundos = Math.floor(horaMarcaS % 60);
  return `${minutos}:${String(segundos).padStart(2, "0")} desde el inicio`;
}

function renderizar(datosEstado) {
  const nombreCurso = datosEstado.curso || "Panel de asistencia";
  elNombreCursoEntrada.textContent = nombreCurso;
  elNombreCurso.textContent = nombreCurso;
  elBotonIniciar.disabled = datosEstado.sesion_activa;
  elBotonTerminar.disabled = !datosEstado.sesion_activa;

  elContadores.innerHTML = "";
  for (const [clave, cantidad] of Object.entries(datosEstado.conteo || {})) {
    const span = document.createElement("span");
    span.className = "contador";
    span.textContent = `${ETIQUETAS_ESTADO[clave] || clave}: ${cantidad}`;
    elContadores.appendChild(span);
  }

  if (datosEstado.llamado_actual && datosEstado.llamado_actual.length > 0) {
    elLlamadoActual.textContent = `Llamado actual: ${datosEstado.llamado_actual.join(" / ")}`;
    elLlamadoActual.classList.remove("vacio");
  } else {
    elLlamadoActual.textContent = "Sin llamado actual.";
    elLlamadoActual.classList.add("vacio");
  }

  elCanales.innerHTML = "";
  for (const canal of datosEstado.canales || []) {
    const activo = canal.ultima_actividad_hace_s < 5;
    const div = document.createElement("div");
    div.className = `canal${activo ? "" : " inactivo"}`;
    const porcentajeNivel = Math.min(100, Math.round((canal.nivel_rms || 0) * 400));
    div.innerHTML = `<div>${canal.canal}</div><div class="nivel"><div class="nivel-relleno" style="width:${porcentajeNivel}%"></div></div>`;
    elCanales.appendChild(div);
  }
  if ((datosEstado.canales || []).length === 0) {
    elCanales.innerHTML = '<span style="color:var(--gris);font-size:0.85rem">Ningún micrófono conectado todavía.</span>';
  }

  elCuerpoTabla.innerHTML = "";
  for (const estudiante of datosEstado.estudiantes || []) {
    const fila = document.createElement("tr");
    if (estudiante.estado === "repetir") fila.className = "resaltado";
    fila.innerHTML = `
      <td>${estudiante.nombre}</td>
      <td><span class="insignia ${estudiante.estado}">${ETIQUETAS_ESTADO[estudiante.estado] || estudiante.estado}</span></td>
      <td>${formatearHora(estudiante.hora_marca_s)}</td>
      <td class="acciones-fila-llamado"></td>
      <td class="acciones-fila"></td>
    `;
    const celdaLlamado = fila.querySelector(".acciones-fila-llamado");
    const botonLlamar = document.createElement("button");
    botonLlamar.className = "chico";
    botonLlamar.textContent = "Llamar";
    botonLlamar.title = "Fijar el llamado a mano (respaldo si el reconocimiento de voz del profesor falla)";
    botonLlamar.addEventListener("click", () => fijarLlamadoManual(estudiante.id));
    celdaLlamado.appendChild(botonLlamar);

    const celdaAcciones = fila.querySelector(".acciones-fila");
    const botonPresente = document.createElement("button");
    botonPresente.className = "chico primario";
    botonPresente.textContent = "Presente";
    botonPresente.addEventListener("click", () => confirmarManual(estudiante.id, true));
    const botonAusente = document.createElement("button");
    botonAusente.className = "chico peligro";
    botonAusente.textContent = "Ausente";
    botonAusente.addEventListener("click", () => confirmarManual(estudiante.id, false));
    celdaAcciones.appendChild(botonPresente);
    celdaAcciones.appendChild(botonAusente);
    elCuerpoTabla.appendChild(fila);
  }
}
