"""Servidor de la página de grabación de voces.

Guarda los audios únicamente en esta máquina, bajo grabaciones/.
Se inicia normalmente con lanzar.py, que define REGISTRO_PIN y
REGISTRO_PIN_ADMIN antes de levantar uvicorn.
"""

import csv
import io
import json
import os
import re
import shutil
import sys
import threading
import time
import unicodedata
import wave
import zipfile
from pathlib import Path
from typing import Optional

try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except AttributeError:
    pass

import qrcode
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

BASE_DIR = Path(__file__).resolve().parent
ESTATICOS_DIR = BASE_DIR / "estaticos"
GRABACIONES_DIR = BASE_DIR / "grabaciones"
ESTUDIANTES_CSV = BASE_DIR / "estudiantes.csv"
URL_PUBLICA_ARCHIVO = BASE_DIR / "url_publica.txt"

MAX_ARCHIVO_BYTES = 2 * 1024 * 1024
MAX_ESPACIO_BYTES = 2 * 1024 * 1024 * 1024
RANGOS_INDICE = {"presente": (1, 8), "frase": (1, 2), "nombre": (1, 2)}
ARCHIVOS_ESPERADOS = (
    [f"presente_{i:02d}.wav" for i in range(1, 9)]
    + [f"frase_{i:02d}.wav" for i in range(1, 3)]
    + [f"nombre_{i:02d}.wav" for i in range(1, 3)]
)

VENTANA_SEGUNDOS = 60
MAX_INTENTOS = 10
_intentos_fallidos: dict[str, list[float]] = {}
_bloqueo_intentos = threading.Lock()


def normalizar_nombre(nombre: str) -> str:
    nombre = nombre.strip().lower()
    nombre = unicodedata.normalize("NFKD", nombre)
    nombre = "".join(c for c in nombre if not unicodedata.combining(c))
    nombre = re.sub(r"[^a-z0-9]+", "_", nombre)
    nombre = re.sub(r"_+", "_", nombre).strip("_")
    return nombre


def _registrar_intento_fallido(clave: str) -> None:
    ahora = time.time()
    with _bloqueo_intentos:
        intentos = _intentos_fallidos.setdefault(clave, [])
        intentos.append(ahora)
        intentos[:] = [t for t in intentos if ahora - t < VENTANA_SEGUNDOS]


def _demasiados_intentos(clave: str) -> bool:
    ahora = time.time()
    with _bloqueo_intentos:
        intentos = _intentos_fallidos.get(clave, [])
        intentos[:] = [t for t in intentos if ahora - t < VENTANA_SEGUNDOS]
        return len(intentos) >= MAX_INTENTOS


def _ip_de(request: Request) -> str:
    return request.client.host if request.client else "desconocido"


_bloqueos_carpeta: dict[str, threading.Lock] = {}
_bloqueo_registro_candados = threading.Lock()


def bloqueo_de(carpeta: Path) -> threading.Lock:
    """Candado por carpeta de estudiante, para que dos subidas casi simultáneas
    del mismo estudiante no se pisen al leer y escribir metadatos.json."""
    clave = str(carpeta)
    with _bloqueo_registro_candados:
        if clave not in _bloqueos_carpeta:
            _bloqueos_carpeta[clave] = threading.Lock()
        return _bloqueos_carpeta[clave]


async def exigir_pin(request: Request, x_pin: Optional[str] = Header(default=None)):
    ip = _ip_de(request)
    if _demasiados_intentos(ip):
        raise HTTPException(status_code=429, detail="Demasiados intentos. Espera un minuto.")
    pin_esperado = os.environ.get("REGISTRO_PIN", "")
    if not pin_esperado or x_pin != pin_esperado:
        _registrar_intento_fallido(ip)
        raise HTTPException(status_code=401, detail="PIN incorrecto")


async def exigir_pin_admin(
    request: Request,
    x_pin_admin: Optional[str] = Header(default=None),
    pin_admin: Optional[str] = None,
):
    ip = "admin_" + _ip_de(request)
    if _demasiados_intentos(ip):
        raise HTTPException(status_code=429, detail="Demasiados intentos. Espera un minuto.")
    pin_esperado = os.environ.get("REGISTRO_PIN_ADMIN", "")
    recibido = x_pin_admin or pin_admin
    if not pin_esperado or recibido != pin_esperado:
        _registrar_intento_fallido(ip)
        raise HTTPException(status_code=401, detail="PIN de administrador incorrecto")


def espacio_usado_bytes() -> int:
    total = 0
    if GRABACIONES_DIR.exists():
        for ruta in GRABACIONES_DIR.rglob("*"):
            if ruta.is_file():
                total += ruta.stat().st_size
    return total


def validar_wav(datos: bytes) -> tuple[bool, str]:
    if len(datos) > MAX_ARCHIVO_BYTES:
        return False, "El archivo es demasiado grande."
    if len(datos) < 44 or datos[:4] != b"RIFF" or datos[8:12] != b"WAVE":
        return False, "No es un archivo WAV válido."
    try:
        with wave.open(io.BytesIO(datos), "rb") as w:
            if w.getnchannels() != 1:
                return False, "El audio debe ser mono."
            if w.getframerate() != 16000:
                return False, "La frecuencia debe ser 16000 Hz."
            if w.getsampwidth() != 2:
                return False, "El audio debe ser de 16 bits."
    except wave.Error as error:
        return False, f"WAV inválido: {error}"
    return True, ""


def leer_metadatos(carpeta: Path) -> dict:
    archivo = carpeta / "metadatos.json"
    if archivo.exists():
        try:
            return json.loads(archivo.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return {}
    return {}


def escribir_metadatos(carpeta: Path, meta: dict) -> None:
    (carpeta / "metadatos.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def actualizar_metadatos_archivo(carpeta: Path, nombre_archivo: str, duracion: float, nivel_rms: float) -> None:
    meta = leer_metadatos(carpeta)
    meta.setdefault("archivos", [])
    meta["archivos"] = [a for a in meta["archivos"] if a.get("nombre") != nombre_archivo]
    meta["archivos"].append(
        {
            "nombre": nombre_archivo,
            "duracion_segundos": round(duracion, 3),
            "nivel_rms": round(nivel_rms, 5),
            "fecha_hora": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
    )
    escribir_metadatos(carpeta, meta)


app = FastAPI(title="Registro de voces")


@app.on_event("startup")
async def al_iniciar():
    GRABACIONES_DIR.mkdir(exist_ok=True)
    if not os.environ.get("REGISTRO_PIN") or not os.environ.get("REGISTRO_PIN_ADMIN"):
        print(
            "ADVERTENCIA: define REGISTRO_PIN y REGISTRO_PIN_ADMIN "
            "(usa lanzar.py en vez de ejecutar este archivo directamente)."
        )


@app.get("/")
async def pagina_inicio():
    return FileResponse(ESTATICOS_DIR / "index.html")


@app.get("/admin")
async def pagina_admin():
    return FileResponse(ESTATICOS_DIR / "admin.html")


app.mount("/estaticos", StaticFiles(directory=str(ESTATICOS_DIR)), name="estaticos")


@app.get("/api/estudiantes")
async def listar_estudiantes(_: None = Depends(exigir_pin)):
    if not ESTUDIANTES_CSV.exists():
        return {"estudiantes": []}
    nombres = []
    with open(ESTUDIANTES_CSV, encoding="utf-8-sig", newline="") as f:
        for fila in csv.reader(f):
            if not fila:
                continue
            nombre = fila[0].strip()
            if not nombre or nombre.lower() in ("nombre_completo", "nombre completo"):
                continue
            nombres.append(nombre)
    return {"estudiantes": nombres}


@app.get("/api/progreso")
async def progreso(sesion: int, estudiante: str, _: None = Depends(exigir_pin)):
    slug = normalizar_nombre(estudiante)
    carpeta = GRABACIONES_DIR / f"sesion{sesion}" / slug
    archivos_presentes = sorted(p.name for p in carpeta.glob("*.wav")) if carpeta.exists() else []
    meta = leer_metadatos(carpeta)
    return {
        "slug": slug,
        "archivos": archivos_presentes,
        "completo": sorted(archivos_presentes) == sorted(ARCHIVOS_ESPERADOS),
        "consentimiento": bool(meta.get("consentimiento", {}).get("aceptado")),
    }


@app.post("/api/subir")
async def subir(
    sesion: int = Form(...),
    nombre_completo: str = Form(...),
    tipo: str = Form(...),
    indice: int = Form(...),
    duracion: float = Form(0.0),
    nivel_rms: float = Form(0.0),
    archivo: UploadFile = File(...),
    _: None = Depends(exigir_pin),
):
    if tipo not in RANGOS_INDICE:
        raise HTTPException(400, "Tipo de grabación inválido.")
    minimo, maximo = RANGOS_INDICE[tipo]
    if not (minimo <= indice <= maximo):
        raise HTTPException(400, "Índice de grabación inválido.")
    if not (1 <= sesion <= 999):
        raise HTTPException(400, "Sesión inválida.")

    datos = await archivo.read()
    valido, error = validar_wav(datos)
    if not valido:
        raise HTTPException(400, error)

    if espacio_usado_bytes() + len(datos) > MAX_ESPACIO_BYTES:
        raise HTTPException(507, "Espacio de almacenamiento agotado, contacta al responsable del proyecto.")

    slug = normalizar_nombre(nombre_completo)
    if not slug:
        raise HTTPException(400, "Nombre inválido.")

    carpeta = GRABACIONES_DIR / f"sesion{sesion}" / slug
    with bloqueo_de(carpeta):
        carpeta.mkdir(parents=True, exist_ok=True)
        (carpeta / "descartadas").mkdir(exist_ok=True)

        nombre_archivo = f"{tipo}_{indice:02d}.wav"
        destino = carpeta / nombre_archivo
        if destino.exists():
            marca = time.strftime("%Y%m%d_%H%M%S")
            destino.rename(carpeta / "descartadas" / f"{tipo}_{indice:02d}_{marca}.wav")
        destino.write_bytes(datos)

        actualizar_metadatos_archivo(carpeta, nombre_archivo, duracion, nivel_rms)
    return {"ok": True, "archivo": nombre_archivo}


class Dispositivo(BaseModel):
    userAgent: str = ""
    deviceId: str = ""
    sampleRateOriginal: Optional[float] = None
    echoCancellation: Optional[bool] = None
    noiseSuppression: Optional[bool] = None
    autoGainControl: Optional[bool] = None


class Consentimiento(BaseModel):
    sesion: int
    nombre_completo: str
    aceptado: bool
    fecha_hora: str
    texto: str
    dispositivo: Dispositivo


@app.post("/api/consentimiento")
async def consentimiento(datos: Consentimiento, _: None = Depends(exigir_pin)):
    if not datos.aceptado:
        raise HTTPException(400, "El consentimiento debe ser aceptado.")
    slug = normalizar_nombre(datos.nombre_completo)
    if not slug:
        raise HTTPException(400, "Nombre inválido.")
    carpeta = GRABACIONES_DIR / f"sesion{datos.sesion}" / slug
    with bloqueo_de(carpeta):
        carpeta.mkdir(parents=True, exist_ok=True)
        meta = leer_metadatos(carpeta)
        meta["nombre_original"] = datos.nombre_completo
        meta["sesion"] = datos.sesion
        meta["consentimiento"] = {
            "aceptado": True,
            "fecha_hora": datos.fecha_hora,
            "texto": datos.texto,
        }
        meta["dispositivo"] = datos.dispositivo.dict()
        meta.setdefault("archivos", [])
        escribir_metadatos(carpeta, meta)
    return {"ok": True}


@app.get("/api/admin/estado")
async def admin_estado(sesion: int, _: None = Depends(exigir_pin_admin)):
    carpeta_sesion = GRABACIONES_DIR / f"sesion{sesion}"
    resultado = []
    if carpeta_sesion.exists():
        for carpeta in sorted(p for p in carpeta_sesion.iterdir() if p.is_dir()):
            archivos = sorted(p.name for p in carpeta.glob("*.wav"))
            meta = leer_metadatos(carpeta)
            ultima_fecha = ""
            if meta.get("archivos"):
                ultima_fecha = max(a.get("fecha_hora", "") for a in meta["archivos"])
            resultado.append(
                {
                    "slug": carpeta.name,
                    "nombre_original": meta.get("nombre_original", carpeta.name),
                    "cantidad": len(archivos),
                    "completo": sorted(archivos) == sorted(ARCHIVOS_ESPERADOS),
                    "consentimiento": bool(meta.get("consentimiento", {}).get("aceptado")),
                    "dispositivo": meta.get("dispositivo", {}).get("userAgent", ""),
                    "ultima_fecha": ultima_fecha,
                }
            )
    return {"estudiantes": resultado}


@app.get("/api/admin/zip")
async def admin_zip(sesion: int, _: None = Depends(exigir_pin_admin)):
    carpeta_sesion = GRABACIONES_DIR / f"sesion{sesion}"
    if not carpeta_sesion.exists():
        raise HTTPException(404, "No hay grabaciones para esa sesión.")
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as zf:
        for archivo in carpeta_sesion.rglob("*"):
            if archivo.is_file():
                zf.write(archivo, archivo.relative_to(carpeta_sesion.parent))
    buffer.seek(0)
    nombre = f"sesion{sesion}.zip"
    return StreamingResponse(
        buffer,
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{nombre}"'},
    )


class EliminarPeticion(BaseModel):
    sesion: int
    estudiante: str


@app.post("/api/admin/eliminar")
async def admin_eliminar(datos: EliminarPeticion, _: None = Depends(exigir_pin_admin)):
    slug = normalizar_nombre(datos.estudiante)
    carpeta = GRABACIONES_DIR / f"sesion{datos.sesion}" / slug
    if not carpeta.exists():
        raise HTTPException(404, "No existe esa carpeta.")
    shutil.rmtree(carpeta)
    return {"ok": True}


@app.get("/api/admin/qr")
async def admin_qr(_: None = Depends(exigir_pin_admin)):
    url = URL_PUBLICA_ARCHIVO.read_text(encoding="utf-8").strip() if URL_PUBLICA_ARCHIVO.exists() else ""
    if not url:
        raise HTTPException(404, "Todavía no hay una dirección pública activa.")
    imagen = qrcode.make(url)
    buffer = io.BytesIO()
    imagen.save(buffer, format="PNG")
    buffer.seek(0)
    return StreamingResponse(buffer, media_type="image/png")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("servidor:app", host="0.0.0.0", port=8000, reload=False)
