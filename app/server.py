"""Servidor web local de HydroRAG (Starlette)."""
from __future__ import annotations

import threading
import traceback
from contextlib import asynccontextmanager
from pathlib import Path

from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.middleware import Middleware
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from rag.llm import PROVEEDORES, ErrorLLM
from rag.pipeline import HydroRAG, IndiceNoDisponible

ESTATICOS = Path(__file__).resolve().parent / "static"


def crear_app(rag: HydroRAG | None = None) -> Starlette:
    rag = rag or HydroRAG()
    situacion = {"listo": False, "error": None}
    turno = threading.Lock()   # los modelos locales atienden una pregunta a la vez

    def preparar() -> None:
        try:
            rag.cargar()
            rag.calentar()
            situacion["listo"] = True
        except Exception as error:
            traceback.print_exc()
            situacion["error"] = str(error)

    @asynccontextmanager
    async def ciclo(app):
        threading.Thread(target=preparar, daemon=True).start()
        yield

    async def inicio(request: Request):
        return FileResponse(ESTATICOS / "index.html")

    async def estado(request: Request):
        cfg = rag.cfg
        claves = {"ollama": True, "openai": bool(cfg.openai_clave),
                  "deepseek": bool(cfg.deepseek_clave)}
        return JSONResponse({
            **situacion,
            "documentos": rag.documentos() if situacion["listo"] else [],
            "proveedor_defecto": cfg.proveedor,
            "proveedores": [{"id": p, "modelo": cfg.nombre_modelo(p), "disponible": claves[p]}
                            for p in PROVEEDORES],
        })

    def responder(pregunta: str, proveedor: str) -> dict:
        with turno:
            return rag.responder(pregunta, proveedor)

    def fallo(mensaje: str, codigo: int):
        return JSONResponse({"error": mensaje}, status_code=codigo)

    async def preguntar(request: Request):
        if not request.headers.get("content-type", "").startswith("application/json"):
            return fallo("Se esperaba JSON.", 415)
        try:
            datos = await request.json()
            pregunta = str(datos.get("pregunta", "")).strip()
            proveedor = str(datos.get("proveedor") or rag.cfg.proveedor)
        except (ValueError, AttributeError):
            return fallo("La solicitud no es válida.", 400)
        if not 3 <= len(pregunta) <= 1000:
            return fallo("Escribe una pregunta de entre 3 y 1000 caracteres.", 400)
        if proveedor not in PROVEEDORES:
            return fallo("Modelo no válido.", 400)
        if not situacion["listo"]:
            return fallo(situacion["error"] or "Los modelos todavía se están cargando.", 503)
        try:
            return JSONResponse(await run_in_threadpool(responder, pregunta, proveedor))
        except ErrorLLM as error:
            return fallo(str(error), 502)
        except IndiceNoDisponible as error:
            return fallo(str(error), 503)
        except Exception as error:
            traceback.print_exc()
            return fallo(f"Error interno ({type(error).__name__}). Revisa la terminal.", 500)

    async def documento(request: Request):
        nombre = request.path_params["nombre"]
        conocidos = {d["nombre"] for d in rag.documentos()}
        ruta = rag.cfg.carpeta_documentos / nombre
        if nombre not in conocidos or not ruta.is_file():
            return fallo("Documento no encontrado.", 404)
        return FileResponse(ruta, media_type="application/pdf", filename=nombre,
                            content_disposition_type="inline")

    return Starlette(
        lifespan=ciclo,
        middleware=[Middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])],
        routes=[
            Route("/", inicio),
            Route("/api/estado", estado),
            Route("/api/preguntar", preguntar, methods=["POST"]),
            Route("/documentos/{nombre}", documento),
            Mount("/static", StaticFiles(directory=ESTATICOS)),
        ])


def servir(puerto: int = 8000) -> None:
    import uvicorn
    print(f"\nHydroRAG disponible en  http://127.0.0.1:{puerto}\n")
    uvicorn.run(crear_app(), host="127.0.0.1", port=puerto, log_level="warning")
