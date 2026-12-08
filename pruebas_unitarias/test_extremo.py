"""PDF real -> indice -> pregunta -> web y evaluacion, con modelos simulados."""
import json
import socket
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from rag.config import Config
from rag.llm import LLM, ErrorLLM
from rag.pipeline import HydroRAG
from pruebas_unitarias.comun import (AlmacenMemoria, EmbeddingsFalsos, LLMGuion, RerankerFalso)

reportlab = pytest.importorskip("reportlab")
NOMBRE = "Balance hidrico y calidad del agua subterranea en el acuifero del valle del Mezquital Mexico CEntral.pdf"
FRASE = "La recarga media anual del acuifero del Mezquital es de 515.4 hm3."
BUENA = {"hay_informacion": True, "citas": [{"fragmento": 1, "cita": FRASE}], "calculos": [],
         "respuesta": "La recarga media anual es de 515.4 hm3."}
SI = {"respaldada": True, "problema": ""}


def crear_pdf(ruta):
    from reportlab.lib import colors
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Table, TableStyle
    e = getSampleStyleSheet()["Normal"]
    tabla = Table([["Pozo", "Nitratos mg/L"], ["Tula", "45.2"], ["Actopan", "12.8"]],
                  style=TableStyle([("GRID", (0, 0), (-1, -1), 0.5, colors.black)]))
    SimpleDocTemplate(str(ruta)).build([
        Paragraph("Introduccion general sobre el area de estudio y su geologia regional.", e),
        PageBreak(), Paragraph(FRASE, e), Paragraph("Tabla 1. Nitratos por pozo.", e), tabla])


def crear_rag(tmp_path, llm):
    crear_pdf(tmp_path / NOMBRE)
    cfg = Config(carpeta_documentos=tmp_path)
    rag = HydroRAG(cfg, AlmacenMemoria(), EmbeddingsFalsos(), RerankerFalso(), lambda p: llm)
    rag.indexar()
    rag.cargar()
    return rag


def test_de_pdf_a_respuesta(tmp_path):
    rag = crear_rag(tmp_path, LLMGuion(BUENA, SI))
    assert any(c.tipo == "tabla" and "Tula | 45.2" in c.texto for c in rag.chunks.values())
    r = rag.responder("¿Cuál es la recarga media anual del acuífero del Mezquital?")
    assert not r["abstencion"], r["problemas"]
    assert r["fragmentos"][0]["pagina"] == 2
    r = rag.responder("zzz qqq xxx")
    assert r["motivo"] == "sin_evidencia"


def test_evaluacion(tmp_path):
    import pandas as pd
    from evaluacion.evaluar import evaluar_una, guardar, leer_resultados, resumir
    from evaluacion.preguntas import cargar_preguntas, extraer_paginas

    assert extraer_paginas("p. 3-5, 9 / Tabla 2") == [3, 4, 5, 9]
    assert extraer_paginas("pp. 2 y p. 7") == [2, 7]
    xlsx = tmp_path / "preguntas.xlsx"
    pd.DataFrame([
        {"ID": "P1", "Nivel": 1, "Documento": "D03", "Pregunta": "¿Recarga media anual del Mezquital?",
         "Respuesta esperada": "515.4 hm3", "Evidencia (página / tabla)": "p. 2"},
        {"ID": "P2", "Nivel": 4, "Documento": "D03", "Pregunta": "zzz qqq", "Respuesta esperada": "No está",
         "Evidencia (página / tabla)": "— (ausente)"},
    ]).to_excel(xlsx, sheet_name="Hoja1", index=False)
    preguntas = cargar_preguntas(xlsx)
    rag = crear_rag(tmp_path, LLMGuion(BUENA, SI))
    juez = LLMGuion({"veredicto": "correcta", "inventa": False, "razon": "ok"})
    filas = [evaluar_una(rag, juez, p, "ollama", False) for p in preguntas]
    assert [f["veredicto"] for f in filas] == ["correcta", "correcta"], filas
    assert filas[0]["rango_pagina"] == 1
    guardar(filas, tmp_path / "r.xlsx")
    resumen = dict(resumir(leer_resultados(tmp_path / "r.xlsx")))
    assert resumen["RESPUESTAS CORRECTAS"].startswith("2/2")
    assert resumen["Objetivo (95 % correctas y 0 alucinaciones)"] == "CUMPLE"


class Falso(BaseHTTPRequestHandler):
    recibidas = []

    def do_POST(self):
        cuerpo = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        Falso.recibidas.append((self.path, cuerpo))
        if self.path == "/api/chat":
            codigo, r = (400, {"error": "think"}) if "think" in cuerpo else (200, {"message": {"content": "hola"}})
        else:
            codigo, r = 200, {"choices": [{"message": {"content": "hola"}}]}
        self.send_response(codigo)
        self.end_headers()
        self.wfile.write(json.dumps(r).encode())

    def log_message(self, *a):
        pass


def test_clientes_llm(monkeypatch):
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")
    s = ThreadingHTTPServer(("127.0.0.1", 0), Falso)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{s.server_port}"
    cfg = Config(ollama_url=url, deepseek_url=url, deepseek_clave="x", openai_clave="")
    assert LLM(cfg, "ollama").chat([], {}) == "hola"
    assert Falso.recibidas[0][1]["options"]["num_ctx"] == cfg.ollama_num_ctx
    assert LLM(cfg, "deepseek").chat([], {}) == "hola"
    assert Falso.recibidas[-1][1]["model"] == cfg.deepseek_modelo
    with pytest.raises(ErrorLLM):
        LLM(cfg, "openai").chat([], {})
    s.shutdown()


def test_web(tmp_path, monkeypatch):
    import uvicorn
    from app.server import crear_app
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")
    rag = crear_rag(tmp_path, LLMGuion(BUENA, SI))
    rag.calentar = lambda: None
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        puerto = s.getsockname()[1]
    servidor = uvicorn.Server(uvicorn.Config(crear_app(rag), port=puerto, log_level="error"))
    threading.Thread(target=servidor.run, daemon=True).start()
    base = f"http://127.0.0.1:{puerto}"

    def pedir(ruta, cuerpo=None, cabeceras=None):
        req = urllib.request.Request(base + ruta, data=cuerpo, headers=cabeceras or {})
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                return r.status, r.read()
        except urllib.error.HTTPError as e:
            return e.code, e.read()

    for _ in range(100):
        try:
            if json.loads(pedir("/api/estado")[1])["listo"]:
                break
        except OSError:
            pass
        time.sleep(0.1)
    cabecera = {"Content-Type": "application/json"}
    codigo, cuerpo = pedir("/api/preguntar", json.dumps(
        {"pregunta": "¿Recarga media anual del Mezquital?", "proveedor": "ollama"}).encode(), cabecera)
    assert codigo == 200 and "515.4" in json.loads(cuerpo)["respuesta"]
    assert pedir("/api/preguntar", b"[]", cabecera)[0] == 400
    assert pedir("/documentos/" + urllib.request.quote(NOMBRE))[0] == 200
    assert pedir("/documentos/..%2F..%2Fetc%2Fpasswd")[0] == 404
    assert pedir("/", cabeceras={"Host": "malo.example"})[0] == 400
    assert pedir("/static/app.js")[0] == 200
    servidor.should_exit = True
