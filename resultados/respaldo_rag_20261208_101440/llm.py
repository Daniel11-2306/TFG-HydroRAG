"""Clientes de Ollama, OpenAI y DeepSeek usando solo la biblioteca estandar."""
from __future__ import annotations

import json
import re
import urllib.error
import urllib.request

from rag.config import Config

PROVEEDORES = ("ollama", "openai", "deepseek")


class ErrorLLM(RuntimeError):
    pass


def _post(url: str, cuerpo: dict, cabeceras: dict, espera: int = 600) -> dict:
    peticion = urllib.request.Request(
        url, data=json.dumps(cuerpo).encode("utf-8"),
        headers={"Content-Type": "application/json", **cabeceras}, method="POST")
    with urllib.request.urlopen(peticion, timeout=espera) as respuesta:
        return json.loads(respuesta.read().decode("utf-8"))


class LLM:
    def __init__(self, cfg: Config, proveedor: str):
        if proveedor not in PROVEEDORES:
            raise ErrorLLM(f"Proveedor no valido: {proveedor}")
        self.cfg, self.proveedor = cfg, proveedor
        self.modelo = cfg.nombre_modelo(proveedor)

    def chat(self, mensajes: list[dict], esquema: dict) -> str:
        try:
            if self.proveedor == "ollama":
                return self._ollama(mensajes, esquema)
            return self._compatible_openai(mensajes)
        except urllib.error.HTTPError as error:
            detalle = error.read().decode("utf-8", "replace")[:400]
            if self.proveedor == "ollama" and error.code == 404:
                raise ErrorLLM(f"Ollama no tiene el modelo. Ejecuta: ollama pull {self.modelo}")
            raise ErrorLLM(f"{self.proveedor} respondio {error.code}: {detalle}")
        except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
            pista = " Verifica que Ollama este abierto." if self.proveedor == "ollama" else ""
            raise ErrorLLM(f"No se pudo conectar con {self.proveedor}: {error}.{pista}")

    def _ollama(self, mensajes: list[dict], esquema: dict) -> str:
        cuerpo = {
            "model": self.modelo, "messages": mensajes, "stream": False, "format": esquema,
            "think": False,
            "options": {"temperature": 0, "seed": 42, "num_ctx": self.cfg.ollama_num_ctx},
        }
        url = self.cfg.ollama_url.rstrip("/") + "/api/chat"
        try:
            datos = _post(url, cuerpo, {})
        except urllib.error.HTTPError as error:
            if error.code != 400:
                raise
            cuerpo.pop("think")  # modelos o versiones que no aceptan esta opcion
            datos = _post(url, cuerpo, {})
        return datos["message"]["content"]

    def _compatible_openai(self, mensajes: list[dict]) -> str:
        es_openai = self.proveedor == "openai"
        clave = self.cfg.openai_clave if es_openai else self.cfg.deepseek_clave
        if not clave:
            variable = "OPENAI_API_KEY" if es_openai else "DEEPSEEK_API_KEY"
            raise ErrorLLM(f"Falta {variable} en el archivo .env")
        base = self.cfg.openai_url if es_openai else self.cfg.deepseek_url
        cuerpo = {"model": self.modelo, "messages": mensajes,
                  "response_format": {"type": "json_object"}}
        if es_openai:
            cuerpo["reasoning_effort"] = "low"
        else:
            cuerpo.update({"temperature": 0, "thinking": {"type": "disabled"}})
        datos = _post(base.rstrip("/") + "/chat/completions", cuerpo,
                      {"Authorization": f"Bearer {clave}"})
        return datos["choices"][0]["message"]["content"]


def extraer_json(texto: str) -> dict | None:
    """Obtiene el primer objeto JSON de la respuesta, aunque venga con texto alrededor."""
    texto = re.sub(r"<think>.*?</think>", "", texto or "", flags=re.DOTALL)
    decodificador = json.JSONDecoder()
    for m in re.finditer(r"\{", texto):
        try:
            valor, _ = decodificador.raw_decode(texto[m.start():])
        except json.JSONDecodeError:
            continue
        if isinstance(valor, dict):
            return valor
    return None
