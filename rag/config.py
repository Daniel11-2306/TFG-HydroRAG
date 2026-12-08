"""Configuracion unica de HydroRAG. Todo se puede cambiar desde el archivo .env"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    load_dotenv = None

RAIZ = Path(__file__).resolve().parent.parent

if load_dotenv:
    load_dotenv(RAIZ / ".env")


def _txt(nombre: str, defecto: str) -> str:
    return os.getenv(nombre, defecto).strip()


def _int(nombre: str, defecto: int) -> int:
    return int(_txt(nombre, str(defecto)))


def _float(nombre: str, defecto: float) -> float:
    return float(_txt(nombre, str(defecto)))


def _bool(nombre: str, defecto: bool) -> bool:
    return _txt(nombre, "true" if defecto else "false").lower() in {"1", "true", "si", "sí", "yes"}


@dataclass
class Config:
    # Documentos
    carpeta_documentos: Path = field(
        default_factory=lambda: RAIZ / _txt("CARPETA_DOCUMENTOS", "data/documents"))

    # PostgreSQL + pgvector (mismas variables que ya usas)
    pg_host: str = field(default_factory=lambda: _txt("POSTGRES_HOST", "localhost"))
    pg_port: str = field(default_factory=lambda: _txt("POSTGRES_PORT", "5432"))
    pg_db: str = field(default_factory=lambda: _txt("POSTGRES_DB", "hydrorag"))
    pg_user: str = field(default_factory=lambda: _txt("POSTGRES_USER", "postgres"))
    pg_password: str = field(default_factory=lambda: os.getenv("POSTGRES_PASSWORD", ""))
    tabla: str = field(default_factory=lambda: _txt("TABLA_VECTORES", "hydrorag_chunks"))

    # Modelos de recuperacion (multilingues, funcionan bien en espanol)
    modelo_embeddings: str = field(default_factory=lambda: _txt("MODELO_EMBEDDINGS", "BAAI/bge-m3"))
    modelo_reranker: str = field(
        default_factory=lambda: _txt("MODELO_RERANKER", "BAAI/bge-reranker-v2-m3"))

    # Fragmentacion
    tam_chunk: int = field(default_factory=lambda: _int("TAM_CHUNK", 1000))
    solape: int = field(default_factory=lambda: _int("SOLAPE_CHUNK", 150))

    # Recuperacion
    k_denso: int = field(default_factory=lambda: _int("K_DENSO", 40))
    k_lexico: int = field(default_factory=lambda: _int("K_LEXICO", 40))
    k_rerank: int = field(default_factory=lambda: _int("K_RERANK", 50))
    k_final: int = field(default_factory=lambda: _int("K_FINAL", 6))
    max_contexto: int = field(default_factory=lambda: _int("MAX_CONTEXTO_CARACTERES", 14000))
    umbral_evidencia: float = field(default_factory=lambda: _float("UMBRAL_EVIDENCIA", 0.01))
    multiconsulta: bool = field(
    default_factory=lambda: _bool(
        "MULTICONSULTA",
        False
    ))

    # Generacion
    proveedor: str = field(default_factory=lambda: _txt("PROVEEDOR_LLM", "ollama"))
    ollama_url: str = field(default_factory=lambda: _txt("OLLAMA_URL", "http://localhost:11434"))
    ollama_modelo: str = field(default_factory=lambda: _txt("OLLAMA_MODELO", "qwen3.5:9b"))
    ollama_num_ctx: int = field(default_factory=lambda: _int("OLLAMA_NUM_CTX", 8192))
    openai_url: str = field(default_factory=lambda: _txt("OPENAI_URL", "https://api.openai.com/v1"))
    openai_modelo: str = field(default_factory=lambda: _txt("OPENAI_MODELO", "gpt-6-luna"))
    openai_clave: str = field(default_factory=lambda: _txt("OPENAI_API_KEY", ""))
    deepseek_url: str = field(
        default_factory=lambda: _txt("DEEPSEEK_URL", "https://api.deepseek.com"))
    deepseek_modelo: str = field(default_factory=lambda: _txt("DEEPSEEK_MODELO", "deepseek-flash"))
    deepseek_clave: str = field(default_factory=lambda: _txt("DEEPSEEK_API_KEY", ""))

    # Anti-alucinaciones
    verificador_llm: bool = field(default_factory=lambda: _bool("VERIFICADOR_LLM", True))
    intentos: int = field(default_factory=lambda: _int("INTENTOS_GENERACION", 2))

    def nombre_modelo(self, proveedor: str) -> str:
        return {"ollama": self.ollama_modelo, "openai": self.openai_modelo,
                "deepseek": self.deepseek_modelo}.get(proveedor, "")


    #modo adaptativo
    modo_adaptativo: bool = field(
    default_factory=lambda: _bool(
        "MODO_ADAPTATIVO",
        False
    ))



