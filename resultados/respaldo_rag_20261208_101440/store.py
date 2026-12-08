"""Almacen en PostgreSQL + pgvector (tabla propia, sin duplicados)."""
from __future__ import annotations

import json
import re

from rag.config import Config
from rag.splitter import Chunk


def _vector(v: list[float]) -> str:
    return "[" + ",".join(f"{x:.8f}" for x in v) + "]"


class AlmacenPg:
    def __init__(self, cfg: Config):
        if not re.fullmatch(r"[a-z_][a-z0-9_]{0,50}", cfg.tabla):
            raise ValueError("TABLA_VECTORES solo admite minusculas, numeros y guion bajo")
        self.cfg = cfg
        self.tabla = cfg.tabla
        self.meta = f"{cfg.tabla}_meta"

    def _conectar(self):
        import psycopg
        return psycopg.connect(
            host=self.cfg.pg_host, port=self.cfg.pg_port, dbname=self.cfg.pg_db,
            user=self.cfg.pg_user, password=self.cfg.pg_password)

    def reconstruir(self, chunks: list[Chunk], vectores: list[list[float]], meta: dict) -> None:
        """Reemplaza el indice completo en una sola transaccion."""
        dim = len(vectores[0])
        with self._conectar() as con, con.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
            cur.execute(f"DROP TABLE IF EXISTS {self.tabla}")
            cur.execute(f"DROP TABLE IF EXISTS {self.meta}")
            cur.execute(
                f"""CREATE TABLE {self.tabla} (
                    id text PRIMARY KEY, documento text NOT NULL, pagina int NOT NULL,
                    etiqueta text NOT NULL, orden int NOT NULL, tipo text NOT NULL,
                    contenido text NOT NULL, embedding vector({dim}) NOT NULL)""")
            cur.executemany(
                f"INSERT INTO {self.tabla} VALUES (%s,%s,%s,%s,%s,%s,%s,%s::vector)",
                [(c.id, c.documento, c.pagina, c.etiqueta, c.orden, c.tipo, c.texto, _vector(v))
                 for c, v in zip(chunks, vectores)])
            cur.execute(f"CREATE TABLE {self.meta} (datos text NOT NULL)")
            cur.execute(f"INSERT INTO {self.meta} VALUES (%s)", (json.dumps(meta),))

    def leer_meta(self) -> dict | None:
        with self._conectar() as con, con.cursor() as cur:
            cur.execute("SELECT to_regclass(%s)", (self.meta,))
            if cur.fetchone()[0] is None:
                return None
            cur.execute(f"SELECT datos FROM {self.meta} LIMIT 1")
            fila = cur.fetchone()
            return json.loads(fila[0]) if fila else None

    def cargar_chunks(self) -> list[Chunk]:
        with self._conectar() as con, con.cursor() as cur:
            cur.execute(f"""SELECT id, documento, pagina, etiqueta, orden, tipo, contenido
                            FROM {self.tabla} ORDER BY documento, orden""")
            return [Chunk(*fila) for fila in cur.fetchall()]

    def buscar_denso(self, vector: list[float], k: int) -> list[str]:
        """Ids ordenados por cercania. Busqueda exacta: el corpus es pequeno."""
        with self._conectar() as con, con.cursor() as cur:
            cur.execute(f"SELECT id FROM {self.tabla} ORDER BY embedding <=> %s::vector LIMIT %s",
                        (_vector(vector), k))
            return [fila[0] for fila in cur.fetchall()]
