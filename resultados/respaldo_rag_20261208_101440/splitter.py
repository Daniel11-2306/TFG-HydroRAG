"""Division en fragmentos, respetando parrafos, frases y filas de tablas."""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

from rag.loader import Pagina


@dataclass(frozen=True)
class Chunk:
    id: str
    documento: str
    pagina: int
    etiqueta: str
    orden: int
    tipo: str      # "texto" o "tabla"
    texto: str

    @property
    def titulo(self) -> str:
        return Path(self.documento).stem.replace("_", " ").strip()

    def para_indexar(self) -> str:
        """El titulo ayuda a distinguir documentos que hablan de temas parecidos."""
        return f"{self.titulo}\n{self.texto}"


def _trozos(texto: str, tam: int, separadores=("\n\n", "\n", ". ", " ")) -> list[str]:
    if len(texto) <= tam:
        return [texto]
    if not separadores:
        return [texto[i:i + tam] for i in range(0, len(texto), tam)]
    sep, resto = separadores[0], separadores[1:]
    partes = texto.split(sep)
    if len(partes) == 1:
        return _trozos(texto, tam, resto)
    salida: list[str] = []
    for i, parte in enumerate(partes):
        if i < len(partes) - 1:
            parte += sep
        salida.extend(_trozos(parte, tam, resto) if len(parte) > tam else [parte])
    return salida


def dividir_texto(texto: str, tam: int = 1000, solape: int = 150) -> list[str]:
    bloques: list[str] = []
    actual: list[str] = []
    largo = 0
    for trozo in _trozos(texto, tam):
        if actual and largo + len(trozo) > tam:
            bloques.append("".join(actual).strip())
            # conserva el final del bloque anterior como solape
            while actual and (largo > solape or largo + len(trozo) > tam):
                largo -= len(actual.pop(0))
        actual.append(trozo)
        largo += len(trozo)
    if actual:
        bloques.append("".join(actual).strip())
    return [b for b in bloques if b]


def dividir_tabla(tabla: str, tam: int) -> list[str]:
    """Si una tabla es larga, la parte por filas repitiendo el encabezado."""
    if len(tabla) <= tam:
        return [tabla]
    cabecera, *filas = tabla.split("\n")
    bloques, actual = [], [cabecera]
    for fila in filas:
        if len(actual) > 1 and len("\n".join(actual + [fila])) > tam:
            bloques.append("\n".join(actual))
            actual = [cabecera]
        actual.append(fila)
    bloques.append("\n".join(actual))
    return bloques


def titulos_de_tablas(texto: str) -> str:
    lineas = [l.strip() for l in texto.split("\n")
              if re.match(r"\s*(tabla|cuadro|table)\s*\.?\s*\d+", l, re.IGNORECASE)]
    return " / ".join(lineas[:4])


def dividir_paginas(paginas: list[Pagina], tam: int = 1000, solape: int = 150) -> list[Chunk]:
    chunks: list[Chunk] = []
    orden: dict[str, int] = {}

    def agregar(p: Pagina, tipo: str, texto: str) -> None:
        n = orden.get(p.documento, 0)
        orden[p.documento] = n + 1
        marca = hashlib.sha1(p.documento.encode("utf-8")).hexdigest()[:10]
        chunks.append(Chunk(f"{marca}-{n}", p.documento, p.pagina, p.etiqueta, n, tipo, texto))

    for p in paginas:
        for bloque in dividir_texto(p.texto, tam, solape):
            if len(bloque) >= 40:
                agregar(p, "texto", bloque)
        titulos = titulos_de_tablas(p.texto)
        for tabla in p.tablas:
            for bloque in dividir_tabla(tabla, int(tam * 1.5)):
                encabezado = f"TABLA. {titulos}\n" if titulos else "TABLA\n"
                agregar(p, "tabla", encabezado + bloque)
    return chunks
