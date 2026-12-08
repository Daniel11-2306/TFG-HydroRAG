"""Lectura de preguntas.xlsx."""
from __future__ import annotations

import re
from pathlib import Path

_PAGINAS = re.compile(
    r"\bpp?\.\s*(\d+(?:\s*[-–]\s*\d+)?(?:\s*(?:,|;|\by\b)\s*(?:pp?\.\s*)?\d+(?:\s*[-–]\s*\d+)?)*)")


def extraer_documentos(campo) -> list[str]:
    return re.findall(r"D\d{2}", campo) if isinstance(campo, str) else []


def extraer_paginas(campo) -> list[int]:
    if not isinstance(campo, str) or campo.strip().startswith("—"):
        return []
    paginas: set[int] = set()
    for bloque in _PAGINAS.finditer(campo):
        for ini, fin in re.findall(r"(\d+)(?:\s*[-–]\s*(\d+))?", bloque.group(1)):
            a, b = int(ini), int(fin or ini)
            paginas.update(range(a, b + 1) if a <= b <= a + 30 else (a, b))
    return sorted(paginas)


def es_abstencion(evidencia) -> bool:
    return isinstance(evidencia, str) and (
        evidencia.strip().startswith("—") or "(ausente" in evidencia)


def cargar_preguntas(ruta: Path, hoja: str = "Hoja1") -> list[dict]:
    import pandas as pd

    tabla = pd.read_excel(ruta, sheet_name=hoja)
    necesarias = ["ID", "Nivel", "Documento", "Pregunta", "Respuesta esperada",
                  "Evidencia (página / tabla)"]
    faltan = [c for c in necesarias if c not in tabla.columns]
    if faltan:
        raise ValueError(f"Faltan columnas en {ruta}: {faltan}")
    preguntas = []
    for _, fila in tabla.iterrows():
        if pd.isna(fila["ID"]) or pd.isna(fila["Pregunta"]):
            continue
        evidencia = fila["Evidencia (página / tabla)"]
        esperada = fila["Respuesta esperada"]
        preguntas.append({
            "id": str(fila["ID"]),
            "nivel": "" if pd.isna(fila["Nivel"]) else str(fila["Nivel"]).removesuffix(".0"),
            "documentos": extraer_documentos(fila["Documento"]),
            "pregunta": str(fila["Pregunta"]),
            "esperada": "" if pd.isna(esperada) else str(esperada),
            "paginas": extraer_paginas(evidencia),
            "abstencion": es_abstencion(evidencia),
        })
    return preguntas
