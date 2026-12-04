"""Parser del Excel de evaluacion."""

import re

import pandas as pd


RUTA_EXCEL = "preguntas.xlsx"


def extraer_documentos(campo: str) -> list[str]:
    if not isinstance(campo, str):
        return []
    return re.findall(r"D\d{2}", campo)


def extraer_paginas(campo: str) -> list[int]:
    if not isinstance(campo, str):
        return []
    if campo.strip().startswith("—"):
        return []
    paginas = set()
    for m in re.finditer(
        r"p\.\s*(\d+(?:\s*-\s*\d+)?(?:[\s,;y]+p?\.?\s*\d+(?:\s*-\s*\d+)?)*)",
        campo,
    ):
        bloque = m.group(1)
        for num in re.findall(r"\d+", bloque):
            paginas.add(int(num))
    return sorted(paginas)


def es_abstencion(evidencia: str) -> bool:
    if not isinstance(evidencia, str):
        return False
    return evidencia.strip().startswith("—") or "(ausente" in evidencia


def cargar_preguntas() -> list[dict]:
    df = pd.read_excel(RUTA_EXCEL, sheet_name="Hoja1")
    preguntas = []
    for _, fila in df.iterrows():
        evidencia = fila.get("Evidencia (página / tabla)", "")
        preguntas.append({
            "id": fila["ID"],
            "nivel": int(fila["Nivel"]),
            "documentos": extraer_documentos(fila["Documento"]),
            "pregunta": fila["Pregunta"],
	"respuesta_esperada": fila["Respuesta esperada"],
            "evidencia_raw": evidencia,
            "paginas": extraer_paginas(evidencia),
            "abstencion": es_abstencion(evidencia),
        })
    return preguntas
