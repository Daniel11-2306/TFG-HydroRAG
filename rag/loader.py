"""Lectura de PDF: texto limpio por pagina y tablas aparte."""
from __future__ import annotations

import logging
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

logging.getLogger("pdfminer").setLevel(logging.ERROR)


@dataclass
class Pagina:
    documento: str          # nombre del archivo PDF
    pagina: int             # pagina fisica del PDF, empezando en 1
    etiqueta: str           # numero impreso, si el PDF lo declara
    texto: str
    tablas: list[str] = field(default_factory=list)


def limpiar_texto(texto: str) -> str:
    texto = texto.replace("\x00", "").replace("­", "")
    texto = texto.replace("ﬁ", "fi").replace("ﬂ", "fl")
    # une palabras cortadas con guion al final de linea
    texto = re.sub(r"([^\W\d_])-[ \t]*\n[ \t]*([a-záéíóúüñ])", r"\1\2", texto)
    texto = re.sub(r"[ \t]+", " ", texto)
    texto = re.sub(r" ?\n ?", "\n", texto)
    return re.sub(r"\n{3,}", "\n\n", texto).strip()


def _firma(linea: str) -> str:
    return re.sub(r"\d+", "#", linea.strip().lower())


def quitar_encabezados(textos: list[str]) -> list[str]:
    """Elimina lineas de cabecera/pie que se repiten en la mayoria de las paginas."""
    if len(textos) < 4:
        return textos
    conteo: Counter = Counter()
    for t in textos:
        lineas = [l for l in t.split("\n") if l.strip()]
        conteo.update({_firma(l) for l in lineas[:2] + lineas[-2:]})
    repetidas = {f for f, n in conteo.items() if n >= 0.5 * len(textos) and len(f) > 0}
    limpios = []
    for t in textos:
        lineas = [l for l in t.split("\n") if l.strip()]
        n = len(lineas)
        limpios.append("\n".join(
            l for i, l in enumerate(lineas)
            if not ((i < 2 or i >= n - 2) and _firma(l) in repetidas)))
    return limpios


def formatear_tabla(filas: list) -> str | None:
    """Convierte una tabla de pdfplumber en lineas 'a | b | c'. None si no lo parece."""
    limpias = [[" ".join(str(c or "").split()) for c in fila] for fila in filas or []]
    limpias = [f for f in limpias if any(f)]
    if len(limpias) < 2 or max(len(f) for f in limpias) < 2:
        return None
    celdas = [c for f in limpias for c in f]
    llenas = [c for c in celdas if c]
    if len(llenas) < 0.4 * len(celdas) or sum(map(len, llenas)) < 20:
        return None
    if sum(map(len, llenas)) / len(llenas) > 80:   # es texto en columnas, no una tabla
        return None
    return "\n".join(" | ".join(f) for f in limpias)


def _extraer_tablas(ruta: Path) -> dict[int, list[str]]:
    try:
        import pdfplumber
    except ImportError:
        print("  AVISO: pdfplumber no esta instalado; las tablas no se extraen aparte.")
        return {}
    tablas: dict[int, list[str]] = {}
    with pdfplumber.open(str(ruta)) as pdf:
        for numero, pagina in enumerate(pdf.pages, start=1):
            try:
                crudas = pagina.extract_tables()
            except Exception as error:  # un PDF raro no debe detener la indexacion
                print(f"  AVISO: tablas no leidas en pagina {numero}: {error}")
                continue
            buenas = [t for t in (formatear_tabla(c) for c in crudas) if t]
            if buenas:
                tablas[numero] = buenas
    return tablas


def cargar_pdf(ruta: Path) -> list[Pagina]:
    from pypdf import PdfReader

    lector = PdfReader(str(ruta))
    textos = [limpiar_texto(p.extract_text() or "") for p in lector.pages]
    textos = quitar_encabezados(textos)
    try:
        etiquetas = list(lector.page_labels)
    except Exception:
        etiquetas = []
    tablas = _extraer_tablas(ruta)
    return [
        Pagina(ruta.name, i, etiquetas[i - 1] if i <= len(etiquetas) else str(i),
               texto, tablas.get(i, []))
        for i, texto in enumerate(textos, start=1)
    ]


def cargar_documentos(carpeta: Path) -> tuple[list[Pagina], int]:
    carpeta = Path(carpeta)
    if not carpeta.exists():
        raise FileNotFoundError(f"No existe la carpeta de documentos: {carpeta}")
    archivos = sorted(carpeta.glob("*.pdf"))
    if not archivos:
        raise FileNotFoundError(f"No hay archivos PDF en: {carpeta}")
    paginas: list[Pagina] = []
    for archivo in archivos:
        print(f"Leyendo: {archivo.name}")
        propias = cargar_pdf(archivo)
        vacias = [p.pagina for p in propias if len(p.texto) < 100 and not p.tablas]
        print(f"  {len(propias)} paginas, {sum(len(p.tablas) for p in propias)} tablas")
        if vacias:
            print(f"  AVISO: casi sin texto en las paginas {vacias} "
                  "(si son escaneadas o imagenes, necesitan OCR)")
        paginas.extend(propias)
    return paginas, len(archivos)
