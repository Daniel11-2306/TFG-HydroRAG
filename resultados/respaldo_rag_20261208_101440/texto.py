"""Utilidades de texto en espanol: normalizacion, tokens y numeros."""
from __future__ import annotations

import re
import unicodedata
from decimal import Decimal, InvalidOperation

PALABRAS_VACIAS = frozenset("""
a al algo ante antes como con contra cual cuales cuando de del desde donde dos
durante e el ella ellas ellos en entre era es esa ese eso esta estan este esto
estos fue fueron ha han hasta hay la las le les lo los mas me mi muy no nos o
os otro para pero por porque que quien quienes se segun ser si sin sobre son su
sus tambien tiene tienen u un una uno unos y ya cuanto cuanta cuantos cuantas
""".split())

NUMEROS_EN_LETRAS = {
    "cero": 0, "dos": 2, "tres": 3, "cuatro": 4, "cinco": 5, "seis": 6, "siete": 7,
    "ocho": 8, "nueve": 9, "diez": 10, "once": 11, "doce": 12, "trece": 13,
    "catorce": 14, "quince": 15, "dieciseis": 16, "diecisiete": 17,
    "dieciocho": 18, "diecinueve": 19, "veinte": 20,
}


def sin_acentos(texto: str) -> str:
    descompuesto = unicodedata.normalize("NFKD", texto)
    return "".join(c for c in descompuesto if not unicodedata.combining(c))


def normalizar(texto: str) -> str:
    """Minusculas, sin acentos ni puntuacion, espacios simples."""
    texto = sin_acentos(texto.lower())
    return " ".join(re.findall(r"[a-z0-9]+", texto))


def _raiz(palabra: str) -> str:
    """Quita plurales de forma muy simple (acuiferos -> acuifero)."""
    if len(palabra) > 3 and palabra.endswith("s"):
        palabra = palabra[:-1]
    if len(palabra) > 3 and palabra.endswith("e"):
        palabra = palabra[:-1]
    return palabra


def tokenizar(texto: str) -> list[str]:
    texto = sin_acentos(texto.lower())
    tokens = []
    for t in re.findall(r"\d+(?:[.,]\d+)*|[a-z]+\d*", texto):
        if t[0].isdigit():
            tokens.append(t.replace(",", "."))
        elif t not in PALABRAS_VACIAS and len(t) > 1:
            tokens.append(_raiz(t))
    return tokens


# Un numero que no va pegado a una letra (asi "m3", "NO3" o "D03" no cuentan)
_NUMERO = re.compile(r"(?<![^\W_])\d+(?:[.,]\d+)*")
_MILES_CON_ESPACIO = re.compile(r"(?<![\d.,])\d{1,3}(?:[    ]\d{3})+(?![\d])")


def _decimal(texto: str) -> str | None:
    try:
        valor = Decimal(texto)
    except InvalidOperation:
        return None
    texto = format(valor, "f")
    if "." in texto:
        texto = texto.rstrip("0").rstrip(".")
    return texto or "0"


def variantes_numero(crudo: str) -> frozenset[str]:
    """Interpretaciones posibles de un numero escrito (1,234.5 / 1.234,5 / 12,5)."""
    candidatos: list[str] = []
    puntos, comas = crudo.count("."), crudo.count(",")
    if puntos and comas:
        decimal = "." if crudo.rfind(".") > crudo.rfind(",") else ","
        miles = "," if decimal == "." else "."
        candidatos.append(crudo.replace(miles, "").replace(decimal, "."))
    elif puntos or comas:
        sep = "." if puntos else ","
        if re.fullmatch(rf"\d{{1,3}}(?:{re.escape(sep)}\d{{3}})+", crudo):
            candidatos.append(crudo.replace(sep, ""))
        if crudo.count(sep) == 1:
            candidatos.append(crudo.replace(sep, "."))
        elif not candidatos:
            candidatos.extend(crudo.split(sep))  # p. ej. numeral de seccion 3.2.1
    else:
        candidatos.append(crudo)
    return frozenset(v for v in (_decimal(c) for c in candidatos) if v is not None)


def numeros(texto: str) -> list[tuple[str, frozenset[str]]]:
    """Lista de (texto original, variantes) para cada numero del texto."""
    encontrados = []

    def _unir(m: re.Match) -> str:
        return re.sub(r"\s", "", m.group(0))

    texto = _MILES_CON_ESPACIO.sub(_unir, texto)
    for m in _NUMERO.finditer(texto):
        variantes = variantes_numero(m.group(0))
        if variantes:
            encontrados.append((m.group(0), variantes))
    return encontrados


def numeros_disponibles(texto: str) -> set[str]:
    """Todos los valores que aparecen en un texto fuente (con criterio amplio)."""
    valores: set[str] = set()
    for _, variantes in numeros(texto):
        valores |= variantes
    # tambien sin unir los grupos separados por espacios (columnas de tablas)
    for m in _NUMERO.finditer(texto):
        valores |= variantes_numero(m.group(0))
    for palabra in normalizar(texto).split():
        if palabra in NUMEROS_EN_LETRAS:
            valores.add(str(NUMEROS_EN_LETRAS[palabra]))
    return valores
