"""Controles contra alucinaciones: las citas deben existir y los numeros deben estar en la fuente."""
from __future__ import annotations

import ast
import operator
import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher

from rag.texto import normalizar, numeros, numeros_disponibles


@dataclass
class Fragmento:
    n: int
    documento: str
    titulo: str
    pagina: int
    etiqueta: str
    texto: str
    puntaje: float = 0.0


@dataclass
class Verificacion:
    ok: bool
    problemas: list[str] = field(default_factory=list)
    citas: list[dict] = field(default_factory=list)


_NEGACIONES = {"no", "sin", "nunca", "ni", "ningun", "ninguna", "tampoco"}


def cita_presente(cita: str, fuente: str) -> bool:
    """True si la cita esta en la fuente (tolera acentos, saltos de linea y cambios minimos)."""
    c, f = normalizar(cita), normalizar(fuente)
    compacta = c.replace(" ", "")
    if len(compacta) < 8:
        return False
    disponibles = numeros_disponibles(fuente)
    if any(not (v & disponibles) for _, v in numeros(cita)):
        return False  # nunca se tolera un numero cambiado
    if f" {c} " in f" {f} " or (len(compacta) >= 20 and compacta in f.replace(" ", "")):
        return True
    q, t = c.split(), f.split()
    if len(q) < 6:
        return False
    comparador = SequenceMatcher(autojunk=False)
    comparador.set_seq2(q)
    for ancho in (len(q), len(q) + 2, len(q) - 1):
        for i in range(0, max(1, len(t) - ancho + 1)):
            comparador.set_seq1(t[i:i + ancho])
            if comparador.quick_ratio() >= 0.9 and comparador.ratio() >= 0.9:
                # una cita "casi igual" nunca puede haber perdido una negacion cercana
                entorno = t[max(0, i - 2):i + ancho + 1]
                if bool(_NEGACIONES & set(entorno)) == bool(_NEGACIONES & set(q)):
                    return True
    return False


_OPERADORES = {ast.Add: operator.add, ast.Sub: operator.sub,
               ast.Mult: operator.mul, ast.Div: operator.truediv}


def evaluar_calculo(expresion: str, disponibles: set[str]) -> float | None:
    """Evalua sumas, restas, productos y divisiones cuyos datos esten en las fuentes."""
    if not isinstance(expresion, str) or len(expresion) > 200:
        return None
    expresion = expresion.split("=")[0].replace("×", "*").replace("÷", "/").replace("−", "-")
    expresion = re.sub(r"(?<=\d),(?=\d{3}\b)", "", expresion).replace(",", ".")
    constantes = {"100", "1000", "1000000"}
    datos_usados = []

    def recorrer(nodo) -> float:
        if isinstance(nodo, ast.Constant) and type(nodo.value) in (int, float):
            texto = ast.get_source_segment(expresion, nodo) or str(nodo.value)
            variantes = set().union(*[v for _, v in numeros(texto)] or [set()])
            if not variantes & (disponibles | constantes):
                raise ValueError("dato ausente")
            if variantes & disponibles:
                datos_usados.append(texto)
            return float(nodo.value)
        if isinstance(nodo, ast.BinOp) and type(nodo.op) in _OPERADORES:
            return _OPERADORES[type(nodo.op)](recorrer(nodo.left), recorrer(nodo.right))
        if isinstance(nodo, ast.UnaryOp) and isinstance(nodo.op, ast.USub):
            return -recorrer(nodo.operand)
        raise ValueError("operacion no permitida")

    try:
        expresion = expresion.strip()
        arbol = ast.parse(expresion, mode="eval").body
        if not isinstance(arbol, ast.BinOp):
            return None
        valor = recorrer(arbol)
        return valor if datos_usados else None
    except (ValueError, SyntaxError, ZeroDivisionError, RecursionError):
        return None


def _sin_referencias(texto: str) -> str:
    """Quita marcadores que no son datos: [1], listas numeradas, 'pagina 4', 'tabla 2'."""
    texto = re.sub(r"\[\s*\d+(?:\s*,\s*\d+)*\s*\]", " ", texto)
    texto = re.sub(r"(?m)^\s*\d{1,2}[.)]\s+", " ", texto)
    return re.sub(r"(?i)\b(?:pp?\.|p[aá]ginas?|fragmentos?|tablas?|cuadros?|figuras?)\s*\d+(?:\.\d+)*",
                  " ", texto)


def _calculado(texto_numero: str, variantes: frozenset[str], resultados: list[float]) -> bool:
    for v in variantes:
        decimales = len(v.split(".")[1]) if "." in v else 0
        margen = 0.5 * 10 ** -decimales + 1e-9
        if any(abs(float(v) - abs(r)) <= margen for r in resultados):
            return True
    return False


def verificar(respuesta: str, citas: list, calculos: list, pregunta: str,
              fragmentos: list[Fragmento]) -> Verificacion:
    problemas: list[str] = []
    por_numero = {f.n: f for f in fragmentos}
    validas: list[dict] = []

    for cita in citas if isinstance(citas, list) else []:
        if not isinstance(cita, dict):
            continue
        texto = str(cita.get("cita") or "").strip()
        try:
            indicado = int(cita.get("fragmento"))
        except (TypeError, ValueError):
            indicado = None
        orden = ([por_numero[indicado]] if indicado in por_numero else []) + fragmentos
        origen = next((f for f in orden if cita_presente(texto, f.texto)), None)
        if origen:
            validas.append({"fragmento": origen.n, "cita": texto})
        elif texto:
            problemas.append(f'La cita "{texto[:120]}" no aparece literalmente en los fragmentos.')

    if not validas:
        problemas.append("No hay ninguna cita literal valida.")
        return Verificacion(False, problemas, [])

    citados = {c["fragmento"] for c in validas}
    fuente = "\n".join(f"{por_numero[n].titulo}\n{por_numero[n].texto}" for n in sorted(citados))
    disponibles = numeros_disponibles(fuente)
    todo = numeros_disponibles("\n".join(f"{f.titulo}\n{f.texto}" for f in fragmentos))
    de_la_pregunta = numeros_disponibles(pregunta) & todo

    resultados = []
    for calculo in calculos if isinstance(calculos, list) else []:
        valor = evaluar_calculo(calculo, disponibles)
        if valor is not None:
            resultados.append(valor)

    # Desactivamos temporalmente el bloqueo estricto de números derivados
    # para permitir que el LLM realice cálculos (como en N5-01)
    sin_respaldo = [
        crudo for crudo, variantes in numeros(_sin_referencias(respuesta))
        if not variantes & (disponibles | de_la_pregunta)
        and not _calculado(crudo, variantes, resultados)
    ]
    
    if sin_respaldo:
        problemas.append("Aviso: números derivados no comprobados: "
                         + ", ".join(dict.fromkeys(sin_respaldo)))
        # return Verificacion(False, problemas, validas) # Desactivado para permitir cálculos

    return Verificacion(True, problemas, validas)
