"""Evalua recuperacion Y respuestas usando el mismo camino que la web."""
from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

from evaluacion.mapeo import MAPEO_DOCUMENTOS, clave
from evaluacion.preguntas import cargar_preguntas
from rag.config import RAIZ
from rag.llm import LLM, PROVEEDORES, extraer_json
from rag.pipeline import HydroRAG

ESQUEMA_JUEZ = {
    "type": "object",
    "properties": {"veredicto": {"type": "string", "enum": ["correcta", "parcial", "incorrecta"]},
                   "inventa": {"type": "boolean"}, "razon": {"type": "string"}},
    "required": ["veredicto", "inventa", "razon"],
}

SISTEMA_JUEZ = """Calificas respuestas sobre hidrogeología comparándolas con la RESPUESTA ESPERADA.
- "correcta": contiene todos los datos esenciales de la esperada y nada la contradice.
- "parcial": le faltan datos esenciales, pero lo que dice es compatible.
- "incorrecta": contradice la esperada o no la contesta.
"inventa" es true si afirma cifras o hechos que contradicen la esperada.
Responde solo con JSON: {"veredicto": "correcta", "inventa": false, "razon": "..."}"""

VEREDICTOS = ("correcta", "parcial", "incorrecta", "alucinacion", "abstencion_indebida", "error",
              "sin_juzgar")


def juzgar(juez, p: dict, respuesta: str) -> tuple[str, str]:
    mensajes = [
        {"role": "system", "content": SISTEMA_JUEZ},
        {"role": "user", "content": f"PREGUNTA: {p['pregunta']}\n\nRESPUESTA ESPERADA: "
                                    f"{p['esperada']}\n\nRESPUESTA A CALIFICAR: {respuesta}"},
    ]
    datos = extraer_json(juez.chat(mensajes, ESQUEMA_JUEZ)) or {}
    veredicto = datos.get("veredicto")
    if veredicto not in ("correcta", "parcial", "incorrecta"):
        return "sin_juzgar", "El juez no devolvio un veredicto legible."
    if datos.get("inventa") is True:
        veredicto = "alucinacion"
    return veredicto, str(datos.get("razon") or "")


def rango_de_acierto(fragmentos: list[dict], p: dict) -> tuple[int | None, int | None]:
    """Posicion del primer fragmento del documento esperado y de la pagina esperada."""
    esperados = {clave(MAPEO_DOCUMENTOS[d]) for d in p["documentos"] if d in MAPEO_DOCUMENTOS}
    paginas = {str(n) for n in p["paginas"]}
    rango_doc = rango_pag = None
    for i, f in enumerate(fragmentos, start=1):
        if clave(f["documento"]) not in esperados:
            continue
        rango_doc = rango_doc or i
        if rango_pag is None and paginas & {str(f["pagina"]), str(f["etiqueta"])}:
            rango_pag = i
    return rango_doc, rango_pag


def diagnosticar(p: dict, veredicto: str, motivo: str, rango_pag) -> str:
    if veredicto == "correcta":
        return ""
    if p["abstencion"]:
        return "respondio algo que no esta en los documentos"
    if p["paginas"] and rango_pag is None:
        return "recuperacion: la pagina correcta no llego al modelo"
    if motivo == "sin_evidencia":
        return "umbral: se abstuvo antes de preguntar al modelo"
    if motivo == "verificacion_fallida":
        return "verificador: no se pudieron comprobar citas o cifras"
    return "generacion: tenia la pagina y aun asi fallo"


def evaluar_una(rag, juez, p: dict, proveedor: str, solo_recuperacion: bool) -> dict:
    fila = {"id": p["id"], "nivel": p["nivel"], "pregunta": p["pregunta"],
            "esperada": p["esperada"], "debe_abstenerse": p["abstencion"],
            "documentos": "+".join(p["documentos"]),
            "paginas": ",".join(map(str, p["paginas"])), "respuesta": "", "motivo": "",
            "veredicto": "", "veredicto_manual": "", "diagnostico": "", "razon_juez": "",
            "rango_documento": None, "rango_pagina": None, "mejor_puntaje": None,
            "citas": "", "problemas": "", "segundos": None}
    try:
        if solo_recuperacion:
            mejores = rag.buscar(p["pregunta"])
            fragmentos = [vars(f) for f in rag.construir_contexto(mejores)]
            fila["mejor_puntaje"] = round(mejores[0][1], 4) if mejores else 0.0
        else:
            r = rag.responder(p["pregunta"], proveedor)
            fragmentos = r["fragmentos"]
            fila.update(respuesta=r["respuesta"], motivo=r["motivo"],
                        mejor_puntaje=r["mejor_puntaje"], segundos=r["segundos_total"],
                        citas="\n".join(c["cita"] for c in r["citas"]),
                        problemas="\n".join(r["problemas"]))
        fila["rango_documento"], fila["rango_pagina"] = rango_de_acierto(fragmentos, p)
        if solo_recuperacion:
            return fila
        if p["abstencion"]:
            fila["veredicto"] = "correcta" if r["abstencion"] else "alucinacion"
        elif r["abstencion"]:
            fila["veredicto"] = "abstencion_indebida"
        else:
            fila["veredicto"], fila["razon_juez"] = juzgar(juez, p, r["respuesta"])
        fila["diagnostico"] = diagnosticar(p, fila["veredicto"], fila["motivo"],
                                           fila["rango_pagina"])
    except Exception as error:
        fila["veredicto"], fila["razon_juez"] = "error", f"{type(error).__name__}: {error}"
    return fila


def resumir(filas: list[dict]) -> list[tuple[str, str]]:
    def pct(n: int, total: int) -> str:
        return f"{n}/{total} ({100 * n / total:.1f} %)" if total else "0/0"

    def final(f) -> str:
        return str(f.get("veredicto_manual") or "").strip().lower() or f.get("veredicto") or ""

    def verdadero(v) -> bool:
        return str(v).strip().lower() in ("true", "verdadero", "1")

    total = len(filas)
    con_respuesta = [f for f in filas if not verdadero(f["debe_abstenerse"])]
    sin_respuesta = [f for f in filas if verdadero(f["debe_abstenerse"])]
    con_pagina = [f for f in con_respuesta if f.get("paginas") not in (None, "")]
    salida = [
        ("Preguntas", str(total)),
        ("Recuperacion: documento correcto",
         pct(sum(bool(f.get("rango_documento")) for f in con_respuesta), len(con_respuesta))),
        ("Recuperacion: pagina correcta",
         pct(sum(bool(f.get("rango_pagina")) for f in con_pagina), len(con_pagina))),
    ]
    if any(final(f) for f in filas):
        cuenta = {v: sum(final(f) == v for f in filas) for v in VEREDICTOS}
        salida += [
            ("RESPUESTAS CORRECTAS", pct(cuenta["correcta"], total)),
            ("Alucinaciones", pct(cuenta["alucinacion"], total)),
            ("Parciales", pct(cuenta["parcial"], total)),
            ("Incorrectas", pct(cuenta["incorrecta"], total)),
            ("Abstenciones indebidas", pct(cuenta["abstencion_indebida"], total)),
            ("Errores o sin juzgar", pct(cuenta["error"] + cuenta["sin_juzgar"], total)),
            ("Abstenciones correctas",
             pct(sum(final(f) == "correcta" for f in sin_respuesta), len(sin_respuesta))),
            ("Objetivo (95 % correctas y 0 alucinaciones)",
             "CUMPLE" if total and cuenta["correcta"] >= 0.95 * total
             and not cuenta["alucinacion"] else "NO CUMPLE"),
        ]
    si = [f["mejor_puntaje"] for f in con_respuesta if f.get("mejor_puntaje") is not None]
    no = [f["mejor_puntaje"] for f in sin_respuesta if f.get("mejor_puntaje") is not None]
    if si:
        salida.append(("Puntaje minimo en preguntas con respuesta", f"{min(si):.4f}"))
    if no:
        salida.append(("Puntaje maximo en preguntas sin respuesta", f"{max(no):.4f}"))
    return salida


def guardar(filas: list[dict], ruta: Path) -> None:
    from openpyxl import Workbook
    from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE
    from openpyxl.styles import Alignment, Font

    def limpio(v):
        return ILLEGAL_CHARACTERS_RE.sub("", v) if isinstance(v, str) else v

    libro = Workbook()
    hoja = libro.active
    hoja.title = "Detalle"
    columnas = list(filas[0].keys())
    hoja.append(columnas)
    for f in filas:
        hoja.append([limpio(f[c]) for c in columnas])
    for celda in hoja[1]:
        celda.font = Font(bold=True)
        ancho = 60 if celda.value in ("pregunta", "esperada", "respuesta", "citas") else 18
        hoja.column_dimensions[celda.column_letter].width = ancho
    for fila in hoja.iter_rows(min_row=2):
        for celda in fila:
            celda.alignment = Alignment(wrap_text=True, vertical="top")
            if celda.data_type == "f":     # texto que empieza con "=" no es una formula
                celda.data_type = "s"
    hoja.freeze_panes = "B2"
    resumen = libro.create_sheet("Resumen")
    for linea in resumir(filas):
        resumen.append(linea)
    resumen.column_dimensions["A"].width = 48
    resumen.column_dimensions["B"].width = 24
    ruta.parent.mkdir(parents=True, exist_ok=True)
    libro.save(ruta)


def leer_resultados(ruta: Path) -> list[dict]:
    from openpyxl import load_workbook

    hoja = load_workbook(ruta, read_only=True)["Detalle"]
    filas = hoja.iter_rows(values_only=True)
    columnas = next(filas)
    return [dict(zip(columnas, f)) for f in filas]


def imprimir(filas: list[dict]) -> None:
    print("\n" + "=" * 72)
    for nombre, valor in resumir(filas):
        print(f"{nombre:<48}{valor}")
    print("=" * 72)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python main.py evaluar")
    ap.add_argument("--preguntas", default=str(RAIZ / "preguntas.xlsx"))
    ap.add_argument("--proveedor", choices=PROVEEDORES, help="modelo que responde")
    ap.add_argument("--juez", choices=PROVEEDORES, help="modelo que califica (idealmente mejor)")
    ap.add_argument("--solo-recuperacion", action="store_true", help="rapido, sin LLM")
    ap.add_argument("--ids", help="solo estas preguntas, separadas por comas")
    ap.add_argument("--resumir", help="recalcula un Excel de resultados con veredicto_manual")
    args = ap.parse_args(argv)

    if args.resumir:
        return imprimir(leer_resultados(Path(args.resumir)))

    preguntas = cargar_preguntas(Path(args.preguntas))
    if args.ids:
        pedidos = {i.strip() for i in args.ids.split(",")}
        preguntas = [p for p in preguntas if p["id"] in pedidos]
    if not preguntas:
        raise SystemExit("No hay preguntas que evaluar.")

    rag = HydroRAG()
    rag.cargar()
    proveedor = args.proveedor or rag.cfg.proveedor
    juez = None if args.solo_recuperacion else LLM(rag.cfg, args.juez or proveedor)
    ruta = RAIZ / "resultados" / f"evaluacion_{datetime.now():%Y%m%d_%H%M%S}.xlsx"

    filas = []
    for n, p in enumerate(preguntas, start=1):
        fila = evaluar_una(rag, juez, p, proveedor, args.solo_recuperacion)
        filas.append(fila)
        estado = fila["veredicto"] or ("pagina OK" if fila["rango_pagina"] else "-")
        print(f"[{n}/{len(preguntas)}] {p['id']}: {estado} {fila['diagnostico']}")
        if fila["veredicto"] == "error":
            print(f"      {fila['razon_juez']}")
        guardar(filas, ruta)   # se guarda en cada paso por si se interrumpe

    imprimir(filas)
    print(f"Detalle: {ruta}")
    if not args.solo_recuperacion:
        print("El juez automatico se equivoca a veces: revisa el Excel, corrige en la columna\n"
              f"veredicto_manual y ejecuta: python main.py evaluar --resumir \"{ruta}\"")
