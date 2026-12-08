
"""Expansión de consultas y recuperación equilibrada de páginas."""

from collections import defaultdict
import time
from rag.hybrid import fusion_rrf
import sys
import re

from rag.llm import extraer_json, ErrorLLM


ESQUEMA_CONSULTAS = {
    "type": "object",
    "properties": {
        "consultas": {
            "type": "array",
            "items": {"type": "string"}
        }
    },
    "required": ["consultas"]
}



SISTEMA_CONSULTAS = """
Eres un especialista en recuperación de información
científica e hidrogeológica.

Tu función es generar consultas complementarias
para localizar evidencia documental.

REGLAS GENERALES:

1. No respondas la pregunta.
2. No inventes cifras, fechas, concentraciones,
   conclusiones ni versiones de normativas.
3. Conserva el alcance geográfico y temporal.
4. Utiliza terminología científica y sinónimos.
5. Usa los títulos disponibles para identificar
   documentos relacionados.
6. Genera hasta tres consultas complementarias.
7. Si la pregunta es sencilla, puedes devolver
   una lista vacía.

PREGUNTAS CUANTITATIVAS:

8. Si se pide un valor máximo o mínimo, genera
   una consulta orientada a tablas de resultados,
   registros, mediciones y valores extremos.

9. Si se pide comparar un valor con una norma,
   genera una consulta orientada a límites
   permisibles y tablas normativas, sin asumir
   previamente cuál es el límite.

10. Si se solicita identificar un pozo, estación
    o muestra, busca tablas que relacionen su
    identificador con el parámetro solicitado.

11. Si se solicita comparar estudios, genera
    consultas diferenciadas para localizar los
    resultados de cada investigación.

12. Si se requieren cálculos, busca los datos
    originales necesarios para realizarlos,
    sin calcular ni anticipar la respuesta.

13. Evita generar consultas redundantes.

Devuelve únicamente un objeto JSON:

{
    "consultas": [
        "consulta complementaria 1",
        "consulta complementaria 2",
        "consulta complementaria 3"
    ]
}
"""


def expandir_consulta(rag, pregunta, proveedor):

    titulos = "\n".join(
        sorted({
            c.documento
            for c in rag.chunks.values()
        })
    )

    mensajes = [
        {
            "role": "system",
            "content": SISTEMA_CONSULTAS
        },
        {
            "role": "user",
            "content": (
                f"PREGUNTA:\n{pregunta}\n\n"
                f"DOCUMENTOS DISPONIBLES:\n{titulos}"
            )
        }
    ]

    consultas = [pregunta]
    vistas = {pregunta.strip().casefold()}
    numeros_permitidos = set(
    re.findall(r"\d+", pregunta))

    try:

        llm = rag.crear_llm(proveedor)

        salida = llm.chat(
            mensajes,
            ESQUEMA_CONSULTAS
        )

        datos = extraer_json(salida)

        if not datos:
            return consultas

        adicionales = datos.get("consultas", [])

        if not isinstance(adicionales, list):
            return consultas

        for consulta in adicionales:

            if not isinstance(consulta, str):
                continue

            consulta = consulta.strip()

            if not consulta or len(consulta) > 500:
                continue 
            numeros_consulta = set( re.findall(r"\d+", consulta))
            if not numeros_consulta.issubset(numeros_permitidos):
                print(
                    f"Consulta descartada por "
                    f"introducir cifras nuevas: {consulta}")
                continue

            

            clave = consulta.casefold()

            if clave in vistas:
                continue

            consultas.append(consulta)
            vistas.add(clave)

            if len(consultas) >= 4:
                break

    except ErrorLLM as error:

        print(
            f"Expansión no disponible: {error}",
            file=sys.stderr
        )

    return consultas


def seleccionar_paginas(rag, rankings):

    paginas = defaultdict(list)

    for chunk in rag.chunks.values():

        paginas[
            (chunk.documento, chunk.pagina)
        ].append(chunk)

    limite = rag.cfg.max_contexto
    cuota = limite // max(1, len(rankings))

    usado = 0
    seleccionadas = set()
    mejores = []
    pendientes = []

    # Selección inicial con presupuesto por consulta.

    for resultados in rankings:

        consumo = 0
        vistas = set()

        for chunk, score in resultados:

            clave = (
                chunk.documento,
                chunk.pagina
            )

            if clave in vistas:
                continue

            vistas.add(clave)

            if clave in seleccionadas:
                continue

            grupo = sorted(
                paginas[clave],
                key=lambda c: c.orden
            )

            costo = sum(
                len(c.texto) + 2
                for c in grupo
            )

            if (
                consumo + costo > cuota
                or usado + costo > limite
            ):

                pendientes.append((clave, score))
                continue

            mejores.extend(
                (c, score) for c in grupo
            )

            seleccionadas.add(clave)

            usado += costo
            consumo += costo

    # Redistribución del presupuesto sobrante.

    for clave, score in pendientes:

        if clave in seleccionadas:
            continue

        grupo = sorted(
            paginas[clave],
            key=lambda c: c.orden
        )

        costo = sum(
            len(c.texto) + 2
            for c in grupo
        )

        if usado + costo > limite:
            continue

        mejores.extend(
            (c, score) for c in grupo
        )

        seleccionadas.add(clave)
        usado += costo

    return mejores



def buscar_multiconsulta(rag, pregunta, proveedor):

    inicio = time.perf_counter()

    if rag.bm25 is None:
        rag.cargar()

    # 1. Generar consultas complementarias

    consultas = expandir_consulta(
        rag,
        pregunta,
        proveedor
    )

    t_expansion = time.perf_counter()

    print("\nCONSULTAS DE RECUPERACION:")

    for i, consulta in enumerate(consultas, start=1):
        print(f"{i}. {consulta}")

    # 2. Recuperar candidatos sin reranking

    rankings = []

    for consulta in consultas:

        vector = rag.embeddings.consulta(consulta)

        densos = rag.almacen.buscar_denso(
            vector,
            rag.cfg.k_denso
        )

        lexicos = rag.bm25.buscar(
            consulta,
            rag.cfg.k_lexico
        )

        fusion = fusion_rrf([
            densos,
            lexicos
        ])

        rankings.append(fusion)

    t_recuperacion = time.perf_counter()

    # 3. Fusionar todos los rankings

    ids_fusionados = fusion_rrf(rankings)

    ids_fusionados = [
        identificador
        for identificador in ids_fusionados
        if identificador in rag.chunks
    ]

    # 4. Diversificar candidatos por pagina

    candidatos = []
    paginas = defaultdict(int)
    seleccionados = set()

    for identificador in ids_fusionados:

        chunk = rag.chunks[identificador]

        clave = (
            chunk.documento,
            chunk.pagina
        )

        if paginas[clave] >= 2:
            continue

        candidatos.append(chunk)
        seleccionados.add(identificador)
        paginas[clave] += 1

        if len(candidatos) >= rag.cfg.k_rerank:
            break

    # Completar candidatos si queda espacio

    for identificador in ids_fusionados:

        if len(candidatos) >= rag.cfg.k_rerank:
            break

        if identificador in seleccionados:
            continue

        candidatos.append(
            rag.chunks[identificador]
        )

        seleccionados.add(identificador)

    if not candidatos:
        return [], 0.0

    # 5. Ejecutar un unico reranker

    puntajes = rag.reranker.puntuar(
        pregunta,
        [
            chunk.para_indexar()
            for chunk in candidatos
        ]
    )

    ordenados = sorted(
        zip(candidatos, puntajes),
        key=lambda elemento: -elemento[1]
    )

    t_reranking = time.perf_counter()

    # 6. Registrar puntajes por candidato

    por_id = {
        chunk.id: (chunk, score)
        for chunk, score in ordenados
    }

    rankings_finales = []

    for ranking in rankings:

        disponibles = [
            por_id[identificador]
            for identificador in ranking
            if identificador in por_id
        ]

        disponibles.sort(
            key=lambda elemento: -elemento[1]
        )

        rankings_finales.append(
            disponibles[:rag.cfg.k_final]
        )

    # 7. Seleccionar paginas completas

    mejores = seleccionar_paginas(
        rag,
        rankings_finales
    )

    if not mejores:

        mejores = ordenados[:rag.cfg.k_final]

    mejor = ordenados[0][1] if ordenados else 0.0

    # 8. Medir rendimiento

    fin = time.perf_counter()

    print("\n" + "=" * 60)
    print("RENDIMIENTO DE RECUPERACION")
    print("=" * 60)

    print("Consultas:", len(consultas))
    print("Candidatos unicos:", len(ids_fusionados))
    print("Candidatos evaluados:", len(candidatos))
    print("Ejecuciones del reranker: 1")

    print(
        "Expansion:",
        round(t_expansion - inicio, 3),
        "s"
    )

    print(
        "Busqueda hibrida:",
        round(t_recuperacion - t_expansion, 3),
        "s"
    )

    print(
        "Reranking:",
        round(t_reranking - t_recuperacion, 3),
        "s"
    )

    print(
        "Seleccion de paginas:",
        round(fin - t_reranking, 3),
        "s"
    )

    print(
        "Tiempo total recuperacion:",
        round(fin - inicio, 3),
        "s"
    )

    return mejores, mejor
