"""El unico camino pregunta -> respuesta. La web y la evaluacion usan exactamente este."""
from __future__ import annotations

import time
from dataclasses import asdict
from rag.multiconsulta import buscar_multiconsulta
from rag.config import Config
from rag.embeddings import Embeddings
from rag.generator import ABSTENCION, Resultado, generar
from rag.hybrid import BM25, fusion_rrf
from rag.llm import LLM
from rag.loader import cargar_documentos
from rag.reranker import Reranker
from rag.splitter import Chunk, dividir_paginas
from rag.store import AlmacenPg
from rag.verifier import Fragmento


class IndiceNoDisponible(RuntimeError):
    pass


def unir_sin_solape(anterior: str, siguiente: str) -> str:
    for largo in range(min(len(anterior), len(siguiente), 400), 20, -1):
        if anterior.endswith(siguiente[:largo]):
            return anterior + siguiente[largo:]
    return anterior + "\n" + siguiente


class HydroRAG:
    def __init__(self, cfg: Config | None = None, almacen=None, embeddings=None,
                 reranker=None, crear_llm=None):
        self.cfg = cfg or Config()
        self.almacen = almacen or AlmacenPg(self.cfg)
        self.embeddings = embeddings or Embeddings(self.cfg.modelo_embeddings)
        self.reranker = reranker or Reranker(self.cfg.modelo_reranker)
        self.crear_llm = crear_llm or (lambda proveedor: LLM(self.cfg, proveedor))
        self.chunks: dict[str, Chunk] = {}
        self.por_posicion: dict[tuple[str, int], Chunk] = {}
        self.bm25: BM25 | None = None

    # ---------------------------------------------------------------- indice
    def indexar(self) -> dict:
        paginas, n_documentos = cargar_documentos(self.cfg.carpeta_documentos)
        chunks = dividir_paginas(paginas, self.cfg.tam_chunk, self.cfg.solape)
        if not chunks:
            raise IndiceNoDisponible("No se extrajo texto de los PDF.")
        print(f"Generando embeddings de {len(chunks)} fragmentos...")
        vectores = self.embeddings.documentos([c.para_indexar() for c in chunks])
        meta = {"modelo_embeddings": self.cfg.modelo_embeddings, "documentos": n_documentos,
                "paginas": len(paginas), "chunks": len(chunks),
                "tam_chunk": self.cfg.tam_chunk, "solape": self.cfg.solape}
        self.almacen.reconstruir(chunks, vectores, meta)
        return meta

    def cargar(self) -> None:
        meta = self.almacen.leer_meta()
        if not meta:
            raise IndiceNoDisponible("No hay indice todavia. Ejecuta: python main.py indexar")
        if meta.get("modelo_embeddings") != self.cfg.modelo_embeddings:
            raise IndiceNoDisponible(
                f"El indice se creo con {meta.get('modelo_embeddings')}. "
                "Vuelve a ejecutar: python main.py indexar")
        self.meta = meta
        self.chunks = {c.id: c for c in self.almacen.cargar_chunks()}
        self.por_posicion = {(c.documento, c.orden): c for c in self.chunks.values()}
        self.bm25 = BM25([(c.id, c.para_indexar()) for c in self.chunks.values()])

    def calentar(self) -> None:
        """Carga los modelos antes de la primera pregunta."""
        self.embeddings.consulta("acuífero")
        self.reranker.puntuar("acuífero", ["acuífero"])

    def documentos(self) -> list[dict]:
        resumen: dict[str, dict] = {}
        for c in self.chunks.values():
            d = resumen.setdefault(c.documento, {"nombre": c.documento, "titulo": c.titulo,
                                                 "paginas": set(), "chunks": 0})
            d["paginas"].add(c.pagina)
            d["chunks"] += 1
        return [{**d, "paginas": len(d["paginas"])} for _, d in sorted(resumen.items())]

    # ---------------------------------------------------------- recuperacion
    def buscar(self, pregunta: str) -> list[tuple[Chunk, float]]:
        if self.bm25 is None:
            self.cargar()
        denso = self.almacen.buscar_denso(self.embeddings.consulta(pregunta), self.cfg.k_denso)
        lexico = self.bm25.buscar(pregunta, self.cfg.k_lexico)
        ids = [i for i in fusion_rrf([denso, lexico]) if i in self.chunks][: self.cfg.k_rerank]
        candidatos = [self.chunks[i] for i in ids]
        puntajes = self.reranker.puntuar(pregunta, [c.para_indexar() for c in candidatos])
        ordenados = sorted(zip(candidatos, puntajes), key=lambda x: -x[1])
        return ordenados[: self.cfg.k_final]

    def construir_contexto(
        self,
        mejores: list[tuple[Chunk, float]]
    ) -> list[Fragmento]:
        """
        Recuperación padre-hijo basada en páginas.

        Los chunks pequeños permiten localizar información.
        Las páginas padre permiten ampliar el contexto.
        """

        paginas = {}

        for c in self.chunks.values():
            paginas.setdefault(
                (c.documento, c.pagina), []
            ).append(c)

        anclas = {}
        puntajes = {}
        elegidos = {}
        usadas = 0
        limite = self.cfg.max_contexto

        # 1. Controlar el presupuesto de contexto

        def incluir(grupo):

            nonlocal usadas

            nuevos = [
                c for c in grupo
                if c.id not in elegidos
            ]

            costo = sum(
                len(c.texto) + 2 for c in nuevos
            )

            if usadas + costo > limite:
                return False

            for c in nuevos:
                elegidos[c.id] = c

            usadas += costo

            return True

        # 2. Conservar los chunks relevantes del reranker

        for c, score in mejores:

            clave = (c.documento, c.pagina)

            if incluir([c]):

                puntajes[clave] = max(
                    score,
                    puntajes.get(clave, score)
                )

                anclas.setdefault(c.documento, {})

                anclas[c.documento][c.pagina] = (
                    puntajes[clave]
                )

        # 3. Alternar documentos para distribuir el contexto

        cantidad = max(
            (len(p) for p in anclas.values()),
            default=0
        )

        orden_anclas = []

        for i in range(cantidad):

            for documento, padres in anclas.items():

                lista = list(padres.items())

                if i < len(lista):

                    pagina, score = lista[i]

                    orden_anclas.append(
                        (documento, pagina, score)
                    )

        # 4. Recuperar páginas padre y páginas vecinas

        for desplazamiento in (1, -1, 0, 2, -2):

            for documento, pagina, score in orden_anclas:

                clave = (
                    documento,
                    pagina + desplazamiento
                )

                grupo = paginas.get(clave)

                if not grupo:
                    continue

                if incluir(grupo):

                    valor = score / (
                        1 + abs(desplazamiento)
                    )

                    puntajes[clave] = max(
                        valor,
                        puntajes.get(clave, valor)
                    )

        # 5. Agrupar los chunks por documento y página

        grupos = {}

        for c in elegidos.values():

            grupos.setdefault(
                (c.documento, c.pagina), []
            ).append(c)

        # 6. Construir los fragmentos finales

        fragmentos = []

        for n, clave in enumerate(
            sorted(
                grupos,
                key=lambda k: -puntajes[k]
            ),
            start=1
        ):

            partes = sorted(
                grupos[clave],
                key=lambda c: c.orden
            )

            texto = partes[0].texto

            for anterior, actual in zip(
                partes,
                partes[1:]
            ):

                if (
                    actual.orden == anterior.orden + 1
                    and actual.tipo == anterior.tipo == "texto"
                ):

                    texto = unir_sin_solape(
                        texto,
                        actual.texto
                    )

                else:

                    texto += "\n\n" + actual.texto

            c = partes[0]

            fragmentos.append(
                Fragmento(
                    n,
                    c.documento,
                    c.titulo,
                    c.pagina,
                    c.etiqueta,
                    texto,
                    round(puntajes[clave], 4)
                )
            )

        return fragmentos
    # ------------------------------------------------------------- respuesta
    
    # ------------------------------------------------------------- respuesta

    def responder(self, pregunta: str, proveedor: str | None = None) -> dict:

        proveedor = proveedor or self.cfg.proveedor
        pregunta = pregunta.strip()
        inicio = time.perf_counter()

        # Recuperación de información
        if self.cfg.multiconsulta:

            mejores, mejor = buscar_multiconsulta(
                self,
                pregunta,
                proveedor
            )

        else:

            mejores = self.buscar(pregunta)

            mejor = (
                mejores[0][1]
                if mejores else 0.0
            )

        # Construcción del contexto
        fragmentos = self.construir_contexto(mejores)

        t_busqueda = time.perf_counter() - inicio

        # Generación y verificación de la respuesta
        if not fragmentos or mejor < self.cfg.umbral_evidencia:

            resultado = Resultado(
                ABSTENCION,
                True,
                "sin_evidencia"
            )

        else:

            resultado = generar(
                self.crear_llm(proveedor),
                pregunta,
                fragmentos,
                self.cfg.intentos,
                self.cfg.verificador_llm
            )

        # Resultados finales
        return {
            "pregunta": pregunta,
            **asdict(resultado),
            "proveedor": proveedor,
            "modelo": self.cfg.nombre_modelo(proveedor),
            "mejor_puntaje": round(mejor, 4),
            "fragmentos": [asdict(f) for f in fragmentos],
            "segundos_busqueda": round(t_busqueda, 2),
            "segundos_total": round(
                time.perf_counter() - inicio, 2
            ),
        }

