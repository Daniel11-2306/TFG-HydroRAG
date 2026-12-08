"""El unico camino pregunta -> respuesta. La web y la evaluacion usan exactamente este."""
from __future__ import annotations

import time
from dataclasses import asdict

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

    def construir_contexto(self, mejores: list[tuple[Chunk, float]]) -> list[Fragmento]:
        """Anade los fragmentos vecinos y agrupa por pagina, respetando un tamano maximo."""
        elegidos: dict[str, Chunk] = {}
        puntaje: dict[tuple[str, int], float] = {}
        usado = 0

        def incluir(c: Chunk) -> None:
            nonlocal usado
            if c.id not in elegidos and usado + len(c.texto) <= self.cfg.max_contexto:
                elegidos[c.id] = c
                usado += len(c.texto)

        for chunk, p in mejores:           # primero lo mas relevante
            incluir(chunk)
            clave = (chunk.documento, chunk.pagina)
            puntaje[clave] = max(p, puntaje.get(clave, 0.0))
        for chunk, p in mejores:           # despues su entorno
            for paso in (1, -1):
                vecino = self.por_posicion.get((chunk.documento, chunk.orden + paso))
                if vecino:
                    incluir(vecino)
                    clave = (vecino.documento, vecino.pagina)
                    puntaje.setdefault(clave, p * 0.5)

        grupos: dict[tuple[str, int], list[Chunk]] = {}
        for c in elegidos.values():
            grupos.setdefault((c.documento, c.pagina), []).append(c)

        fragmentos = []
        for n, clave in enumerate(sorted(grupos, key=lambda k: -puntaje[k]), start=1):
            partes = sorted(grupos[clave], key=lambda c: c.orden)
            texto = partes[0].texto
            for anterior, actual in zip(partes, partes[1:]):
                if actual.orden == anterior.orden + 1 and actual.tipo == anterior.tipo == "texto":
                    texto = unir_sin_solape(texto, actual.texto)
                else:
                    texto += "\n\n" + actual.texto
            c = partes[0]
            fragmentos.append(Fragmento(n, c.documento, c.titulo, c.pagina, c.etiqueta,
                                        texto, round(puntaje[clave], 4)))
        return fragmentos

    # ------------------------------------------------------------- respuesta
    def responder(self, pregunta: str, proveedor: str | None = None) -> dict:
        proveedor = proveedor or self.cfg.proveedor
        pregunta = pregunta.strip()
        inicio = time.perf_counter()
        mejores = self.buscar(pregunta)
        mejor = mejores[0][1] if mejores else 0.0
        fragmentos = self.construir_contexto(mejores)
        t_busqueda = time.perf_counter() - inicio

        if not fragmentos or mejor < self.cfg.umbral_evidencia:
            resultado = Resultado(ABSTENCION, True, "sin_evidencia")
        else:
            resultado = generar(self.crear_llm(proveedor), pregunta, fragmentos,
                                self.cfg.intentos, self.cfg.verificador_llm)
        return {
            "pregunta": pregunta,
            **asdict(resultado),
            "proveedor": proveedor,
            "modelo": self.cfg.nombre_modelo(proveedor),
            "mejor_puntaje": round(mejor, 4),
            "fragmentos": [asdict(f) for f in fragmentos],
            "segundos_busqueda": round(t_busqueda, 2),
            "segundos_total": round(time.perf_counter() - inicio, 2),
        }
