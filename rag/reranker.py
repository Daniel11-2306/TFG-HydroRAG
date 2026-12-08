"""Reranker multilingue (cross-encoder). Devuelve puntuaciones entre 0 y 1."""
from __future__ import annotations


class Reranker:
    def __init__(self, nombre: str):
        self.nombre = nombre
        self._modelo = None

    def puntuar(self, pregunta: str, textos: list[str]) -> list[float]:
        if not textos:
            return []
        import torch
        if self._modelo is None:
            from sentence_transformers import CrossEncoder
            print(f"Cargando reranker: {self.nombre}")
            self._modelo = CrossEncoder(self.nombre, max_length=1024)
        pares = [(pregunta, t) for t in textos]
        sigmoide = torch.nn.Sigmoid()
        try:
            valores = self._modelo.predict(pares, activation_fn=sigmoide, batch_size=8)
        except TypeError:  # versiones antiguas de sentence-transformers
            valores = self._modelo.predict(pares, activation_fct=sigmoide, batch_size=8)
        return [float(v) for v in valores]
