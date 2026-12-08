"""Embeddings multilingues. El modelo se carga una sola vez."""
from __future__ import annotations


class Embeddings:
    def __init__(self, nombre: str):
        self.nombre = nombre
        self._modelo = None

    def _cargar(self):
        if self._modelo is None:
            from sentence_transformers import SentenceTransformer
            print(f"Cargando modelo de embeddings: {self.nombre}")
            self._modelo = SentenceTransformer(self.nombre)
        return self._modelo

    def _prefijo(self, tipo: str) -> str:
        # Los modelos e5 necesitan estos prefijos; bge-m3 no.
        return f"{tipo}: " if "e5" in self.nombre.lower() else ""

    def _codificar(self, textos: list[str], progreso: bool = False) -> list[list[float]]:
        vectores = self._cargar().encode(
            textos, normalize_embeddings=True, batch_size=16, show_progress_bar=progreso)
        return [[float(x) for x in v] for v in vectores]

    def documentos(self, textos: list[str]) -> list[list[float]]:
        p = self._prefijo("passage")
        return self._codificar([p + t for t in textos], progreso=True)

    def consulta(self, texto: str) -> list[float]:
        return self._codificar([self._prefijo("query") + texto])[0]
