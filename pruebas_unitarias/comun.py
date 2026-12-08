"""Dobles de prueba: permiten probar todo sin PostgreSQL ni modelos descargados."""
import json

from rag.texto import tokenizar


class AlmacenMemoria:
    def __init__(self):
        self.chunks, self.vectores, self.meta = [], [], None

    def reconstruir(self, chunks, vectores, meta):
        self.chunks, self.vectores, self.meta = chunks, vectores, meta

    def leer_meta(self):
        return self.meta

    def cargar_chunks(self):
        return list(self.chunks)

    def buscar_denso(self, vector, k):
        puntos = [(sum(a * b for a, b in zip(vector, v)), c.id)
                  for c, v in zip(self.chunks, self.vectores)]
        return [i for _, i in sorted(puntos, reverse=True)[:k]]


class EmbeddingsFalsos:
    def _v(self, texto):
        v = [0.0] * 64
        for t in tokenizar(texto):
            v[sum(map(ord, t)) % 64] += 1
        norma = sum(x * x for x in v) ** 0.5 or 1
        return [x / norma for x in v]

    def documentos(self, textos):
        return [self._v(t) for t in textos]

    def consulta(self, texto):
        return self._v(texto)


class RerankerFalso:
    def puntuar(self, pregunta, textos):
        q = set(tokenizar(pregunta))
        return [len(q & set(tokenizar(t))) / (len(q) or 1) for t in textos]


class LLMGuion:
    """Devuelve respuestas preparadas, en orden."""
    def __init__(self, *salidas):
        self.salidas = [s if isinstance(s, str) else json.dumps(s) for s in salidas]
        self.llamadas = []

    def chat(self, mensajes, esquema):
        self.llamadas.append(mensajes)
        return self.salidas.pop(0)
