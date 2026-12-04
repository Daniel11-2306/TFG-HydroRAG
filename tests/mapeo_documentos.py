"""
Mapeo entre los codigos Dxx del Excel de evaluacion y los
nombres reales de los PDF indexados en HydroRAG.

Fuente: preguntas.xlsx, columna 'Documento' (D01..D11).
Verificado contra data/documents y langchain_pg_embedding.
"""

MAPEO_DOCUMENTOS = {
    "D01": "Vulnerabilidad_de_acuiferos_frente_al_uso_de_aguas.pdf",
    "D02": "Estudio hidrogeofísico para determinar la vulnerabilidad intrínseca y la capacidad protectora del acuífero de San Agustín Texcaltitlán, Estado de México.pdf",
    "D03": "Balance hidrico y calidad del agua subterranea en el acuifero del valle del Mezquital Mexico CEntral.pdf",
    "D04": "Calidad del agua y su distribución en la región sur del acuífero del Valle del Mezquital Hidalgo.pdf",
    "D05": "Análisis de la calidad del agua subterránea en Pedro Meoqui Chihuahua, mediante componentes principales .pdf",
    "D06": "Lixiviados de desechos municipales y contaminación acuífera. El caso de Mérida, México.pdf",
    "D07": "Riesgo urbano por ascenso freático. Modelación probabilística e implicaciones sobre planificación territorial, Mérida, México.pdf",
    "D08": "Evaluación de la captación de agua de lluvia a través de las tradicionales Qochas y su impacto en la recarga del acuífero Valle de León, Guanajuato, México.pdf",
    "D09": "Redes de política y diseño de estrategias para superar la crisis del agua. Los casos de los acuíferos del Valle de León, Guanajuato, y del Valle de Aguascalientes (México).pdf",
    "D10": "Evaluación de la viabilidad de los sistemas adaptativos de infiltración hídrica como estrategia para mitigar la sobreexplotación del acuífero Valle de León.pdf",
    "D11": "Evaluación de la vulnerabilidad futura de los acuíferos de México ante el cambio climático.pdf",
}


def ruta_completa(codigo: str) -> str:
    """Devuelve la ruta estilo LangChain (data\\documents\\...)."""
    return f"data\\documents\\{MAPEO_DOCUMENTOS[codigo]}"


def codigo_desde_source(source: str) -> str | None:
    """Inverso: dado un 'source' de PostgreSQL, devuelve el Dxx."""
    for codigo, nombre in MAPEO_DOCUMENTOS.items():
        if source.endswith(nombre):
            return codigo
    return None
