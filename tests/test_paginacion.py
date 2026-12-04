from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader


def main():
    for nombre in [
        "Estudio hidrogeofísico para determinar la vulnerabilidad intrínseca y la capacidad protectora del acuífero de San Agustín Texcaltitlán, Estado de México.pdf",
        "Balance hidrico y calidad del agua subterranea en el acuifero del valle del Mezquital Mexico CEntral.pdf",
    ]:
        ruta = Path("data/documents") / nombre
        print("=" * 70)
        print(nombre)
        print("=" * 70)

        loader = PyPDFLoader(str(ruta))
        paginas = loader.load()

        for i, p in enumerate(paginas[:15]):
            print(
                f"  idx={i:3d}  page={p.metadata.get('page')}  "
                f"page_label={p.metadata.get('page_label')}  "
                f"total_pages={p.metadata.get('total_pages')}"
            )


if __name__ == "__main__":
    main()
