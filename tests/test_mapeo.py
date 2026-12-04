from pathlib import Path

from rag.vectorstore import obtener_fuentes_indexadas
from tests.mapeo_documentos import MAPEO_DOCUMENTOS, codigo_desde_source


def main():
    fuentes_pg = obtener_fuentes_indexadas()

    print("=" * 70)
    print("VERIFICACION DEL MAPEO Dxx -> PDF")
    print("=" * 70)

    errores = 0
    for codigo, nombre in MAPEO_DOCUMENTOS.items():
        match = next((f for f in fuentes_pg if f.endswith(nombre)), None)

        if match is None:
            print(f"[X] {codigo}: NO encontrado en PostgreSQL -> {nombre}")
            errores += 1
        else:
            print(f"[OK] {codigo}: {Path(match).name}")

    print()
    print("=" * 70)
    print("PDF EN POSTGRESQL SIN CODIGO ASIGNADO")
    print("=" * 70)

    for f in sorted(fuentes_pg):
        codigo = codigo_desde_source(f)
        if codigo is None:
            print(f"[!] {Path(f).name}")

    print()
    if errores == 0:
        print("[OK] Mapeo completo: los 11 PDF del corpus estan asignados a un codigo Dxx.")
    else:
        print(f"[X] {errores} documento(s) del mapeo no existen en PostgreSQL.")


if __name__ == "__main__":
    main()
