"""HydroRAG - punto de entrada unico.

    python main.py indexar                  lee los PDF y crea el indice
    python main.py web                      abre la interfaz en http://127.0.0.1:8000
    python main.py preguntar "..."          responde en la terminal
    python main.py diagnostico "..."        muestra que fragmentos se recuperan
    python main.py evaluar [opciones]       evalua con preguntas.xlsx
"""
from __future__ import annotations

import sys


def main() -> None:
    import argparse

    if sys.argv[1:2] == ["evaluar"]:
        from evaluacion.evaluar import main as evaluar
        return evaluar(sys.argv[2:])

    ap = argparse.ArgumentParser(prog="python main.py", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="orden", required=True)
    sub.add_parser("indexar")
    web = sub.add_parser("web")
    web.add_argument("--puerto", type=int, default=8000)
    for nombre in ("preguntar", "diagnostico"):
        s = sub.add_parser(nombre)
        s.add_argument("pregunta")
        s.add_argument("--proveedor", choices=("ollama", "openai", "deepseek"))
    sub.add_parser("evaluar")
    args = ap.parse_args()

    if args.orden == "web":
        from app.server import servir
        return servir(args.puerto)

    from rag.pipeline import HydroRAG
    rag = HydroRAG()

    if args.orden == "indexar":
        meta = rag.indexar()
        print(f"\nIndice listo: {meta['documentos']} documentos, {meta['paginas']} paginas, "
              f"{meta['chunks']} fragmentos.")
    elif args.orden == "diagnostico":
        for f in rag.construir_contexto(rag.buscar(args.pregunta)):
            print(f"\n[{f.n}] puntaje {f.puntaje} | pagina {f.pagina} | {f.titulo}")
            print(f.texto[:700])
    else:
        r = rag.responder(args.pregunta, args.proveedor)
        print(f"\n{r['respuesta']}\n")
        for c in r["citas"]:
            f = r["fragmentos"][c["fragmento"] - 1]
            print(f"- {f['titulo']}, pagina {f['pagina']}: \"{c['cita']}\"")
        print(f"\n({r['motivo']}, {r['modelo']}, {r['segundos_total']} s)")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
    except Exception as error:
        print(f"\nERROR: {error}", file=sys.stderr)
        sys.exit(1)
