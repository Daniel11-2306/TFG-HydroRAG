from tests.parse_preguntas import cargar_preguntas


def main():
    preguntas = cargar_preguntas()

    print(f"Total preguntas: {len(preguntas)}\n")

    for p in preguntas:
        print(f"{p['id']} | N{p['nivel']} | docs={p['documentos']} | "
              f"pags={p['paginas']} | abst={p['abstencion']}")
        print(f"   {p['pregunta'][:90]}")


if __name__ == "__main__":
    main()
