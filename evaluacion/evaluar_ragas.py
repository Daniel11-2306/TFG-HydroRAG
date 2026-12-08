import argparse
import asyncio
import os
import re

from pathlib import Path
from datetime import datetime

import pandas as pd

from dotenv import load_dotenv
from openai import AsyncOpenAI
from ragas.llms import llm_factory

from ragas.metrics.collections import (
    Faithfulness,
    ContextRecall,
    ContextPrecision,
    FactualCorrectness
)


RAIZ = Path(__file__).resolve().parent.parent

load_dotenv(RAIZ / ".env")


def obtener_contextos(evidencia):

    if pd.isna(evidencia):
        return []

    partes = re.split(
        r"(?im)(?=^\s*FRAGMENTO\s+\d+\b)",
        str(evidencia)
    )

    return [
        parte.strip()
        for parte in partes
        if parte.strip()
    ]


async def main():

    # ==================================================
    # CONFIGURACION
    # ==================================================

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "archivo",
        help="Archivo Excel generado por HydroRAG"
    )

    parser.add_argument(
        "--ids",
        help="IDs de preguntas separados por comas"
    )

    args = parser.parse_args()

    ruta = RAIZ / args.archivo

    df = pd.read_excel(
        ruta,
        sheet_name="Detalle"
    )

    columnas_necesarias = {
        "id",
        "pregunta",
        "respuesta",
        "esperada",
        "evidencia_juez",
        "debe_abstenerse",
        "motivo"
    }

    faltantes = columnas_necesarias - set(df.columns)

    if faltantes:
        raise ValueError(
            f"Columnas faltantes: {faltantes}"
        )

    if args.ids:

        ids = [
            identificador.strip()
            for identificador in args.ids.split(",")
        ]

        df = df[df["id"].isin(ids)].copy()

    if df.empty:
        raise ValueError("No hay preguntas para evaluar.")

    # ==================================================
    # MODELO EVALUADOR
    # ==================================================

    clave = os.getenv("DEEPSEEK_API_KEY")

    if not clave:
        raise ValueError(
            "No se encontro DEEPSEEK_API_KEY en .env"
        )

    cliente = AsyncOpenAI(
        api_key=clave,
        base_url="https://api.deepseek.com"
    )

    llm = llm_factory(
        "deepseek-chat",
        provider="openai",
        client=cliente,
        temperature=0
    )

    # ==================================================
    # METRICAS RAGAS
    # ==================================================

    faithfulness = Faithfulness(llm=llm)

    context_recall = ContextRecall(llm=llm)

    context_precision = ContextPrecision(llm=llm)

    factual_correctness = FactualCorrectness(llm=llm)

    nombres_metricas = [
        "faithfulness",
        "context_recall",
        "context_precision",
        "factual_correctness"
    ]

    resultados = []

    fecha = datetime.now().strftime("%Y%m%d_%H%M%S")

    salida = RAIZ / "resultados" / (
        f"ragas_{fecha}.xlsx"
    )

    print("=" * 70)
    print("EVALUACION RAGAS - HYDRORAG")
    print("=" * 70)

    print(f"Preguntas: {len(df)}")
    print("Modelo evaluador: DeepSeek")
    print(f"Archivo original: {ruta.name}")

    # ==================================================
    # EVALUACION DE PREGUNTAS
    # ==================================================

    for numero, (_, fila) in enumerate(
        df.iterrows(),
        start=1
    ):

        pregunta = str(fila["pregunta"])

        referencia = str(fila["esperada"])

        respuesta = (
            ""
            if pd.isna(fila["respuesta"])
            else str(fila["respuesta"])
        )

        contextos = obtener_contextos(
            fila["evidencia_juez"]
        )

        debe_abstenerse = str(
            fila["debe_abstenerse"]
        ).strip().lower() in (
            "true",
            "verdadero",
            "1",
            "1.0",
            "si",
            "sí"
        )

        respondida = (
            str(fila["motivo"]) == "respondida"
        )

        resultado = fila.to_dict()

        resultado.update({
            "faithfulness": None,
            "context_recall": None,
            "context_precision": None,
            "factual_correctness": None,
            "cantidad_contextos": len(contextos),
            "error_ragas": ""
        })

        print("\n" + "-" * 70)

        print(
            f"[{numero}/{len(df)}] {fila['id']}"
        )

        print(f"Pregunta: {pregunta}")

        errores = []

        async def calcular(nombre, metrica, **datos):

            try:

                puntuacion = await metrica.ascore(
                    **datos
                )

                resultado[nombre] = float(
                    puntuacion.value
                )

                print(
                    f"{nombre}: "
                    f"{resultado[nombre]:.4f}"
                )

            except Exception as error:

                mensaje = (
                    f"{nombre}: "
                    f"{type(error).__name__}: {error}"
                )

                errores.append(mensaje)

                print(mensaje)

        evidencia_truncada = (
            "[Texto truncado para Excel]"
            in str(fila["evidencia_juez"])
        )

        if evidencia_truncada:

            errores.append(
                "La evidencia fue truncada en Excel."
            )

        # ==================================================
        # CONTEXT RECALL
        # ==================================================

        if (
            not debe_abstenerse
            and contextos
            and not evidencia_truncada
        ):

            await calcular(
                "context_recall",
                context_recall,
                user_input=pregunta,
                retrieved_contexts=contextos,
                reference=referencia
            )

        # ==================================================
        # CONTEXT PRECISION
        # ==================================================

            await calcular(
                "context_precision",
                context_precision,
                user_input=pregunta,
                retrieved_contexts=contextos,
                reference=referencia
            )

        # ==================================================
        # FAITHFULNESS
        # ==================================================

        if (
            respondida
            and respuesta
            and contextos
            and not evidencia_truncada
        ):

            await calcular(
                "faithfulness",
                faithfulness,
                user_input=pregunta,
                response=respuesta,
                retrieved_contexts=contextos
            )

        # ==================================================
        # FACTUAL CORRECTNESS
        # ==================================================

        if (
            respondida
            and respuesta
            and not debe_abstenerse
        ):

            await calcular(
                "factual_correctness",
                factual_correctness,
                response=respuesta,
                reference=referencia
            )

        if not contextos:

            errores.append(
                "No hay evidencia documental almacenada."
            )

        if not respondida:

            print(
                "Abstencion: fidelidad y exactitud "
                "factual no aplican."
            )

        resultado["error_ragas"] = "\n".join(
            errores
        )

        resultados.append(resultado)

        # Guardar resultados despues de cada pregunta.

        pd.DataFrame(resultados).to_excel(
            salida,
            sheet_name="Detalle",
            index=False
        )

    # ==================================================
    # RESUMEN ESTADISTICO
    # ==================================================

    final = pd.DataFrame(resultados)

    resumen = []

    print("\n" + "=" * 70)
    print("RESULTADOS FINALES RAGAS")
    print("=" * 70)

    print(f"Preguntas evaluadas: {len(final)}")

    for metrica in nombres_metricas:

        valores = pd.to_numeric(
            final[metrica],
            errors="coerce"
        )

        promedio = valores.mean()

        resumen.append({
            "metrica": metrica,
            "promedio": promedio,
            "mediana": valores.median(),
            "minimo": valores.min(),
            "maximo": valores.max(),
            "evaluaciones_validas": valores.count()
        })

        print(
            f"{metrica:<25}"
            f"{promedio:.4f} "
            f"(n={valores.count()})"
        )

    # ==================================================
    # EXPORTACION FINAL
    # ==================================================

    with pd.ExcelWriter(
        salida,
        engine="openpyxl"
    ) as writer:

        final.to_excel(
            writer,
            sheet_name="Detalle",
            index=False
        )

        pd.DataFrame(resumen).to_excel(
            writer,
            sheet_name="Resumen",
            index=False
        )

    await cliente.close()

    print("=" * 70)

    print(f"Resultados guardados en:\n{salida}")


if __name__ == "__main__":

    asyncio.run(main())