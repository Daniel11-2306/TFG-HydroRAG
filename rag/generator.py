import os

from dotenv import load_dotenv

from langchain_openai import ChatOpenAI
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate


load_dotenv()


def crear_llm(modelo="ollama"):
    """
    Crea el modelo de lenguaje seleccionado.

    Modelos disponibles:
    - ollama
    - openai
    - deepseek
    """

    if modelo == "ollama":

        return ChatOllama(
            model="llama3.2",
            temperature=0
        )

    elif modelo == "openai":

        return ChatOpenAI(
            model="gpt-4o-mini",
            temperature=0
        )

    elif modelo == "deepseek":

        return ChatOpenAI(
            model="deepseek-chat",
            temperature=0,
            api_key=os.getenv("DEEPSEEK_API_KEY"),
            base_url="https://api.deepseek.com"
        )

    else:

        raise ValueError(
            f"Modelo no válido: {modelo}"
        )


def generar_respuesta(
    pregunta,
    documentos,
    modelo="ollama"
):
    """
    Genera una respuesta utilizando los documentos
    recuperados por el RAG.
    """

    llm = crear_llm(modelo)

    contexto = "\n\n".join(
        documento.page_content
        for documento in documentos
    )

    prompt = ChatPromptTemplate.from_template(
        """
Eres un asistente especializado en información
hidrogeológica.

Responde la pregunta utilizando únicamente
la información proporcionada en el contexto.

Si la información necesaria no aparece en el
contexto, indica claramente que no se encuentra
en los documentos disponibles.

No inventes datos, referencias ni valores.

CONTEXTO:
{contexto}

PREGUNTA:
{pregunta}

RESPUESTA:
"""
    )

    mensajes = prompt.format_messages(
        contexto=contexto,
        pregunta=pregunta
    )

    respuesta = llm.invoke(mensajes)

    return respuesta.content