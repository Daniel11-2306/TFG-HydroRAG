import os

from dotenv import load_dotenv

from langchain_openai import ChatOpenAI
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate


load_dotenv()


def crear_llm(modelo="ollama"):
    """
    Crea el modelo de lenguaje seleccionado.
    """
    if modelo == "ollama":
        return ChatOllama(model="llama3.2", temperature=0)
    elif modelo == "openai":
        return ChatOpenAI(model="gpt-4o-mini", temperature=0)
    elif modelo == "deepseek":
        return ChatOpenAI(
            model="deepseek-chat",
            temperature=0,
            api_key=os.getenv("DEEPSEEK_API_KEY"),
            base_url="https://api.deepseek.com"
        )
    else:
        raise ValueError(f"Modelo no válido: {modelo}")


def generar_respuesta(pregunta, documentos, modelo="ollama"):
    """
    Genera una respuesta utilizando los documentos recuperados por el RAG.
    """
    llm = crear_llm(modelo)

    contexto = "\n\n--- FRAGMENTO ---\n\n".join(
        documento.page_content for documento in documentos
    )

    # PROMPT MEJORADO PARA RAZONAMIENTO CON OPENAI
    prompt = ChatPromptTemplate.from_template(
        """
Eres un experto en hidrogeología respondiendo preguntas basándote estrictamente en los fragmentos de texto proporcionados.

INSTRUCCIONES CRÍTICAS:
1. Analiza TODOS los fragmentos antes de responder.
2. Si la respuesta exacta no está en una sola frase, DEDUCE la respuesta uniendo información de varios fragmentos.
3. Presta mucha atención a las tablas y cifras numéricas. Si hay números en el contexto, úsalos.
4. Si el usuario pregunta por un año, un pozo o una cifra, búscalo minuciosamente.
5. SOLO si tras analizar todo el contexto determinas que la información realmente no existe, responde: "La información no aparece en los documentos proporcionados".
6. Responde de forma directa y concisa.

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