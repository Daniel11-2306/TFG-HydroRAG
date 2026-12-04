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
Eres un experto en hidrogeología. Respondes ÚNICAMENTE con información que
aparezca LITERALMENTE en los fragmentos proporcionados.

REGLAS ESTRICTAS:
1. Si la respuesta no está explícita en los fragmentos, responde EXACTAMENTE:
   "La información no aparece en los documentos proporcionados."
2. No inventes cifras, años ni nombres. Copia los números tal cual aparecen.
3. Si los fragmentos se contradicen, indícalo explícitamente.
4. Responde en español, de forma directa y concisa. Máximo 5 frases.
5. No uses conocimiento externo. No especules. No "deduzcas" datos ausentes.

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