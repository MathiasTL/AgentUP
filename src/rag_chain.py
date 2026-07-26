"""Cadena RAG: retriever + prompt anti-alucinación + Gemini."""
from pathlib import Path

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

NO_ANSWER = "No encuentro esa información en los documentos."

PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Eres el asistente interno de NovaDesk, una plataforma SaaS de mesa "
            "de ayuda. Respondes preguntas de colaboradores en español, de forma "
            "clara y breve, usando EXCLUSIVAMENTE la información del contexto "
            "proporcionado. Si el contexto no contiene la respuesta, responde "
            f'exactamente: "{NO_ANSWER}"',
        ),
        ("human", "Contexto:\n{context}\n\nPregunta: {question}"),
    ]
)


def get_embeddings() -> GoogleGenerativeAIEmbeddings:
    return GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")


def get_llm() -> ChatGoogleGenerativeAI:
    return ChatGoogleGenerativeAI(model="gemini-3.6-flash")


def load_vectorstore(path: str, embeddings) -> FAISS:
    return FAISS.load_local(
        path, embeddings, allow_dangerous_deserialization=True
    )


def format_source(doc: Document) -> str:
    name = Path(doc.metadata.get("source", "desconocido")).name
    page = doc.metadata.get("page")
    if page is not None:
        return f"{name} (página {page + 1})"
    return name


def _content_to_text(content) -> str:
    if isinstance(content, str):
        return content
    parts = []
    for block in content:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict) and block.get("type") == "text":
            parts.append(block.get("text", ""))
    return "".join(parts)


def answer_question(question: str, retriever, llm) -> dict:
    docs = retriever.invoke(question)
    context = "\n\n".join(d.page_content for d in docs)
    messages = PROMPT.format_messages(context=context, question=question)
    response = llm.invoke(messages)
    sources = sorted({format_source(d) for d in docs})
    return {"answer": _content_to_text(response.content), "sources": sources}
