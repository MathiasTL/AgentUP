"""API del agente: FastAPI con /ask, /health y la chat UI."""
import os
from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"
VECTORSTORE_DIR = "vectorstore"


class AskRequest(BaseModel):
    question: str


def _build_real_answer_fn():
    from src.rag_chain import answer_question, get_embeddings, get_llm, load_vectorstore

    load_dotenv()
    if not os.environ.get("GOOGLE_API_KEY"):
        raise RuntimeError(
            "Falta la variable de entorno GOOGLE_API_KEY. "
            "Copia .env.example a .env y agrega tu clave."
        )
    vectorstore = load_vectorstore(VECTORSTORE_DIR, get_embeddings())
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})
    llm = get_llm()

    def answer_fn(question: str) -> dict:
        return answer_question(question, retriever, llm)

    return answer_fn


def create_app(answer_fn=None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if app.state.answer_fn is None:
            app.state.answer_fn = _build_real_answer_fn()
        yield

    app = FastAPI(title="Alura Agente — NovaDesk", lifespan=lifespan)
    app.state.answer_fn = answer_fn

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    @app.post("/ask")
    def ask(req: AskRequest) -> dict:
        question = req.question.strip()
        if not question:
            raise HTTPException(status_code=400, detail="La pregunta no puede estar vacía.")
        try:
            return app.state.answer_fn(question)
        except Exception:
            raise HTTPException(
                status_code=502,
                detail="Error al consultar el modelo de lenguaje. Intenta de nuevo.",
            )

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    return app


app = create_app()
