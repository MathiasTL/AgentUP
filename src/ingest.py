"""Ingesta: carga documentos multi-formato y construye el índice FAISS."""
import json
from pathlib import Path

from langchain_community.document_loaders import (
    BSHTMLLoader,
    CSVLoader,
    PyPDFLoader,
    TextLoader,
)
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
VECTORSTORE_DIR = "vectorstore"


def _load_json(path: Path) -> list[Document]:
    data = json.loads(path.read_text(encoding="utf-8"))
    text = json.dumps(data, ensure_ascii=False, indent=2)
    return [Document(page_content=text, metadata={"source": str(path)})]


_LOADERS = {
    ".pdf": lambda p: PyPDFLoader(str(p)).load(),
    ".md": lambda p: TextLoader(str(p), encoding="utf-8").load(),
    ".csv": lambda p: CSVLoader(str(p), encoding="utf-8").load(),
    ".html": lambda p: BSHTMLLoader(
        str(p), open_encoding="utf-8", bs_kwargs={"features": "html.parser"}
    ).load(),
    ".json": _load_json,
}


def load_documents(data_dir: Path) -> list[Document]:
    if not data_dir.is_dir():
        raise FileNotFoundError(f"No existe la carpeta de documentos: {data_dir}")
    docs: list[Document] = []
    for path in sorted(data_dir.iterdir()):
        loader = _LOADERS.get(path.suffix.lower())
        if loader is not None:
            docs.extend(loader(path))
    if not docs:
        raise FileNotFoundError(f"No hay documentos soportados en: {data_dir}")
    return docs


def split_documents(docs: list[Document]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
    )
    return splitter.split_documents(docs)


def build_vectorstore(chunks: list[Document], embeddings) -> FAISS:
    return FAISS.from_documents(chunks, embeddings)


def main() -> None:
    from src.rag_chain import get_embeddings

    docs = load_documents(Path("data"))
    chunks = split_documents(docs)
    print(f"{len(docs)} documentos -> {len(chunks)} chunks")
    vectorstore = build_vectorstore(chunks, get_embeddings())
    vectorstore.save_local(VECTORSTORE_DIR)
    print(f"Índice FAISS guardado en {VECTORSTORE_DIR}/")


if __name__ == "__main__":
    main()
