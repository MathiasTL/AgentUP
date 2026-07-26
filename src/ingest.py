"""Ingesta: carga documentos multi-formato y construye el índice FAISS."""
import json
from pathlib import Path

from langchain_community.document_loaders import (
    BSHTMLLoader,
    CSVLoader,
    PyPDFLoader,
    TextLoader,
)
from langchain_core.documents import Document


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
