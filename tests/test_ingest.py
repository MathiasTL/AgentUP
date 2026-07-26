import json
from pathlib import Path

import pytest
from fpdf import FPDF
from langchain_community.embeddings import DeterministicFakeEmbedding

from src.ingest import build_vectorstore, load_documents, split_documents
from langchain_core.documents import Document as LCDocument


@pytest.fixture()
def data_dir(tmp_path: Path) -> Path:
    (tmp_path / "notas.md").write_text("# Título\nContenido markdown.", encoding="utf-8")
    (tmp_path / "tabla.csv").write_text(
        "col_a,col_b\nvalor1,valor2\nvalor3,valor4\n", encoding="utf-8"
    )
    (tmp_path / "datos.json").write_text(
        json.dumps({"clave": "valor con acentós"}, ensure_ascii=False), encoding="utf-8"
    )
    (tmp_path / "pagina.html").write_text(
        "<html><body><p>Texto en HTML.</p></body></html>", encoding="utf-8"
    )
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("helvetica", size=12)
    pdf.multi_cell(0, 8, "Texto dentro del PDF.")
    pdf.output(str(tmp_path / "doc.pdf"))
    (tmp_path / "ignorar.txt").write_text("no soportado", encoding="utf-8")
    return tmp_path


def test_load_documents_reads_all_supported_formats(data_dir: Path):
    docs = load_documents(data_dir)
    sources = {Path(d.metadata["source"]).name for d in docs}
    assert sources == {"notas.md", "tabla.csv", "datos.json", "pagina.html", "doc.pdf"}


def test_load_documents_extracts_text_content(data_dir: Path):
    docs = load_documents(data_dir)
    all_text = "\n".join(d.page_content for d in docs)
    assert "Contenido markdown" in all_text
    assert "valor1" in all_text
    assert "valor con acentós" in all_text
    assert "Texto en HTML" in all_text
    assert "Texto dentro del PDF" in all_text


def test_load_documents_missing_dir_raises(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        load_documents(tmp_path / "no_existe")


def test_load_documents_empty_dir_raises(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        load_documents(tmp_path)


def test_split_documents_respects_chunk_size():
    doc = LCDocument(page_content="palabra " * 1000, metadata={"source": "x.md"})
    chunks = split_documents([doc])
    assert len(chunks) > 1
    assert all(len(c.page_content) <= 1000 for c in chunks)
    assert all(c.metadata["source"] == "x.md" for c in chunks)


def test_split_documents_short_doc_is_single_chunk():
    doc = LCDocument(page_content="texto corto", metadata={"source": "y.md"})
    chunks = split_documents([doc])
    assert len(chunks) == 1


def test_build_vectorstore_indexes_and_retrieves(tmp_path):
    docs = [
        LCDocument(page_content="La política de reembolso dura 30 días.", metadata={"source": "a.md"}),
        LCDocument(page_content="El plan Pro cuesta 29 USD por mes.", metadata={"source": "b.md"}),
    ]
    embeddings = DeterministicFakeEmbedding(size=64)
    vs = build_vectorstore(docs, embeddings)
    results = vs.similarity_search("reembolso", k=1)
    assert len(results) == 1
    vs.save_local(str(tmp_path / "vs"))
    assert (tmp_path / "vs" / "index.faiss").exists()
