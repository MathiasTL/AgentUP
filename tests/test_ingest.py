import json
from pathlib import Path

import pytest
from fpdf import FPDF

from src.ingest import load_documents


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
