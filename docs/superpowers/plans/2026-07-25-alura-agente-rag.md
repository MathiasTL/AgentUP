# Alura Agente (RAG multi-formato) — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Agente RAG corporativo para el SaaS ficticio "NovaDesk" que responde preguntas en español sobre documentos internos en 5 formatos (PDF, MD, CSV, JSON, HTML), servido por FastAPI con chat mínimo y desplegado en GCP Cloud Run.

**Architecture:** Dos fases: (1) ingesta offline (`src/ingest.py`) que carga documentos por extensión, los trocea y construye un índice FAISS persistido en `vectorstore/`; (2) servicio online (`src/app.py`) que carga el índice al arrancar y responde `POST /ask` vía cadena LangChain (retriever top-4 → prompt anti-alucinación → Gemini). El índice viaja dentro de la imagen Docker.

**Tech Stack:** Python 3.12, LangChain, `langchain-google-genai` (Gemini `gemini-2.0-flash` + `models/text-embedding-004`), FAISS (`faiss-cpu`), FastAPI + uvicorn, fpdf2 (solo generación de docs), pytest.

## Global Constraints

- Respuestas del agente, documentos ficticios y README en **español**; código e identificadores en **inglés**.
- Los mensajes de commit **NO** deben incluir `Co-Authored-By` ni atribución a Claude (regla de `CLAUDE.md`).
- `GOOGLE_API_KEY` nunca se commitea; se carga desde entorno/`.env`.
- Fuera de alcance: autenticación, subida dinámica de documentos, formatos Word/Excel/PowerPoint, streaming, historial persistente.
- Si el contexto no contiene la respuesta, el agente responde: `"No encuentro esa información en los documentos."`
- Los tests unitarios no llaman APIs externas (usan fakes/stubs).

---

### Task 1: Scaffolding del proyecto

**Files:**
- Create: `requirements.txt`, `requirements-dev.txt`, `.gitignore`, `.env.example`, `src/__init__.py`, `tests/__init__.py`

**Interfaces:**
- Consumes: nada.
- Produces: entorno virtual funcional con dependencias instaladas; paquete `src` importable; `pytest` ejecutable.

- [ ] **Step 1: Crear archivos base**

`requirements.txt`:
```
langchain>=0.3
langchain-community>=0.3
langchain-google-genai>=2.0
faiss-cpu>=1.8
pypdf>=5.0
beautifulsoup4>=4.12
fastapi>=0.115
uvicorn>=0.30
python-dotenv>=1.0
```

`requirements-dev.txt`:
```
-r requirements.txt
pytest>=8.0
httpx>=0.27
fpdf2>=2.7
```

`.gitignore`:
```
.venv/
__pycache__/
*.pyc
.env
.pytest_cache/
```

`.env.example`:
```
GOOGLE_API_KEY=tu_api_key_de_google_ai_studio
```

`src/__init__.py` y `tests/__init__.py`: vacíos.

- [ ] **Step 2: Crear venv e instalar dependencias**

Run:
```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements-dev.txt
```
Expected: instalación sin errores.

- [ ] **Step 3: Verificar que pytest corre**

Run: `.venv/bin/pytest --collect-only`
Expected: `no tests ran` / colección vacía, exit sin error de import.

- [ ] **Step 4: Commit**

```bash
git add requirements.txt requirements-dev.txt .gitignore .env.example src/__init__.py tests/__init__.py
git commit -m "chore: scaffolding del proyecto (deps, gitignore, env example)"
```

---

### Task 2: Documentos ficticios de NovaDesk (5 formatos)

**Files:**
- Create: `scripts/generate_docs.py`, `data/terminos_de_uso.md`, `data/planes_precios.json`, `data/faq_soporte.html`, `data/integraciones.csv`, `data/base_conocimiento.pdf` (generado por el script)

**Interfaces:**
- Consumes: nada.
- Produces: carpeta `data/` con 5 documentos coherentes entre sí. Datos canónicos que TODOS los documentos respetan: planes Starter (9 USD/mes, 3 usuarios, 5 GB), Pro (29 USD/mes, 20 usuarios, 50 GB), Enterprise (precio a medida, usuarios ilimitados, 500 GB); soporte por email 24/7 en Pro y Enterprise, solo horario laboral (L-V 9:00-18:00 GMT-5) en Starter; prueba gratuita de 14 días; reembolso dentro de los primeros 30 días.

- [ ] **Step 1: Escribir los 4 documentos de texto**

`data/terminos_de_uso.md`:
```markdown
# Términos de Uso — NovaDesk

**Última actualización: enero de 2026**

## 1. Descripción del servicio
NovaDesk es una plataforma SaaS de mesa de ayuda (help desk) que centraliza
tickets de soporte, chat en vivo y base de conocimiento para equipos de
atención al cliente.

## 2. Cuentas y planes
El registro requiere un correo corporativo válido. Ofrecemos tres planes:
Starter, Pro y Enterprise. Todos los planes incluyen una prueba gratuita de
14 días sin necesidad de tarjeta de crédito.

## 3. Pagos y facturación
La facturación es mensual y por adelantado. Los precios se expresan en
dólares estadounidenses (USD). El plan Starter cuesta 9 USD por mes, el plan
Pro cuesta 29 USD por mes y el plan Enterprise tiene precio a medida según
contrato.

## 4. Política de reembolso
El cliente puede solicitar un reembolso completo dentro de los primeros
30 días posteriores al primer pago, escribiendo a facturacion@novadesk.example.
Pasado ese plazo no se emiten reembolsos por períodos ya facturados.

## 5. Cancelación
La suscripción puede cancelarse en cualquier momento desde el panel de
administración. La cancelación surte efecto al final del ciclo de facturación
en curso.

## 6. Uso aceptable
Está prohibido usar NovaDesk para enviar spam, alojar contenido ilegal o
intentar acceder a datos de otros clientes. El incumplimiento habilita la
suspensión inmediata de la cuenta.

## 7. Protección de datos
Los datos de los clientes se alojan cifrados en reposo y en tránsito. NovaDesk
no vende datos personales a terceros. Las copias de seguridad se realizan
cada 24 horas y se retienen por 30 días.
```

`data/planes_precios.json`:
```json
{
  "moneda": "USD",
  "prueba_gratuita_dias": 14,
  "planes": [
    {
      "nombre": "Starter",
      "precio_mensual": 9,
      "usuarios_incluidos": 3,
      "almacenamiento_gb": 5,
      "soporte": "Email en horario laboral (lunes a viernes, 9:00 a 18:00 GMT-5)",
      "caracteristicas": ["Tickets ilimitados", "1 buzón de correo", "Informes básicos"]
    },
    {
      "nombre": "Pro",
      "precio_mensual": 29,
      "usuarios_incluidos": 20,
      "almacenamiento_gb": 50,
      "soporte": "Email 24/7",
      "caracteristicas": ["Todo lo de Starter", "Chat en vivo", "5 buzones de correo", "Informes avanzados", "Automatizaciones"]
    },
    {
      "nombre": "Enterprise",
      "precio_mensual": null,
      "precio_nota": "Precio a medida según contrato",
      "usuarios_incluidos": "ilimitados",
      "almacenamiento_gb": 500,
      "soporte": "Email 24/7 y gerente de cuenta dedicado",
      "caracteristicas": ["Todo lo de Pro", "SSO/SAML", "SLA del 99,9 %", "Auditoría de accesos"]
    }
  ]
}
```

`data/faq_soporte.html`:
```html
<!DOCTYPE html>
<html lang="es">
<head><meta charset="utf-8"><title>FAQ de soporte — NovaDesk</title></head>
<body>
<h1>Preguntas frecuentes de soporte — NovaDesk</h1>

<h2>¿Cómo restablezco mi contraseña?</h2>
<p>En la pantalla de inicio de sesión haz clic en "Olvidé mi contraseña" y
recibirás un enlace por correo. El enlace expira a las 2 horas.</p>

<h2>¿Cuál es el horario de soporte?</h2>
<p>Los clientes del plan Starter tienen soporte por email de lunes a viernes
de 9:00 a 18:00 (GMT-5). Los planes Pro y Enterprise cuentan con soporte por
email 24/7.</p>

<h2>¿Puedo cambiar de plan en cualquier momento?</h2>
<p>Sí. Las mejoras de plan se aplican de inmediato con cobro prorrateado; las
bajas de plan se aplican al inicio del siguiente ciclo de facturación.</p>

<h2>¿Qué pasa si supero el límite de almacenamiento?</h2>
<p>La plataforma sigue funcionando, pero no podrás adjuntar archivos nuevos
hasta liberar espacio o subir de plan.</p>

<h2>¿NovaDesk tiene aplicación móvil?</h2>
<p>Sí, disponible para iOS y Android. Se incluye en todos los planes sin
costo adicional.</p>

<h2>¿Cómo exporto mis datos?</h2>
<p>Desde Configuración → Exportar datos puedes descargar todos tus tickets y
contactos en formato CSV. La exportación está disponible en todos los planes.</p>
</body>
</html>
```

`data/integraciones.csv`:
```csv
integracion,categoria,planes_disponibles,descripcion
Slack,Mensajería,"Starter, Pro, Enterprise",Recibe notificaciones de tickets nuevos en canales de Slack
WhatsApp Business,Mensajería,"Pro, Enterprise",Convierte mensajes de WhatsApp en tickets automáticamente
Shopify,E-commerce,"Pro, Enterprise",Muestra datos del pedido del cliente junto a cada ticket
Zapier,Automatización,"Starter, Pro, Enterprise",Conecta NovaDesk con más de 5000 aplicaciones
Salesforce,CRM,Enterprise,Sincroniza contactos y casos con Salesforce
Google Analytics,Analítica,"Pro, Enterprise",Mide el uso del centro de ayuda
Jira,Desarrollo,"Pro, Enterprise",Escala tickets como issues de Jira
```

- [ ] **Step 2: Escribir `scripts/generate_docs.py` (genera el PDF)**

```python
"""Genera data/base_conocimiento.pdf, la base de conocimiento de NovaDesk."""
from pathlib import Path

from fpdf import FPDF

SECTIONS = [
    ("Guía de la base de conocimiento de NovaDesk", ""),
    ("1. Primeros pasos", (
        "Para crear una cuenta en NovaDesk visita el sitio y regístrate con tu "
        "correo corporativo. Todos los planes incluyen una prueba gratuita de "
        "14 días sin tarjeta de crédito. Durante el onboarding el asistente te "
        "guía para conectar tu primer buzón de correo y crear tu primer ticket."
    )),
    ("2. Gestión de tickets", (
        "Cada correo entrante se convierte en un ticket con estado Abierto, "
        "En progreso, En espera o Resuelto. Los tickets pueden asignarse a "
        "agentes, etiquetarse y priorizarse (Baja, Media, Alta, Urgente). Los "
        "tickets resueltos se cierran automáticamente tras 7 días sin respuesta "
        "del cliente."
    )),
    ("3. Chat en vivo", (
        "El chat en vivo está disponible en los planes Pro y Enterprise. Se "
        "instala pegando un fragmento de JavaScript en el sitio web. Las "
        "conversaciones de chat no atendidas en 5 minutos se convierten "
        "automáticamente en tickets de correo."
    )),
    ("4. Automatizaciones", (
        "Las automatizaciones (plan Pro en adelante) permiten reglas del tipo "
        "'si el asunto contiene factura, asignar al equipo de facturación'. "
        "Cada cuenta Pro admite hasta 20 reglas activas; Enterprise no tiene "
        "límite."
    )),
    ("5. Informes", (
        "Los informes básicos (todos los planes) muestran volumen de tickets y "
        "tiempo medio de primera respuesta. Los informes avanzados (Pro y "
        "Enterprise) agregan satisfacción del cliente (CSAT), rendimiento por "
        "agente y exportación programada por correo."
    )),
    ("6. Seguridad y disponibilidad", (
        "NovaDesk cifra los datos en reposo y en tránsito. El plan Enterprise "
        "incluye inicio de sesión único (SSO/SAML), auditoría de accesos y un "
        "SLA de disponibilidad del 99,9 %. Las copias de seguridad se realizan "
        "cada 24 horas y se retienen por 30 días."
    )),
    ("7. Límites por plan", (
        "Starter: 3 usuarios y 5 GB de almacenamiento. Pro: 20 usuarios y "
        "50 GB. Enterprise: usuarios ilimitados y 500 GB. El almacenamiento "
        "cuenta los archivos adjuntos de los tickets."
    )),
]


def main() -> None:
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    title, _ = SECTIONS[0]
    pdf.set_font("helvetica", style="B", size=16)
    pdf.multi_cell(0, 10, title)
    pdf.ln(4)
    for heading, body in SECTIONS[1:]:
        pdf.set_font("helvetica", style="B", size=12)
        pdf.multi_cell(0, 8, heading)
        pdf.set_font("helvetica", size=11)
        pdf.multi_cell(0, 6, body)
        pdf.ln(3)
    out = Path(__file__).resolve().parent.parent / "data" / "base_conocimiento.pdf"
    pdf.output(str(out))
    print(f"PDF generado en {out}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 3: Generar el PDF y verificar los 5 archivos**

Run:
```bash
.venv/bin/python scripts/generate_docs.py
ls -la data/
```
Expected: `data/` contiene `base_conocimiento.pdf`, `terminos_de_uso.md`, `planes_precios.json`, `faq_soporte.html`, `integraciones.csv`.

- [ ] **Step 4: Commit**

```bash
git add scripts/generate_docs.py data/
git commit -m "feat: documentos ficticios de NovaDesk en 5 formatos"
```

---

### Task 3: Carga de documentos por extensión (`load_documents`)

**Files:**
- Create: `src/ingest.py`
- Test: `tests/test_ingest.py`

**Interfaces:**
- Consumes: archivos en una carpeta (como los de Task 2).
- Produces: `load_documents(data_dir: Path) -> list[Document]` — carga `.pdf`, `.md`, `.csv`, `.json`, `.html` de `data_dir`; ignora extensiones desconocidas; cada `Document.metadata["source"]` contiene la ruta del archivo de origen. Lanza `FileNotFoundError` si la carpeta no existe o no contiene documentos soportados.

- [ ] **Step 1: Escribir los tests que fallan**

`tests/test_ingest.py`:
```python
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
```

- [ ] **Step 2: Verificar que fallan**

Run: `.venv/bin/pytest tests/test_ingest.py -v`
Expected: FAIL con `ImportError`/`ModuleNotFoundError` (no existe `src.ingest`).

- [ ] **Step 3: Implementar `load_documents`**

`src/ingest.py`:
```python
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
    ".html": lambda p: BSHTMLLoader(str(p), open_encoding="utf-8").load(),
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
```

- [ ] **Step 4: Verificar que pasan**

Run: `.venv/bin/pytest tests/test_ingest.py -v`
Expected: 4 PASS.

- [ ] **Step 5: Commit**

```bash
git add src/ingest.py tests/test_ingest.py
git commit -m "feat: carga de documentos por extensión (pdf, md, csv, json, html)"
```

---

### Task 4: Chunking y construcción del índice FAISS

**Files:**
- Modify: `src/ingest.py`
- Test: `tests/test_ingest.py`

**Interfaces:**
- Consumes: `load_documents` (Task 3).
- Produces: `split_documents(docs: list[Document]) -> list[Document]` (chunks de 1000 caracteres, solape 200, metadata preservada) y `build_vectorstore(chunks: list[Document], embeddings) -> FAISS`. Ejecutable como script: `python -m src.ingest` lee `data/`, construye el índice con embeddings de Gemini y lo guarda en `vectorstore/` (usa `get_embeddings` de Task 5; ver nota en Step 3: el bloque `main` se completa aquí pero se ejecuta recién en Task 7).

- [ ] **Step 1: Escribir los tests que fallan**

Añadir a `tests/test_ingest.py`:
```python
from langchain_community.embeddings import DeterministicFakeEmbedding

from src.ingest import build_vectorstore, split_documents
from langchain_core.documents import Document as LCDocument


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
```

- [ ] **Step 2: Verificar que fallan**

Run: `.venv/bin/pytest tests/test_ingest.py -v`
Expected: los 3 tests nuevos FAIL con `ImportError` (no existen `split_documents` ni `build_vectorstore`); los 4 anteriores PASS.

- [ ] **Step 3: Implementar chunking, índice y bloque main**

Añadir a `src/ingest.py` (imports arriba, resto al final):
```python
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
VECTORSTORE_DIR = "vectorstore"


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
```

Nota: `get_embeddings` se implementa en Task 5; el bloque `main` no se ejecuta hasta Task 7, así que el import diferido no rompe los tests de esta task.

- [ ] **Step 4: Verificar que pasan**

Run: `.venv/bin/pytest tests/test_ingest.py -v`
Expected: 7 PASS.

- [ ] **Step 5: Commit**

```bash
git add src/ingest.py tests/test_ingest.py
git commit -m "feat: chunking y construcción del índice FAISS"
```

---

### Task 5: Cadena RAG (`rag_chain.py`)

**Files:**
- Create: `src/rag_chain.py`
- Test: `tests/test_rag_chain.py`

**Interfaces:**
- Consumes: índice FAISS (Tasks 4/7).
- Produces:
  - `get_embeddings() -> GoogleGenerativeAIEmbeddings` (modelo `models/text-embedding-004`; requiere `GOOGLE_API_KEY`).
  - `get_llm() -> ChatGoogleGenerativeAI` (modelo `gemini-2.0-flash`, `temperature=0`).
  - `load_vectorstore(path: str, embeddings) -> FAISS` (con `allow_dangerous_deserialization=True`; el índice es propio, generado por nosotros).
  - `format_source(doc: Document) -> str` — `"archivo.ext"` o `"archivo.pdf (página N)"` (1-indexada).
  - `answer_question(question: str, retriever, llm) -> dict` con claves `answer: str` y `sources: list[str]` (fuentes únicas, ordenadas). `retriever` es cualquier objeto con `.invoke(str) -> list[Document]`; `llm` cualquier chat model de LangChain.
  - `NO_ANSWER = "No encuentro esa información en los documentos."` (constante usada en el prompt).

- [ ] **Step 1: Escribir los tests que fallan**

`tests/test_rag_chain.py`:
```python
from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from src.rag_chain import answer_question, format_source


class StubRetriever:
    def __init__(self, docs):
        self.docs = docs
        self.last_query = None

    def invoke(self, query):
        self.last_query = query
        return self.docs


def _docs():
    return [
        Document(
            page_content="El plan Pro cuesta 29 USD por mes.",
            metadata={"source": "data/planes_precios.json"},
        ),
        Document(
            page_content="Límites por plan: Pro 20 usuarios.",
            metadata={"source": "data/base_conocimiento.pdf", "page": 2},
        ),
    ]


def test_answer_question_returns_answer_and_sources():
    retriever = StubRetriever(_docs())
    llm = FakeListChatModel(responses=["El plan Pro cuesta 29 USD por mes."])
    result = answer_question("¿Cuánto cuesta el plan Pro?", retriever, llm)
    assert result["answer"] == "El plan Pro cuesta 29 USD por mes."
    assert result["sources"] == [
        "base_conocimiento.pdf (página 3)",
        "planes_precios.json",
    ]
    assert retriever.last_query == "¿Cuánto cuesta el plan Pro?"


def test_format_source_without_page():
    doc = Document(page_content="x", metadata={"source": "data/faq_soporte.html"})
    assert format_source(doc) == "faq_soporte.html"


def test_format_source_with_page_is_one_indexed():
    doc = Document(page_content="x", metadata={"source": "data/doc.pdf", "page": 0})
    assert format_source(doc) == "doc.pdf (página 1)"


def test_sources_are_deduplicated():
    docs = [
        Document(page_content="a", metadata={"source": "data/terminos_de_uso.md"}),
        Document(page_content="b", metadata={"source": "data/terminos_de_uso.md"}),
    ]
    llm = FakeListChatModel(responses=["respuesta"])
    result = answer_question("pregunta", StubRetriever(docs), llm)
    assert result["sources"] == ["terminos_de_uso.md"]
```

- [ ] **Step 2: Verificar que fallan**

Run: `.venv/bin/pytest tests/test_rag_chain.py -v`
Expected: FAIL con `ModuleNotFoundError: src.rag_chain`.

- [ ] **Step 3: Implementar `src/rag_chain.py`**

```python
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
    return GoogleGenerativeAIEmbeddings(model="models/text-embedding-004")


def get_llm() -> ChatGoogleGenerativeAI:
    return ChatGoogleGenerativeAI(model="gemini-2.0-flash", temperature=0)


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


def answer_question(question: str, retriever, llm) -> dict:
    docs = retriever.invoke(question)
    context = "\n\n".join(d.page_content for d in docs)
    messages = PROMPT.format_messages(context=context, question=question)
    response = llm.invoke(messages)
    sources = sorted({format_source(d) for d in docs})
    return {"answer": response.content, "sources": sources}
```

- [ ] **Step 4: Verificar que pasan**

Run: `.venv/bin/pytest tests/test_rag_chain.py -v`
Expected: 4 PASS.

- [ ] **Step 5: Commit**

```bash
git add src/rag_chain.py tests/test_rag_chain.py
git commit -m "feat: cadena RAG con prompt anti-alucinación y fuentes"
```

---

### Task 6: API FastAPI + chat UI

**Files:**
- Create: `src/app.py`, `static/index.html`
- Test: `tests/test_app.py`

**Interfaces:**
- Consumes: `get_embeddings`, `get_llm`, `load_vectorstore`, `answer_question` (Task 5); índice en `vectorstore/` (Task 7).
- Produces:
  - `create_app(answer_fn=None) -> FastAPI`. Si `answer_fn` es `None`, el arranque (lifespan) valida `GOOGLE_API_KEY` (RuntimeError si falta), carga `vectorstore/` y construye `answer_fn` real con retriever top-4 (`vectorstore.as_retriever(search_kwargs={"k": 4})`).
  - Endpoints: `GET /health` → `{"status": "ok"}`; `POST /ask` con body `{"question": str}` → `{"answer": str, "sources": [str]}` (400 si vacía, 502 si el LLM falla); `GET /` → `static/index.html`.
  - Instancia module-level `app = create_app()` para uvicorn.

- [ ] **Step 1: Escribir los tests que fallan**

`tests/test_app.py`:
```python
import pytest
from fastapi.testclient import TestClient

from src.app import create_app


def fake_answer_fn(question: str) -> dict:
    return {"answer": f"Respuesta a: {question}", "sources": ["faq_soporte.html"]}


def failing_answer_fn(question: str) -> dict:
    raise RuntimeError("gemini caído")


@pytest.fixture()
def client() -> TestClient:
    return TestClient(create_app(answer_fn=fake_answer_fn))


def test_health(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_ask_returns_answer_and_sources(client):
    resp = client.post("/ask", json={"question": "¿Cuánto cuesta el plan Pro?"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["answer"] == "Respuesta a: ¿Cuánto cuesta el plan Pro?"
    assert body["sources"] == ["faq_soporte.html"]


def test_ask_empty_question_returns_400(client):
    resp = client.post("/ask", json={"question": "   "})
    assert resp.status_code == 400


def test_ask_missing_question_returns_422(client):
    resp = client.post("/ask", json={})
    assert resp.status_code == 422


def test_ask_llm_failure_returns_502():
    client = TestClient(create_app(answer_fn=failing_answer_fn))
    resp = client.post("/ask", json={"question": "hola"})
    assert resp.status_code == 502
    assert "stack" not in resp.json()["detail"].lower()


def test_root_serves_chat_ui(client):
    resp = client.get("/")
    assert resp.status_code == 200
    assert "text/html" in resp.headers["content-type"]
    assert "NovaDesk" in resp.text
```

- [ ] **Step 2: Verificar que fallan**

Run: `.venv/bin/pytest tests/test_app.py -v`
Expected: FAIL con `ModuleNotFoundError: src.app`.

- [ ] **Step 3: Implementar `src/app.py`**

```python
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
```

- [ ] **Step 4: Implementar `static/index.html`**

```html
<!DOCTYPE html>
<html lang="es">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Alura Agente — NovaDesk</title>
  <style>
    body { font-family: system-ui, sans-serif; max-width: 720px; margin: 0 auto; padding: 1rem; }
    h1 { font-size: 1.3rem; }
    #chat { border: 1px solid #ccc; border-radius: 8px; padding: 1rem; min-height: 300px; }
    .msg { margin: 0.5rem 0; padding: 0.5rem 0.75rem; border-radius: 8px; white-space: pre-wrap; }
    .user { background: #e3f2fd; text-align: right; }
    .bot { background: #f1f1f1; }
    .sources { font-size: 0.8rem; color: #666; margin-top: 0.25rem; }
    form { display: flex; gap: 0.5rem; margin-top: 1rem; }
    input { flex: 1; padding: 0.6rem; border: 1px solid #ccc; border-radius: 8px; }
    button { padding: 0.6rem 1.2rem; border: 0; border-radius: 8px; background: #1565c0; color: #fff; cursor: pointer; }
    button:disabled { background: #90a4ae; }
  </style>
</head>
<body>
  <h1>🤖 Alura Agente — Asistente interno de NovaDesk</h1>
  <p>Pregunta sobre planes, precios, soporte, integraciones o políticas de NovaDesk.</p>
  <div id="chat"></div>
  <form id="form">
    <input id="question" placeholder="Ej.: ¿Cuánto cuesta el plan Pro?" autocomplete="off" required>
    <button id="send" type="submit">Enviar</button>
  </form>
  <script>
    const chat = document.getElementById("chat");
    const form = document.getElementById("form");
    const input = document.getElementById("question");
    const send = document.getElementById("send");

    function addMsg(text, cls, sources) {
      const div = document.createElement("div");
      div.className = "msg " + cls;
      div.textContent = text;
      if (sources && sources.length) {
        const src = document.createElement("div");
        src.className = "sources";
        src.textContent = "Fuentes: " + sources.join(", ");
        div.appendChild(src);
      }
      chat.appendChild(div);
      chat.scrollTop = chat.scrollHeight;
    }

    form.addEventListener("submit", async (e) => {
      e.preventDefault();
      const question = input.value.trim();
      if (!question) return;
      addMsg(question, "user");
      input.value = "";
      send.disabled = true;
      try {
        const resp = await fetch("/ask", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ question }),
        });
        const body = await resp.json();
        if (resp.ok) addMsg(body.answer, "bot", body.sources);
        else addMsg("Error: " + body.detail, "bot");
      } catch {
        addMsg("Error de conexión con el servidor.", "bot");
      } finally {
        send.disabled = false;
        input.focus();
      }
    });
  </script>
</body>
</html>
```

- [ ] **Step 5: Verificar que pasan todos los tests**

Run: `.venv/bin/pytest -v`
Expected: todos PASS (ingest + rag_chain + app).

- [ ] **Step 6: Commit**

```bash
git add src/app.py static/index.html tests/test_app.py
git commit -m "feat: API FastAPI con /ask, /health y chat UI mínima"
```

---

### Task 7: Ingesta real y verificación end-to-end local

**Files:**
- Create: `vectorstore/index.faiss`, `vectorstore/index.pkl` (generados), `.env` (local, NO se commitea)

**Interfaces:**
- Consumes: `python -m src.ingest` (Task 4), API completa (Task 6). Requiere `GOOGLE_API_KEY` real del usuario (Google AI Studio).
- Produces: índice FAISS commiteado en `vectorstore/`; servicio verificado localmente respondiendo las preguntas de ejemplo del README.

- [ ] **Step 1: Configurar la API key**

Pedir al usuario su `GOOGLE_API_KEY` de Google AI Studio (https://aistudio.google.com/apikey) si no la ha provisto. Crear `.env` local:
```bash
cp .env.example .env
# editar .env con la clave real
```

- [ ] **Step 2: Ejecutar la ingesta real**

Run: `.venv/bin/python -m src.ingest`
Expected: imprime `N documentos -> M chunks` y `Índice FAISS guardado en vectorstore/`; existen `vectorstore/index.faiss` y `vectorstore/index.pkl`.

- [ ] **Step 3: Levantar el servicio y probar E2E**

Run: `.venv/bin/uvicorn src.app:app --port 8000` (en background) y luego:
```bash
curl -s localhost:8000/health
curl -s -X POST localhost:8000/ask -H 'Content-Type: application/json' \
  -d '{"question": "¿Cuánto cuesta el plan Pro y qué incluye?"}'
curl -s -X POST localhost:8000/ask -H 'Content-Type: application/json' \
  -d '{"question": "¿Qué integraciones están disponibles en el plan Starter?"}'
curl -s -X POST localhost:8000/ask -H 'Content-Type: application/json' \
  -d '{"question": "¿Cuál es la política de reembolso?"}'
curl -s -X POST localhost:8000/ask -H 'Content-Type: application/json' \
  -d '{"question": "¿Cuál es la capital de Francia?"}'
```
Expected: las 3 primeras devuelven respuestas correctas según los datos canónicos (Pro = 29 USD/mes; Starter tiene Slack y Zapier; reembolso dentro de 30 días) con `sources`; la 4ª responde `"No encuentro esa información en los documentos."`. Probar también la UI en el navegador (`http://localhost:8000/`).

- [ ] **Step 4: Commit del índice**

```bash
git add vectorstore/
git commit -m "feat: índice FAISS generado a partir de los documentos de NovaDesk"
```

---

### Task 8: Dockerfile y verificación del contenedor

**Files:**
- Create: `Dockerfile`, `.dockerignore`

**Interfaces:**
- Consumes: `requirements.txt`, `src/`, `static/`, `vectorstore/`.
- Produces: imagen Docker que arranca con `GOOGLE_API_KEY` como env var y escucha en `$PORT` (default 8080) — el contrato que Cloud Run espera.

- [ ] **Step 1: Escribir `Dockerfile` y `.dockerignore`**

`Dockerfile`:
```dockerfile
FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ src/
COPY static/ static/
COPY vectorstore/ vectorstore/

ENV PORT=8080
EXPOSE 8080

CMD exec uvicorn src.app:app --host 0.0.0.0 --port ${PORT}
```

`.dockerignore`:
```
.venv/
.git/
__pycache__/
*.pyc
.env
tests/
docs/
data/
scripts/
.pytest_cache/
```

- [ ] **Step 2: Build y run local del contenedor**

Run:
```bash
docker build -t alura-agente .
docker run --rm -p 8080:8080 -e GOOGLE_API_KEY="$(grep GOOGLE_API_KEY .env | cut -d= -f2)" alura-agente
```
(Si Docker no está disponible localmente, saltar este step y validar directamente en Cloud Run en Task 9, anotándolo.)

- [ ] **Step 3: Smoke test contra el contenedor**

Run:
```bash
curl -s localhost:8080/health
curl -s -X POST localhost:8080/ask -H 'Content-Type: application/json' \
  -d '{"question": "¿Cuánto cuesta el plan Pro?"}'
```
Expected: `{"status":"ok"}` y respuesta con "29 USD".

- [ ] **Step 4: Commit**

```bash
git add Dockerfile .dockerignore
git commit -m "feat: Dockerfile para deploy en Cloud Run"
```

---

### Task 9: Deploy en GCP Cloud Run

**Files:**
- Ninguno nuevo (usa lo ya commiteado).

**Interfaces:**
- Consumes: Dockerfile (Task 8), cuenta GCP free tier del usuario con `gcloud` autenticado.
- Produces: servicio público en Cloud Run con URL HTTPS; evidencia (captura) para el README.

- [ ] **Step 1: Preparar gcloud**

Verificar autenticación y proyecto (pedir al usuario `! gcloud auth login` si hace falta):
```bash
gcloud config get-value project
gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com
```

- [ ] **Step 2: Deploy desde el código fuente**

```bash
gcloud run deploy alura-agente \
  --source . \
  --region us-central1 \
  --allow-unauthenticated \
  --set-env-vars "GOOGLE_API_KEY=<clave>" \
  --memory 1Gi
```
Expected: termina con `Service URL: https://alura-agente-....run.app`.
Nota: pasar la clave inline solo aquí; no queda en el repo. (Alternativa más limpia si el usuario quiere: Secret Manager.)

- [ ] **Step 3: Verificar el servicio público**

```bash
curl -s https://<URL>/health
curl -s -X POST https://<URL>/ask -H 'Content-Type: application/json' \
  -d '{"question": "¿Cuál es la política de reembolso?"}'
```
Expected: `{"status":"ok"}` y respuesta correcta. Abrir la URL en el navegador y hacer una pregunta desde la UI.

- [ ] **Step 4: Capturar evidencia**

El usuario toma una captura de pantalla de la UI respondiendo en la URL de Cloud Run y la guarda como `docs/img/deploy-cloud-run.png`.

```bash
git add docs/img/deploy-cloud-run.png
git commit -m "docs: evidencia del deploy en Cloud Run"
```

---

### Task 10: README y publicación en GitHub

**Files:**
- Create: `README.md`
- Modify: ninguno.

**Interfaces:**
- Consumes: URL real de Cloud Run (Task 9), captura (`docs/img/deploy-cloud-run.png`), respuestas E2E reales (Task 7) para los ejemplos.
- Produces: README completo; repo público en GitHub con todo el historial.

- [ ] **Step 1: Escribir `README.md`**

Estructura obligatoria (rellenar `<URL>` y los ejemplos con las respuestas reales obtenidas en Tasks 7/9):

```markdown
# 🤖 Alura Agente — Asistente interno de NovaDesk

Agente de IA corporativo (challenge final de Alura) que responde preguntas en
lenguaje natural sobre los documentos internos de NovaDesk, un SaaS ficticio
de mesa de ayuda. Procesa 5 formatos de documento (PDF, Markdown, CSV, JSON y
HTML) y está desplegado públicamente en la nube.

**Demo en vivo:** <URL de Cloud Run>

![Agente corriendo en Cloud Run](docs/img/deploy-cloud-run.png)

## Arquitectura

```
          INGESTA (offline)                      SERVICIO (online)
data/ (pdf, md, csv, json, html)          Usuario → GET /  (chat UI)
   │  loaders por extensión                        POST /ask {"question"}
   ▼                                                  │
chunks (1000 chars, solape 200)                       ▼
   │  embeddings Gemini                    FAISS retriever (top-4 chunks)
   ▼   (text-embedding-004)                           │
índice FAISS → vectorstore/  ──────────►  prompt con contexto → Gemini
                                           (gemini-2.0-flash)
                                                      │
                                                      ▼
                                        {"answer": ..., "sources": [...]}
```

- **Ingesta** (`src/ingest.py`): carga los documentos según su extensión,
  los trocea y construye un índice vectorial FAISS que se persiste en disco.
- **Cadena RAG** (`src/rag_chain.py`): busca los 4 fragmentos más relevantes
  y se los pasa a Gemini con un prompt que le prohíbe inventar: si la
  respuesta no está en los documentos, lo dice explícitamente.
- **API** (`src/app.py`): FastAPI con `POST /ask`, `GET /health` y una chat
  UI mínima. El índice viaja dentro de la imagen Docker, por lo que el
  servicio no depende de ninguna base de datos externa.

## Ejemplos de preguntas y respuestas

| Pregunta | Respuesta del agente |
|---|---|
| ¿Cuánto cuesta el plan Pro y qué incluye? | <respuesta real> |
| ¿Qué integraciones están disponibles en el plan Starter? | <respuesta real> |
| ¿Cuál es la política de reembolso? | <respuesta real> |
| ¿Cuál es la capital de Francia? | No encuentro esa información en los documentos. |

## Ejecución local

Requisitos: Python 3.12+ y una API key gratuita de
[Google AI Studio](https://aistudio.google.com/apikey).

```bash
git clone <repo> && cd <repo>
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # y coloca tu GOOGLE_API_KEY
python -m src.ingest        # (re)construye el índice FAISS
uvicorn src.app:app --port 8000
# abre http://localhost:8000
```

Tests: `pip install -r requirements-dev.txt && pytest`

## Deploy en la nube (GCP Cloud Run)

```bash
gcloud run deploy alura-agente --source . --region us-central1 \
  --allow-unauthenticated --set-env-vars "GOOGLE_API_KEY=<tu-clave>" --memory 1Gi
```

> **Nota sobre OCI:** el challenge sugiere Oracle Cloud (OCI). Este proyecto
> usa GCP Cloud Run por disponibilidad de cuenta free tier del autor; el reto
> permite usar la herramienta que tenga más sentido para el proyecto. El
> servicio está containerizado, por lo que el mismo `Dockerfile` puede
> desplegarse en OCI Compute sin cambios de código.

## Estructura del repositorio

```
data/           documentos ficticios de NovaDesk (5 formatos)
scripts/        generador del PDF de la base de conocimiento
src/            ingesta, cadena RAG y API
static/         chat UI (HTML + JS vanilla)
tests/          tests unitarios (sin llamadas a APIs externas)
vectorstore/    índice FAISS generado
```
```

- [ ] **Step 2: Verificación final completa**

Run: `.venv/bin/pytest -v` y `curl -s https://<URL>/health`
Expected: todos los tests PASS; servicio en línea.

- [ ] **Step 3: Commit y push a GitHub**

```bash
git add README.md
git commit -m "docs: README con arquitectura, ejemplos y deploy"
gh repo create alura-agente --public --source . --push
```
(Si `gh` no está disponible, el usuario crea el repo en github.com y hacemos `git remote add origin ... && git push -u origin main`.)

---

## Self-Review

- **Cobertura del spec:** 5 formatos ✓ (T2-T3), chunking 1000/200 ✓ (T4), FAISS persistido ✓ (T4/T7), Gemini + embeddings ✓ (T5), prompt anti-alucinación con frase exacta ✓ (T5), fuentes con página ✓ (T5), FastAPI /ask+/health+UI ✓ (T6), errores 400/502/arranque ✓ (T6), tests sin APIs externas ✓ (T3-T6), Docker ✓ (T8), Cloud Run + justificación OCI ✓ (T9-T10), README completo con evidencia ✓ (T10), commits incrementales ✓ (cada task).
- **Placeholders:** los `<URL>` y `<respuesta real>` del README son datos que solo existen tras el deploy; las tasks 9-10 indican explícitamente cuándo rellenarlos.
- **Consistencia de tipos:** `answer_fn(question: str) -> {"answer", "sources"}` es el contrato usado en T5 (produce), T6 (consume) y tests; `load_documents/split_documents/build_vectorstore` coherentes entre T3, T4 y T7.
