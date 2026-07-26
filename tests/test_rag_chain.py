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
