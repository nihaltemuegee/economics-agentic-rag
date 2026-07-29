from src.rag.retriever import SimpleMarkdownRetriever


def test_retriever_finds_relevant_chunk():
    retriever = SimpleMarkdownRetriever("data/economic_docs")
    results = retriever.invoke("What is inflation and how is it measured?")

    assert results, "Expected at least one retrieved chunk."
    assert any("inflation" in doc.page_content.lower() for doc in results)


def test_retriever_falls_back_when_no_terms_match():
    retriever = SimpleMarkdownRetriever("data/economic_docs")
    results = retriever.invoke("qwertyuiop asdfghjkl")

    assert results, "Expected a fallback list of documents even with no keyword overlap."
