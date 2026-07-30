from src.rag.chunking import TARGET_MAX_CHARS, load_and_chunk_documents


def _write(tmp_path, filename: str, content: str):
    (tmp_path / filename).write_text(content, encoding="utf-8")


def test_returns_expected_shape(tmp_path):
    _write(
        tmp_path,
        "sample.md",
        "# Sample Doc\n\nIntro paragraph.\n\n## First Section\n\nSome content here.\n",
    )

    chunks = load_and_chunk_documents(str(tmp_path))

    assert len(chunks) == 2
    for chunk in chunks:
        assert set(chunk.keys()) == {"id", "text", "metadata"}
        assert isinstance(chunk["id"], str) and chunk["id"]
        assert isinstance(chunk["text"], str) and chunk["text"]
        assert set(chunk["metadata"].keys()) == {"source", "chunk_id", "title"}


def test_source_and_chunk_id_are_correct(tmp_path):
    _write(tmp_path, "sample.md", "# Sample Doc\n\nIntro.\n\n## Section One\n\nBody one.\n")

    chunks = load_and_chunk_documents(str(tmp_path))

    assert [c["metadata"]["source"] for c in chunks] == ["sample.md", "sample.md"]
    assert [c["metadata"]["chunk_id"] for c in chunks] == [0, 1]
    assert [c["id"] for c in chunks] == ["sample.md::0", "sample.md::1"]


def test_chunk_id_restarts_at_zero_per_file(tmp_path):
    _write(tmp_path, "a.md", "# A\n\nIntro A.\n\n## Section\n\nBody A.\n")
    _write(tmp_path, "b.md", "# B\n\nIntro B.\n\n## Section\n\nBody B.\n")

    chunks = load_and_chunk_documents(str(tmp_path))

    a_chunks = [c for c in chunks if c["metadata"]["source"] == "a.md"]
    b_chunks = [c for c in chunks if c["metadata"]["source"] == "b.md"]
    assert [c["metadata"]["chunk_id"] for c in a_chunks] == [0, 1]
    assert [c["metadata"]["chunk_id"] for c in b_chunks] == [0, 1]


def test_section_heading_used_as_title(tmp_path):
    _write(
        tmp_path,
        "sample.md",
        "# Document Title\n\nIntro paragraph.\n\n## A Specific Section\n\nContent about that section.\n",
    )

    chunks = load_and_chunk_documents(str(tmp_path))

    intro_chunk = next(c for c in chunks if "Intro paragraph" in c["text"])
    section_chunk = next(c for c in chunks if "Content about that section" in c["text"])

    assert intro_chunk["metadata"]["title"] == "Document Title"
    assert section_chunk["metadata"]["title"] == "A Specific Section"


def test_title_is_none_when_document_has_no_h1_or_h2(tmp_path):
    _write(tmp_path, "sample.md", "Just a plain paragraph with no headings at all.\n")

    chunks = load_and_chunk_documents(str(tmp_path))

    assert len(chunks) == 1
    assert chunks[0]["metadata"]["title"] is None


def test_short_section_is_not_padded_or_merged(tmp_path):
    short_body = "A short section under the target size."
    _write(
        tmp_path,
        "sample.md",
        f"# Doc\n\n## Section One\n\n{short_body}\n\n## Section Two\n\nAnother short one.\n",
    )

    chunks = load_and_chunk_documents(str(tmp_path))

    # Two short sections stay as two separate chunks, not merged into one.
    assert len(chunks) == 2
    assert chunks[0]["text"] == short_body
    assert len(chunks[0]["text"]) < 500


def test_long_section_is_split_into_multiple_chunks_within_target(tmp_path):
    # Six paragraphs of ~150 chars each (~900 total) — over TARGET_MAX_CHARS,
    # so this section must be split into more than one chunk.
    paragraph = "Economic growth depends on productivity, labor supply, and capital investment. " * 2
    paragraph = paragraph.strip()
    long_section = "\n\n".join([paragraph] * 6)
    _write(tmp_path, "sample.md", f"# Doc\n\n## Long Section\n\n{long_section}\n")

    chunks = load_and_chunk_documents(str(tmp_path))

    assert len(chunks) > 1
    for chunk in chunks:
        assert len(chunk["text"]) <= TARGET_MAX_CHARS
        assert chunk["metadata"]["title"] == "Long Section"
    # No content lost: the sentence (doubled per paragraph, 6 paragraphs) shows
    # up 12 times total, somewhere across the chunks.
    combined = " ".join(c["text"] for c in chunks)
    assert combined.count("Economic growth depends") == 12


def test_single_oversized_paragraph_is_split_by_sentence(tmp_path):
    sentence = "Prices tend to rise when demand outpaces supply in a given market."
    huge_paragraph = " ".join([sentence] * 15)  # one paragraph, no blank lines, way over target
    assert len(huge_paragraph) > TARGET_MAX_CHARS
    _write(tmp_path, "sample.md", f"# Doc\n\n## Section\n\n{huge_paragraph}\n")

    chunks = load_and_chunk_documents(str(tmp_path))

    assert len(chunks) > 1
    for chunk in chunks:
        assert len(chunk["text"]) <= TARGET_MAX_CHARS
        assert chunk["text"]  # never an empty chunk


def test_no_markdown_files_returns_empty_list(tmp_path):
    assert load_and_chunk_documents(str(tmp_path)) == []


def test_real_economic_docs_load_and_chunk_cleanly():
    chunks = load_and_chunk_documents("data/economic_docs")

    assert len(chunks) > 0
    sources = {c["metadata"]["source"] for c in chunks}
    assert "inflation.md" in sources
    assert "gdp_growth.md" in sources
    for chunk in chunks:
        assert chunk["text"].strip()
        assert len(chunk["text"]) <= TARGET_MAX_CHARS
        assert chunk["metadata"]["title"] is not None
