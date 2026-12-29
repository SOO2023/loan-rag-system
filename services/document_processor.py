import json
import re
from collections.abc import Callable, Generator
from pathlib import Path
from typing import Any

import pandas as pd
import pymupdf
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from schemas import ChunkResult

DOC_PATH = Path(__file__).resolve().parent.parent / "docs"
TABLE2DOCS_SEP = "\n\n<**>\n\n"
DEFAULT_SEPARATORS = ["\n\n", "\n", ". ", ".", " "]


def get_doc_id() -> Generator[str, None, None]:
    count = 1
    while True:
        yield f"DOC-{count:02d}"
        count += 1


id_gen = get_doc_id()


def load_txt(filename: str) -> list[Document]:
    fpath = DOC_PATH / filename
    loader = TextLoader(fpath, encoding="utf-8")
    return loader.load()


def load_pdf(filename: str) -> list[Document]:
    fpath = DOC_PATH / filename
    loader = PyPDFLoader(fpath)
    return loader.load()


def chunk_docs(
    docs: list[Document],
    chunk_size: int = 800,
    chunk_overlap: int = 200,
    separators: list[str] | None = None,
    source: str | None = None,
    citation: Callable[[Any], str] | None = None,
    update_content: Callable[[str], str] | None = None,
) -> ChunkResult:
    separators = separators or DEFAULT_SEPARATORS
    splitter = RecursiveCharacterTextSplitter(
        separators,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    updated_docs, ids = [], []
    for i, doc in enumerate(splitter.split_documents(docs)):
        page = int(doc.metadata.get("page", i)) + 1
        id = next(id_gen)

        if update_content:
            doc.page_content = update_content(doc.page_content)

        doc.metadata = {"id": id, "page": page}

        if source:
            doc.metadata.update({"source": source})
        if citation:
            doc.metadata.update({"citation": citation(page)})

        updated_docs.append(doc)
        ids.append(id)

    return ChunkResult(documents=updated_docs, ids=ids)

def _lines_outside_tables(filename: str) -> list[tuple[int, str]]:
    """Return (page number, line) pairs, skipping table text and web footers."""
    lines = []
    with pymupdf.open(DOC_PATH / filename) as pdf:
        for number, page in enumerate(pdf, start=1):
            tables = [pymupdf.Rect(t.bbox) for t in page.find_tables().tables]
            for block in page.get_text("dict")["blocks"]:
                for line in block.get("lines", []):
                    box = pymupdf.Rect(line["bbox"])
                    middle = (box.tl + box.br) / 2
                    text = "".join(span["text"] for span in line["spans"]).strip()
                    if not text or re.fullmatch(r"www\.\S+", text):
                        continue
                    if not any(middle in table for table in tables):
                        lines.append((number, text))
    return lines

def chunk_faq(filename: str, source: str = "FAQ") -> ChunkResult:
    """One chunk per numbered question (1, 2, 3...), even across pages.

    A PDF without numbered questions is split by size instead.
    """
    questions: list[list[tuple[int, str]]] = []
    for page, line in _lines_outside_tables(filename):
        # Only the next number starts a question, so lists inside answers stay put
        if re.match(rf"{len(questions) + 1}\.\s", line):
            questions.append([])
        if questions:
            questions[-1].append((page, line))

    if not questions:
        return chunk_docs(
            load_pdf(filename),
            source=source,
            citation=lambda p: f"[{source} p. {p}]",
        )

    documents, ids = [], []
    for question in questions:
        first, last = question[0][0], question[-1][0]
        pages = f"p. {first}" if first == last else f"pp. {first}-{last}"
        id = next(id_gen)
        documents.append(
            Document(
                page_content=" ".join(" ".join(line for _, line in question).split()),
                metadata={
                    "id": id,
                    "page": first,
                    "source": source,
                    "citation": f"[{source} {pages}]",
                },
            )
        )
        ids.append(id)

    return ChunkResult(documents=documents, ids=ids)

def _clean_cell(value: str) -> str:
    return " ".join(str(value).replace(r"\n", " ").split())


def pdf_tables_to_docs(
    fname: str,
    cols: list[str] | None = None,
    ffill_cols: list[str] | None = None,
    chunk_size: int = 800,
    chunk_overlap: int = 200,
    title: str = "",
    source: str | None = None,
    citation: Callable[[Any], str] | None = None,
) -> ChunkResult:
    fpath = DOC_PATH / fname
    documents: list[Document] = []

    with pymupdf.open(fpath) as pdf:
        for page_index in range(len(pdf)):
            page = pdf[page_index]
            for table in page.find_tables().tables:
                df = pd.DataFrame(table.extract())

                if cols is not None:
                    if df.shape[1] != len(cols):
                        continue
                    df.columns = cols

                if ffill_cols:
                    df[ffill_cols] = df[ffill_cols].ffill()

                df = df.map(_clean_cell)
                df = df[~df.eq(df.columns).all(axis=1)]

                # One document per table row
                for row in df.to_dict(orient="records"):
                    content = json.dumps(row, ensure_ascii=False)
                    doc_metadata = {"page": page_index}
                    documents.append(
                        Document(page_content=content, metadata=doc_metadata)
                    )

    return chunk_docs(
        documents,
        chunk_size,
        chunk_overlap,
        source=source,
        citation=citation,
        update_content=lambda content: f"{title}\n{content}",
    )
