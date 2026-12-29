import os
from functools import lru_cache

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from pydantic import SecretStr

from services.document_processor import (
    chunk_docs,
    chunk_faq,
    load_txt,
    pdf_tables_to_docs,
    ###load_pdf
)

load_dotenv()


@lru_cache(maxsize=1)
def get_vectorstore(
    collection_name="access-bank-loans",
    pdir: str = "./.chromadb",
    embedding: OpenAIEmbeddings | None = None,
):
    embedding = embedding or OpenAIEmbeddings(
        model="Qwen/Qwen3-Embedding-0.6B",
        api_key=SecretStr(os.getenv("API_KEY", "")),
        base_url="https://qwen-embed.publicaai.com/v1",
        check_embedding_ctx_length=False,
    )

    guide = chunk_docs(
        load_txt("loan_guide.txt"), source="Guide", citation=lambda p: f"[G{p}]"
    )
    # faq = chunk_docs(
    #     load_pdf("Salary-Advance-FAQs.pdf"),
    #     source="FAQ",
    #     citation=lambda p: f"[FAQ p. {p}]",
    # )
    faq = chunk_faq("Salary-Advance-FAQs.pdf", source="FAQ")
    
    tables = pdf_tables_to_docs(
        "Salary-Advance-FAQs.pdf",
        cols=["Loan Type", "Available to", "Loan Amount", "Repayment Plan", "Pricing"],
        ffill_cols=["Loan Type"],
        title="A Table of Eight (8) Digital Loan Options for Salary Earners",
        source="FAQ",
        citation=lambda p: f"[FAQ p. {p}]",
    )

    all_docs = [*guide.documents, *faq.documents, *tables.documents]
    all_ids = [*guide.ids, *faq.ids, *tables.ids]

    chroma = Chroma(
        collection_name=collection_name,
        persist_directory=pdir,
        embedding_function=embedding,
    )

    chroma.add_documents(documents=all_docs, ids=all_ids)

    return chroma
