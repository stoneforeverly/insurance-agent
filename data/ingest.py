import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_postgres import PGVector
from config import get_embeddings, DATABASE_URL, VECTOR_COLLECTION

DOCS_PATH = os.path.join(os.path.dirname(__file__), "docs")


def ingest(database_url: str = None):
    loader = DirectoryLoader(
        DOCS_PATH,
        glob="*.txt",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
    )
    documents = loader.load()

    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
    chunks = splitter.split_documents(documents)
    print(f"加载 {len(documents)} 个文档，分割为 {len(chunks)} 个块")

    url = database_url or DATABASE_URL
    PGVector.from_documents(
        documents=chunks,
        embedding=get_embeddings(),
        collection_name=VECTOR_COLLECTION,
        connection=url,
        use_jsonb=True,
        pre_delete_collection=True,
    )
    print(f"向量化完成，已存储至 PostgreSQL pgvector（collection: {VECTOR_COLLECTION}）")


if __name__ == "__main__":
    ingest()
