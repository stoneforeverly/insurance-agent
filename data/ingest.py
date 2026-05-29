import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from config import get_embeddings, CHROMA_PATH

DOCS_PATH = os.path.join(os.path.dirname(__file__), "docs")


def ingest():
    loader = DirectoryLoader(
        DOCS_PATH,
        glob="*.txt",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
    )
    documents = loader.load()

    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.split_documents(documents)

    print(f"加载 {len(documents)} 个文档，分割为 {len(chunks)} 个块")

    Chroma.from_documents(
        documents=chunks,
        embedding=get_embeddings(),
        persist_directory=CHROMA_PATH,
    )
    print(f"向量化完成，已存储至 {CHROMA_PATH}")


if __name__ == "__main__":
    ingest()
