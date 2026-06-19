from pathlib import Path

from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader
)

from langchain_text_splitters import (
    RecursiveCharacterTextSplitter
)

from config import (
    CHUNK_SIZE,
    CHUNK_OVERLAP
)

from rag.vectorstore import get_vectorstore


def load_document(file_path):

    suffix = Path(file_path).suffix.lower()

    if suffix == ".pdf":
        loader = PyPDFLoader(file_path)

    elif suffix == ".txt":
        loader = TextLoader(file_path)

    else:
        raise ValueError(
            f"Unsupported file type: {suffix}"
        )

    return loader.load()


def ingest_document(file_path):
    #Load data
    docs = load_document(file_path)

    #Split content
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
    )

    chunks = splitter.split_documents(docs)

    for chunk in chunks:
        chunk.metadata["source"] = Path(file_path).name

    db = get_vectorstore()

    #Embed & store document data
    db.add_documents(chunks)

    return len(chunks)