from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings

from config import (
    EMBED_MODEL,
    CHROMA_PATH
)

def get_vectorstore():

    embeddings = OllamaEmbeddings(
        model=EMBED_MODEL
    )

    db = Chroma(
        persist_directory=CHROMA_PATH,
        embedding_function=embeddings
    )

    return db
