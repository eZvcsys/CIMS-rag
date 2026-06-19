import os

import streamlit as st

from config import UPLOAD_PATH

from rag.ingest import ingest_document


st.title("Admin Upload")

os.makedirs(
    UPLOAD_PATH,
    exist_ok=True
)

uploaded = st.file_uploader(
    "Upload Document",
    type=["pdf", "txt"]
)

if uploaded:

    filepath = os.path.join(
        UPLOAD_PATH,
        uploaded.name
    )

    with open(filepath, "wb") as f:
        f.write(uploaded.getbuffer())

    chunks = ingest_document(filepath)

    st.success(
        f"Indexed {chunks} chunks"
    )