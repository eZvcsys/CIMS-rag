import streamlit as st

from rag.chain import build_chain


st.set_page_config(
    page_title="College Assistant",
    layout="wide"
)

st.title("🎓 College RAG Assistant")

if "chain" not in st.session_state:
    st.session_state.chain = build_chain()

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:

    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

query = st.chat_input(
    "Ask about curriculum, notices, events..."
)

if query:

    st.session_state.messages.append(
        {
            "role": "user",
            "content": query
        }
    )

    with st.chat_message("user"):
        st.markdown(query)

    answer = (
        st.session_state.chain
        .invoke(query)
    )

    with st.chat_message("assistant"):
        st.markdown(answer)

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer
        }
    )