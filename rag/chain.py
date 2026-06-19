from langchain_ollama import ChatOllama

from langchain_core.prompts import (
    ChatPromptTemplate
)

from langchain_core.runnables import (
    RunnablePassthrough
)

from langchain_core.output_parsers import (
    StrOutputParser
)

from config import (
    OLLAMA_LLM,
    TOP_K
)

from rag.vectorstore import get_vectorstore


PROMPT = """
You are a College Information Assistant.

Answer only using the retrieved context.

If answer is unavailable say:

"I couldn't find that information in the college knowledge base."

Context:
{context}

Question:
{question}

Answer:
"""


def format_docs(docs):

    return "\n\n".join(
        doc.page_content
        for doc in docs
    )


def build_chain():

    db = get_vectorstore()

    retriever = db.as_retriever(
        search_kwargs={"k": TOP_K}
    )

    llm = ChatOllama(
        model=OLLAMA_LLM,
        temperature=0
    )

    prompt = ChatPromptTemplate.from_template(
        PROMPT
    )

    chain = (
        {
            "context": retriever | format_docs,
            "question": RunnablePassthrough()
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    return chain