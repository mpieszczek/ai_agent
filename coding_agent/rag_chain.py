from langchain_openai import ChatOpenAI
from langchain_openai import OpenAIEmbeddings
from langchain.vectorstores import FAISS
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain

from prompts import CODING_PROMPT

VECTORSTORE_PATH = "./vectorstore"

def build_chain():
    llm = ChatOpenAI(
        model="gpt-4.1",
        temperature=0
    )

    embeddings = OpenAIEmbeddings()
    vectorstore = FAISS.load_local(
        VECTORSTORE_PATH,
        embeddings,
        allow_dangerous_deserialization=True
    )

    retriever = vectorstore.as_retriever(
        search_kwargs={"k": 6}
    )

    doc_chain = create_stuff_documents_chain(
        llm,
        CODING_PROMPT
    )

    rag_chain = create_retrieval_chain(
        retriever,
        doc_chain
    )

    return rag_chain
