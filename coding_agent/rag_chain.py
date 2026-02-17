from langchain_openai import ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_community.chat_models import ChatOllama

from prompts import CODING_PROMPT

VECTORSTORE_PATH = "./coding_agent/vectorstore"

def build_chain():

    llm = ChatOllama(
        model="gpt-oss:20b",
        base_url="http://localhost:11434"
    )

    embeddings = HuggingFaceEmbeddings(
        model_name="BAAI/bge-large-en-v1.5"
    )

    vectorstore = FAISS.load_local(
        VECTORSTORE_PATH,
        embeddings,
        allow_dangerous_deserialization=True
    )

    retriever = vectorstore.as_retriever(search_kwargs={"k": 6})

    doc_chain = create_stuff_documents_chain(llm, CODING_PROMPT)

    return create_retrieval_chain(retriever, doc_chain)
