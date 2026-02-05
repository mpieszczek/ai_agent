from langchain.document_loaders import DirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain.vectorstores import FAISS
import os

REPO_PATH = "./repo"
VECTORSTORE_PATH = "./vectorstore"

def ingest():
    loader = DirectoryLoader(
        REPO_PATH,
        glob="**/*.py"  # na start tylko Python
    )
    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    chunks = splitter.split_documents(docs)

    embeddings = OpenAIEmbeddings()
    vectorstore = FAISS.from_documents(chunks, embeddings)

    vectorstore.save_local(VECTORSTORE_PATH)

if __name__ == "__main__":
    ingest()
