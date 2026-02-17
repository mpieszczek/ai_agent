from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

REPO_PATH = "./coding_agent/repo"
VECTORSTORE_PATH = "./coding_agent/vectorstore"

def ingest():
    loader = DirectoryLoader(
        REPO_PATH,
        glob="**/*.py",
        loader_cls=TextLoader
    )
    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    chunks = splitter.split_documents(docs)
    print(f"Loaded docs: {len(docs)}")
    print(f"Chunks: {len(chunks)}")
    
    if not chunks:
        raise RuntimeError("No non-empty documents found. Repo contains only empty files?")

    embeddings = HuggingFaceEmbeddings(
        model_name="BAAI/bge-large-en-v1.5"
    )

    vectorstore = FAISS.from_documents(
        chunks,
        embeddings
    )

    vectorstore.save_local(VECTORSTORE_PATH)

if __name__ == "__main__":
    ingest()
