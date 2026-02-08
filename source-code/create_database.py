import os
import shutil
import nltk
from langchain_community.document_loaders import DirectoryLoader
from langchain.schema import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import OllamaEmbeddings
from dotenv import load_dotenv

load_dotenv()


# Required once
nltk.download("punkt")

CHROMA_PATH = "chroma"


url = os.getenv("URL")

# -------------------------------
# Load documents
# -------------------------------
def load_documents():
    loader = DirectoryLoader("data/books")
    documents = loader.load()
    return documents


# -------------------------------
# Split documents into chunks
# -------------------------------
def split_document(documents: list[Document]):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=120,
        length_function=len,
        add_start_index=True,
    )

    chunks = text_splitter.split_documents(documents)
    print(f"Loaded {len(documents)} documents → {len(chunks)} chunks")
    return chunks


# -------------------------------
# Save to Chroma using LOCAL embeddings
# -------------------------------
def save_to_chroma(chunks: list[Document], chroma_path: str = CHROMA_PATH):
    if os.path.exists(chroma_path):
        shutil.rmtree(chroma_path)

    # LOCAL OLLAMA EMBEDDINGS
    embedding = OllamaEmbeddings(
        model="nomic-embed-text",
        base_url=url
    )

    db = Chroma.from_documents(
        documents=chunks,
        embedding=embedding,
        persist_directory=chroma_path,
    )

    db.persist()
    print(f"Saved {len(chunks)} chunks to '{chroma_path}'")


# -------------------------------
# Optional sanity test
# -------------------------------
def test_embedding():
    embedding = OllamaEmbeddings(
        model="nomic-embed-text",
        base_url="http://localhost:11434"
    )
    vec = embedding.embed_query("hello world")
    print(f"Embedding vector size: {len(vec)}")
