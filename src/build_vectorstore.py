from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
import os
from load_document import load_pdf
from split_document import split_into_chunks


def build_vectorstore(chunks, persist_directory="data/vector_store"):
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

    if os.path.exists(persist_directory) and os.listdir(persist_directory):
        print("Loading existing vector store...")
        vectorstore = Chroma(
            persist_directory=persist_directory,
            embedding_function=embeddings
        )
    else:
        print("Building new vector store...")
        vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            persist_directory=persist_directory
        )
    return vectorstore


if __name__ == "__main__":
    docs = load_pdf("data/tawreed.pdf")
    chunks = split_into_chunks(docs)

    print("Building vector store (this may take a moment)...")
    vectorstore = build_vectorstore(chunks)

    print(f"Vector store ready.")

    results = vectorstore.similarity_search("What is the problem this product solves?", k=3)

    print("\n--- Top 3 most relevant chunks for the test query ---")
    for i, doc in enumerate(results, 1):
        print(f"\n[{i}] {doc.page_content[:200]}")