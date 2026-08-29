from langchain_community.document_loaders import PyPDFLoader


def load_pdf(filepath):
    loader = PyPDFLoader(filepath)
    documents = loader.load()
    return documents


if __name__ == "__main__":
    docs = load_pdf("data/tawreed.pdf")

    print(f"Total pages loaded: {len(docs)}")
    print(f"\n--- First page metadata ---")
    print(docs[0].metadata)
    print(f"\n--- First page content (first 500 chars) ---")
    print(docs[0].page_content[:500])