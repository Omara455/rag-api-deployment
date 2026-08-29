from langchain_text_splitters import RecursiveCharacterTextSplitter
from load_document import load_pdf


def split_into_chunks(documents, chunk_size=1000, chunk_overlap=200):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )
    chunks = splitter.split_documents(documents)
    return chunks


if __name__ == "__main__":
    docs = load_pdf("data/tawreed.pdf")
    chunks = split_into_chunks(docs)

    print(f"Total chunks created: {len(chunks)}")
    print(f"\n--- First chunk ---")
    print(chunks[0].page_content)
    print(f"\n--- First chunk metadata ---")
    print(chunks[0].metadata)
    print(f"\n--- Second chunk ---")
    print(chunks[1].page_content)
    print(f"\n--- Second chunk metadata ---")
    print(chunks[1].metadata)
    print(f"\nLength of chunk 1: {len(chunks[0].page_content)} chars")
    print(f"Length of chunk 2: {len(chunks[1].page_content)} chars")