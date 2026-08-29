# LangChain RAG Rebuild

A rebuild of an existing RAG-based study assistant using LangChain's core retrieval toolkit — document loaders, text splitters, vector store integration, LCEL chains, and manually-managed conversation memory — in place of the original hand-built pipeline.

See [`ARCHITECTURE.md`](./ARCHITECTURE.md) for detailed design decisions, including a real, recurring bug found and permanently fixed during development.

## The Question

Given an existing, working RAG pipeline built with direct library calls (raw `sentence-transformers`, raw Chroma client), what does rebuilding it with LangChain's standardized components actually change — in code volume, clarity, and new failure modes?

## What it does

Given a PDF document, the system:

1. **Loads** the document (`PyPDFLoader`)
2. **Splits** it into overlapping chunks (`RecursiveCharacterTextSplitter`)
3. **Embeds and stores** the chunks in a persistent Chroma vector store (`HuggingFaceEmbeddings` + `Chroma`)
4. **Retrieves** the most relevant chunks for a given question (`.as_retriever()`)
5. **Generates** an answer using Claude, grounded only in the retrieved context (LCEL chain: retrieve → format → prompt → generate → parse)
6. **Remembers** prior turns in the conversation, so follow-up questions ("Who is it targeting?") are correctly understood in context, without repeating the subject

## Architecture

```
langchain-rag-rebuild/
├── src/
│   ├── load_document.py       # PyPDFLoader
│   ├── split_document.py      # RecursiveCharacterTextSplitter
│   ├── build_vectorstore.py   # HuggingFaceEmbeddings + Chroma, with a fix for a real reload bug
│   └── rag_chain.py           # LCEL chain: retrieval, prompt templating, generation, conversation memory
├── data/                      # PDF and vector store (gitignored)
├── README.md
└── ARCHITECTURE.md
```

## Key findings

- **LangChain reduced the core RAG pipeline from an estimated ~85–125 lines (the original hand-built version) to roughly 72–82 lines** — a real but modest reduction, not dramatic. The larger value was less manual plumbing (no hand-written embedding loops or Chroma client management), not primarily fewer lines.
- **A real, recurring, and genuinely common bug was found: `Chroma.from_documents()` does not overwrite an existing `persist_directory` — it adds to it.** Re-running the pipeline against an already-populated vector store silently created duplicate entries, which corrupted retrieval (the same title-page chunk was returned three times for an unrelated query, while the correct content was never retrieved). This is a documented, common gotcha in the Chroma/LangChain ecosystem, not specific to this setup. Fixed by checking whether the persist directory already contains data and loading the existing store instead of rebuilding when it does.
- **LangChain's advantage is not universal — it is real and clear for well-trodden paths** (document loading, standard text splitting, vector store wrapping) **and can introduce real friction elsewhere** (as seen with the web-search tool integration in a separate project). This project's evidence is consistent with that: the core RAG mechanism benefited genuinely from LangChain's components, while the persistence-related bug was a direct consequence of relying on a library default rather than something a fully manual implementation would necessarily have avoided — but also would not have introduced in quite the same way.
- **Conversation memory in current LangChain (LCEL) is not handled by a built-in memory object** — the legacy memory classes are being phased out. The current, correct pattern is manually tracking a list of (question, answer) pairs and formatting them into the prompt on each call, which is what this project does.

## Setup

Requires a `.env` file with `ANTHROPIC_API_KEY`.

```bash
pip install -r requirements.txt
```

Run: `src/rag_chain.py`
