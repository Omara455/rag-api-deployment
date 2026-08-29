from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
from load_document import load_pdf
from split_document import split_into_chunks
from build_vectorstore import build_vectorstore

load_dotenv()

PROMPT_TEMPLATE = """Answer the question based only on the following context and the conversation history. If the context doesn't contain enough information, say so honestly.

Context:
{context}

Conversation history:
{chat_history}

Question: {question}"""


def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


def format_history(history):
    if not history:
        return "No previous conversation."
    return "\n".join(f"Q: {q}\nA: {a}" for q, a in history)


def build_rag_chain(vectorstore):
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    llm = ChatAnthropic(model="claude-sonnet-4-6")
    prompt = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)

    chain = (
        {
            "context": (lambda x: x["question"]) | retriever | format_docs,
            "question": lambda x: x["question"],
            "chat_history": lambda x: format_history(x["history"])
        }
        | prompt
        | llm
        | StrOutputParser()
    )
    return chain


if __name__ == "__main__":
    docs = load_pdf("data/tawreed.pdf")
    chunks = split_into_chunks(docs)
    vectorstore = build_vectorstore(chunks)
    chain = build_rag_chain(vectorstore)

    history = []

    q1 = "What is the problem this product solves?"
    a1 = chain.invoke({"question": q1, "history": history})
    print(f"Q: {q1}\nA: {a1}\n")
    history.append((q1, a1))

    q2 = "Who is it targeting?"
    a2 = chain.invoke({"question": q2, "history": history})
    print(f"Q: {q2}\nA: {a2}")
    history.append((q2, a2))