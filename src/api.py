import sys
import os
sys.path.append(os.path.dirname(__file__))

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from load_document import load_pdf
from split_document import split_into_chunks
from build_vectorstore import build_vectorstore
from rag_chain import build_rag_chain
app = FastAPI(title="RAG Study Assistant API")

chain = None
history = []


class QuestionRequest(BaseModel):
    question: str


class AnswerResponse(BaseModel):
    question: str
    answer: str


@app.on_event("startup")
def startup_event():
    global chain
    print("Loading RAG pipeline...")
    docs = load_pdf("data/tawreed.pdf")
    chunks = split_into_chunks(docs)
    vectorstore = build_vectorstore(chunks)
    chain = build_rag_chain(vectorstore)
    print("RAG pipeline ready.")


@app.get("/health")
def health_check():
    return {"status": "ok", "ready": chain is not None}


@app.post("/ask", response_model=AnswerResponse)
def ask_question(request: QuestionRequest):
    if not request.question or not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    if chain is None:
        raise HTTPException(status_code=503, detail="RAG pipeline not ready yet.")

    answer = chain.invoke({"question": request.question, "history": history})
    history.append((request.question, answer))

    return AnswerResponse(question=request.question, answer=answer)