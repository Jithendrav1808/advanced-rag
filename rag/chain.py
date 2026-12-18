from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

from rag.retrievers import hybrid_search, vector_search

load_dotenv()

LLM_MODEL = "gemini-3.5-flash-lite"

PROMPT = """You are a research assistant. Answer the question using ONLY the context below.
Cite sources inline like [1], [2] using the numbers given for each context chunk.
If the context does not contain the answer, reply exactly: "I could not find this in the documents."

Context:
{context}

Question: {question}

Answer:"""


def answer(question, k=4, mode="vector"):
    docs = hybrid_search(question, k=k) if mode == "hybrid" else vector_search(question, k=k)

    context = "\n\n".join(
        f"[{i + 1}] ({d.metadata['source']}, page {d.metadata['page']})\n{d.page_content}"
        for i, d in enumerate(docs)
    )

    llm = ChatGoogleGenerativeAI(model=LLM_MODEL, temperature=0)
    response = llm.invoke(PROMPT.format(context=context, question=question))

    text = response.content
    if isinstance(text, list):
        text = "".join(p if isinstance(p, str) else p.get("text", "") for p in text)

    sources = [
        {"n": i + 1, "file": d.metadata["source"], "page": d.metadata["page"],
         "snippet": d.page_content[:200], "text": d.page_content}
        for i, d in enumerate(docs)
    ]
    return {"answer": text, "sources": sources}