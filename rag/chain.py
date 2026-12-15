from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma

load_dotenv()

EMBED_MODEL = "models/gemini-embedding-001"
LLM_MODEL = "gemini-3.5-flash-lite"

PROMPT = """You are a research assistant. Answer the question using ONLY the context below.
Cite sources inline like [1], [2] using the numbers given for each context chunk.
If the context does not contain the answer, reply exactly: "I could not find this in the documents."

Context:
{context}

Question: {question}

Answer:"""


def get_db():
    embeddings = GoogleGenerativeAIEmbeddings(model=EMBED_MODEL)
    return Chroma(persist_directory="chroma_db", embedding_function=embeddings)


def answer(question, k=4):
    db = get_db()
    docs = db.similarity_search(question, k=k)

    context = "\n\n".join(
        f"[{i + 1}] ({d.metadata['source']}, page {d.metadata['page']})\n{d.page_content}"
        for i, d in enumerate(docs)
    )

    llm = ChatGoogleGenerativeAI(model=LLM_MODEL, temperature=0)
    response = llm.invoke(PROMPT.format(context=context, question=question))

    text = response.content
    if isinstance(text, list):  # some versions return a list of parts
        text = "".join(p if isinstance(p, str) else p.get("text", "") for p in text)

        sources = [
        {"n": i + 1, "file": d.metadata["source"], "page": d.metadata["page"],
         "snippet": d.page_content[:200], "text": d.page_content}
        for i, d in enumerate(docs)
    ]
    return {"answer": text, "sources": sources}