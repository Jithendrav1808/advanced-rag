PS C:\Users\jithu10\OneDrive\Desktop\advanced-rag\rag-system> Get-Content ask.py, rag\ingest.py
from rag.chain import answer

question = input("Ask a question: ")
result = answer(question)

print("\nANSWER:\n", result["answer"])

if "could not find" not in result["answer"].lower():
    print("\nSOURCES:")
    for s in result["sources"]:
        print(f"[{s['n']}] {s['file']} (page {s['page']})")
import time
from pathlib import Path
from dotenv import load_dotenv
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma

load_dotenv()

DATA_DIR = Path("data")
CHROMA_DIR = "chroma_db"
EMBED_MODEL = "models/gemini-embedding-001"


def load_pdfs():
    docs = []
    for pdf in sorted(DATA_DIR.glob("*.pdf")):
        pages = PyMuPDFLoader(str(pdf)).load()
        for p in pages:
            p.metadata["source"] = pdf.name
            p.metadata["page"] = p.metadata.get("page", 0) + 1  # 1-indexed
        docs.extend(pages)
        print(f"Loaded {pdf.name}: {len(pages)} pages")
    return docs


def chunk(docs):
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    chunks = splitter.split_documents(docs)
    print(f"Created {len(chunks)} chunks")
    return chunks


def build_index(chunks, batch_size=20, pause=15):
    embeddings = GoogleGenerativeAIEmbeddings(model=EMBED_MODEL)
    db = Chroma(persist_directory=CHROMA_DIR, embedding_function=embeddings)

    # Fixed IDs make the run resumable: already-stored chunks are skipped
    ids = [f"chunk-{i}" for i in range(len(chunks))]
    existing = set(db.get()["ids"])
    todo = [(ids[i], chunks[i]) for i in range(len(chunks)) if ids[i] not in existing]
    print(f"{len(existing)} already indexed, {len(todo)} to go")

    for start in range(0, len(todo), batch_size):
        batch = todo[start:start + batch_size]
        batch_ids = [b[0] for b in batch]
        batch_docs = [b[1] for b in batch]
        for attempt in range(5):
            try:
                db.add_documents(batch_docs, ids=batch_ids)
                break
            except Exception as e:
                if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e):
                    print("Rate limit hit, waiting 60 seconds...")
                    time.sleep(60)
                else:
                    raise
        else:
            raise RuntimeError("Too many rate-limit failures. Re-run the script later; it will resume.")
        print(f"Indexed {len(existing) + start + len(batch)}/{len(chunks)}")
        time.sleep(pause)  # 20 chunks per 15 s is about 80 per minute
    return db


if __name__ == "__main__":
    docs = load_pdfs()
    chunks = chunk(docs)
    build_index(chunks)
    print("Done.")
PS C:\Users\jithu10\OneDrive\Desktop\advanced-rag\rag-system> Get-Content requirements.txt
langchain
langchain-community
langchain-text-splitters
langchain-google-genai
langchain-chroma
chromadb
pymupdf
python-dotenv
sentence-transformers
PS C:\Users\jithu10\OneDrive\Desktop\advanced-rag\rag-system> 