from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma

load_dotenv()

embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
db = Chroma(persist_directory="chroma_db", embedding_function=embeddings)

query = input("Ask something about your PDFs: ")
for doc in db.similarity_search(query, k=3):
    print(f"\n--- {doc.metadata['source']} (page {doc.metadata['page']}) ---")
    print(doc.page_content[:300])