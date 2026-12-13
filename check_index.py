from pathlib import Path
import chromadb
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

docs = []
for pdf in sorted(Path("data").glob("*.pdf")):
    docs.extend(PyMuPDFLoader(str(pdf)).load())
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
expected = len(splitter.split_documents(docs))

client = chromadb.PersistentClient(path="chroma_db")
names = [c if isinstance(c, str) else c.name for c in client.list_collections()]
for n in names:
    print("Stored chunks:", client.get_collection(n).count())
print("Expected chunks:", expected)