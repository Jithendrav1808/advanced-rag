import streamlit as st
from rag.chain import answer

st.title("Advanced RAG: Research Paper Q&A")
st.caption("Ask a question about the 10 AI research papers.")

question = st.text_input("Your question")

if question:
    with st.spinner("Searching the papers..."):
        result = answer(question)
    st.write(result["answer"])
    if "could not find" not in result["answer"].lower():
        st.subheader("Sources")
        for s in result["sources"]:
            st.write(f"[{s['n']}] {s['file']} (page {s['page']})")
            