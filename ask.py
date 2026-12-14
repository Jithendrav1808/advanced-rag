from rag.chain import answer

question = input("Ask a question: ")
result = answer(question)

print("\nANSWER:\n", result["answer"])

if "could not find" not in result["answer"].lower():
    print("\nSOURCES:")
    for s in result["sources"]:
        print(f"[{s['n']}] {s['file']} (page {s['page']})")