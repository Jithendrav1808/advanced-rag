import json
import sys
import time
from pathlib import Path

from rag.chain import answer

LABEL = sys.argv[1] if len(sys.argv) > 1 else "baseline"
MODE = sys.argv[2] if len(sys.argv) > 2 else "vector"
QUESTIONS = json.loads(Path("eval/questions.json").read_text(encoding="utf-8"))
REFUSAL = "could not find"


def ask_with_retry(question):
    for _ in range(5):
        try:
            return answer(question, mode=MODE)
        except Exception as e:
            if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e):
                print("  rate limit, waiting 60 s...")
                time.sleep(60)
            else:
                raise
    raise RuntimeError("too many rate-limit failures")


results = []
for q in QUESTIONS:
    print(f"[{q['id']}/{len(QUESTIONS)}] {q['question']}")
    out = ask_with_retry(q["question"])
    text = out["answer"]
    retrieved = {s["file"] for s in out["sources"]}
    refused = REFUSAL in text.lower()

    row = {"id": q["id"], "type": q["type"], "question": q["question"],
           "answer": text, "retrieved_files": sorted(retrieved), "refused": refused}

    if q["type"] == "unanswerable":
        row["refusal_correct"] = refused
    else:
        needed = set(q["expected_sources"])
        row["retrieval_hit"] = needed.issubset(retrieved)

        context = " ".join(s["text"] for s in out["sources"]).lower()
        row["evidence_hit"] = all(k.lower() in context for k in q["keywords"])

        found = [k for k in q["keywords"] if k.lower() in text.lower()]
        row["answer_score"] = 0.0 if refused else len(found) / len(q["keywords"])
        row["missing_keywords"] = [k for k in q["keywords"] if k not in found]
    results.append(row)
    time.sleep(5)

ans = [r for r in results if r["type"] != "unanswerable"]
unans = [r for r in results if r["type"] == "unanswerable"]

summary = {
    "label": LABEL,
    "retrieval_hit_rate": sum(r["retrieval_hit"] for r in ans) / len(ans),
    "evidence_hit_rate": sum(r["evidence_hit"] for r in ans) / len(ans),
    "answer_accuracy": sum(r["answer_score"] for r in ans) / len(ans),
    "false_refusal_rate": sum(r["refused"] for r in ans) / len(ans),
    "refusal_accuracy": sum(r["refusal_correct"] for r in unans) / len(unans),
}

Path(f"eval/results_{LABEL}.json").write_text(
    json.dumps({"summary": summary, "results": results}, indent=2), encoding="utf-8")

print("\n=== SUMMARY:", LABEL, "===")
for k, v in summary.items():
    if k != "label":
        print(f"{k:22s} {v:.0%}")

print("\nQuestions to look at:")
for r in ans:
    if not r["retrieval_hit"] or not r["evidence_hit"] or r["answer_score"] < 1:
        print(f"  #{r['id']}: files={r['retrieval_hit']} evidence={r['evidence_hit']} "
              f"score={r['answer_score']:.1f} missing={r['missing_keywords']}")