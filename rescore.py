import json
import re


def norm(s):
    return re.sub(r"\s+", " ", s.lower().replace(",", ""))


qs = {q["id"]: q for q in json.load(open("eval/questions.json", encoding="utf-8"))}
for label in ("baseline_v4", "baseline_v4_run2", "hybrid_v1"):
    data = json.load(open(f"eval/results_{label}.json", encoding="utf-8"))
    scores, refused_ids, changed = [], [], []
    for r in data["results"]:
        if r["type"] == "unanswerable":
            continue
        kws = qs[r["id"]]["keywords"]
        if r["refused"]:
            s = 0.0
            refused_ids.append(r["id"])
        else:
            s = sum(norm(k) in norm(r["answer"]) for k in kws) / len(kws)
        if abs(s - r["answer_score"]) > 1e-9:
            changed.append(r["id"])
        scores.append(s)
    print(f"{label}: answer_accuracy {sum(scores) / len(scores):.1%} | "
          f"refused on answerable: {refused_ids} | score changed for: {changed}")
    