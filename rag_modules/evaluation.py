"""
MODULE 7: ACCURACY EVALUATION (eval_qa.json)
Option 3 is module ko chalata hai. Har question memory=None ke saath run hota hai
taaki pure Advanced RAG accuracy bina chat memory ke test ho sake.
"""

import json
import time

from .config import EVAL_FILE
from .helpers import normalize_text
from .retrieval import retrieve_and_generate


def score_answer(answer, item):
    """Answer me required key_facts aur trap words check karke accuracy % nikaalta hai."""
    norm_ans = normalize_text(answer)
    facts = item.get("key_facts", [])

    matched = []
    missed = []
    for fact in facts:
        found = False
        for variant in fact["any_of"]:
            if normalize_text(variant) in norm_ans:
                found = True
                break
        if found:
            matched.append(fact["label"])
        else:
            missed.append(fact["label"])

    traps_hit = []
    for trap in item.get("traps", []):
        for variant in trap["any_of"]:
            if normalize_text(variant) in norm_ans:
                traps_hit.append(trap["label"])
                break

    if item.get("type") == "unanswerable":
        if matched and not traps_hit:
            pct = 100.0
        else:
            pct = 0.0
    else:
        if facts:
            base = (len(matched) / len(facts)) * 100.0
        else:
            base = 0.0
        penalty = 0.0
        if missed:
            penalty = len(traps_hit) * 15.0
        pct = max(0.0, round(base - penalty, 1))

    return {"pct": round(pct, 1), "missed": missed, "traps_hit": traps_hit}


def run_eval_suite(records, toc):
    """eval_qa.json par pure RAG test chalata hai (memory=None ke saath)."""
    if not EVAL_FILE.is_file():
        print(f"Missing {EVAL_FILE}. Keep eval_qa.json in this folder.\n")
        return

    eval_items = json.loads(EVAL_FILE.read_text(encoding="utf-8"))
    print(f"\nRunning pure Advanced RAG accuracy eval across {len(eval_items)} questions...\n")

    rows = []
    for item in eval_items:
        print(f" -> {item['id']} ({item['category']})...")
        start_time = time.time()
        output = retrieve_and_generate(item["question"], records, toc, memory=None)
        latency = round(time.time() - start_time, 2)

        sc = score_answer(output["answer"], item)
        st = output.get("stats", {})
        ver = output.get("verification", {})

        if ver.get("supported") is True:
            v_str = "PASS"
        elif ver.get("supported") is False:
            v_str = "FLAG"
        else:
            v_str = "-"

        rows.append({
            "id": item["id"],
            "category": item["category"],
            "accuracy_pct": sc["pct"],
            "verified": v_str,
            "saved_pct": st.get("tokens_saved_pct", 0.0),
            "latency_s": latency,
            "missed": sc["missed"],
            "traps": sc["traps_hit"],
        })
        time.sleep(1.2)

    print("\n" + "=" * 96)
    print(f"{'ID':<4} | {'Category':<34} | {'Acc %':>7} | {'Verify':>6} | {'TokSaved':>8} | {'Time':>7} | {'Status':<7}")
    print("-" * 96)

    pass_count = 0
    ver_count = 0
    total_acc = 0.0
    total_saved = 0.0
    total_time = 0.0

    for r in rows:
        if r["accuracy_pct"] == 100.0:
            status = "PASS"
            pass_count += 1
        elif r["accuracy_pct"] >= 50.0:
            status = "PARTIAL"
        else:
            status = "FAIL"

        if r["verified"] == "PASS":
            ver_count += 1

        total_acc += r["accuracy_pct"]
        total_saved += r["saved_pct"]
        total_time += r["latency_s"]

        print(f"{r['id']:<4} | {r['category'][:34]:<34} | {r['accuracy_pct']:>6.1f}% | {r['verified']:>6} | {r['saved_pct']:>7.1f}% | {r['latency_s']:>6.2f}s | {status:<7}")

    n = len(rows)
    label = f"Overall ({pass_count}/{n} PASS)"
    print("-" * 96)
    print(f"{'AVG':<4} | {label:<34} | {total_acc / n:>6.1f}% | {ver_count:>2}/{n:<3} | {total_saved / n:>7.1f}% | {total_time / n:>6.2f}s | DONE")
    print("=" * 96)

    misses = []
    for r in rows:
        if r["missed"] or r["traps"]:
            misses.append(r)

    if misses:
        print("\nMissed facts / traps to inspect:")
        for r in misses:
            print(f" - {r['id']}: missed={r['missed']} | traps={r['traps']}")
    print()
