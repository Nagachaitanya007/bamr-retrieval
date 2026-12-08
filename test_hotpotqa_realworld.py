"""
Real-World Benchmark: Frozen BAMR v8 on HotpotQA (50 Real Multi-Hop Wikipedia Questions)
======================================================================================
Location: E:\\bamr_experiment\\test_hotpotqa_realworld.py

Strict Scientific Integrity:
- Imports `retrieve_bamr_v8` and all 4 baselines DIRECTLY from `bamr_v8_zero_residual.py`
  with ZERO modifications to BAMR v8.
- Uses real human-written Wikipedia paragraphs from HotpotQA (validation distractor split).
- Tier-1 Summary = Lead sentence (`sentences[0]`) + Title (natural extractive digest).
- Tier-2 Raw     = Full Wikipedia paragraph + Title.
- Evaluates two strict metrics across 50 real multi-hop questions:
  1. Supporting-Fact Recall: Fraction of exact gold `(title, sent_id)` sentences present
     in the retrieved context (checks whether multi-hop evidence actually landed!).
  2. Full-Evidence Exact Hit (All Gold Facts): % of questions where 100% of required
     supporting facts were retrieved inside budget B.
"""

import json
import time
from typing import List, Dict, Any, Tuple

# Import FROZEN BAMR v8 and all baselines untouched!
from bamr_v8_zero_residual import (
    count_tokens,
    retrieve_top_k,
    retrieve_pure_summaries,
    retrieve_greedy_knapsack_raw,
    retrieve_parent_child,
    retrieve_bamr_v8,
)


def load_hotpot_rows(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return [r["row"] for r in data["rows"]]


def build_question_corpus(row: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], List[Tuple[str, str]]]:
    """
    Converts one HotpotQA row into Dual-Tier documents + gold supporting sentence strings.
    """
    titles = row["context"]["title"]
    sent_lists = row["context"]["sentences"]

    corpus: List[Dict[str, Any]] = []
    title_to_sents: Dict[str, List[str]] = {}

    for idx, (title, sents) in enumerate(zip(titles, sent_lists)):
        clean_sents = [s.strip() for s in sents if s.strip()]
        if not clean_sents:
            continue
        title_to_sents[title] = clean_sents

        summary = f"{title}: {clean_sents[0]}"
        raw_text = f"{title}: " + " ".join(clean_sents)

        corpus.append({
            "id": f"doc_{idx}_{title[:22]}",
            "title": title,
            "summary": summary,
            "raw_text": raw_text,
            "summary_tokens": count_tokens(summary),
            "raw_tokens": count_tokens(raw_text),
        })

    # Extract exact gold supporting sentences needed to answer the multi-hop question
    gold_supports: List[Tuple[str, str]] = []
    sf_titles = row["supporting_facts"]["title"]
    sf_sids = row["supporting_facts"]["sent_id"]
    for t, sid in zip(sf_titles, sf_sids):
        if t in title_to_sents and 0 <= sid < len(title_to_sents[t]):
            gold_supports.append((t, title_to_sents[t][sid]))

    return corpus, gold_supports


def score_hotpot_retrieval(items: List[Dict], gold_supports: List[Tuple[str, str]], answer: str) -> Tuple[float, bool, bool]:
    """
    Returns:
      - support_recall: fraction of gold supporting sentences present verbatim in retrieved items
      - full_support_hit: True if 100% of gold supporting sentences were retrieved
      - answer_present: True if gold answer string appears in retrieved context (for non-yes/no)
    """
    retrieved_blob = "\n".join(it["text"] for it in items).lower()
    if not gold_supports:
        return 1.0, True, True

    hits = 0
    for _, sent_text in gold_supports:
        if sent_text.lower() in retrieved_blob:
            hits += 1

    support_recall = hits / len(gold_supports)
    full_hit = (hits == len(gold_supports))

    ans_low = answer.strip().lower()
    if ans_low in {"yes", "no"}:
        ans_present = full_hit  # comparison questions require both entity facts
    else:
        ans_present = ans_low in retrieved_blob

    return support_recall, full_hit, ans_present


def run_hotpot_benchmark(rows: List[Dict[str, Any]], budget: int):
    algos = [
        ("1. Naive Top-K", retrieve_top_k),
        ("2. Pure Summaries", retrieve_pure_summaries),
        ("3. Greedy Knapsack (Raw)", retrieve_greedy_knapsack_raw),
        ("4. Parent-Child", retrieve_parent_child),
        ("5. BAMR v8 (Frozen)", retrieve_bamr_v8),
    ]

    stats = {
        name: {
            "sup_recalls": [],
            "full_hits": [],
            "ans_hits": [],
            "tokens": [],
            "raw_counts": [],
            "sum_counts": [],
            "time_ms": 0.0,
        }
        for name, _ in algos
    }

    for row in rows:
        corpus, gold_supports = build_question_corpus(row)
        q = row["question"]
        ans = row["answer"]

        for name, fn in algos:
            t0 = time.perf_counter()
            toks, items = fn(q, corpus, budget)
            dt = (time.perf_counter() - t0) * 1000.0

            sup_rec, full_hit, ans_ok = score_hotpot_retrieval(items, gold_supports, ans)
            raw_cnt = sum(1 for it in items if it["tier"] == "RAW")
            sum_cnt = sum(1 for it in items if it["tier"] == "SUMMARY")

            st = stats[name]
            st["sup_recalls"].append(sup_rec)
            st["full_hits"].append(1.0 if full_hit else 0.0)
            st["ans_hits"].append(1.0 if ans_ok else 0.0)
            st["tokens"].append(toks)
            st["raw_counts"].append(raw_cnt)
            st["sum_counts"].append(sum_cnt)
            st["time_ms"] += dt

    n = len(rows)
    print("\n" + "=" * 102)
    print(f"REAL-WORLD HOTPOTQA BENCHMARK ({n} Real Multi-Hop Questions, Wikipedia) | Budget B = {budget} tokens")
    print("=" * 102)
    print(f"{'Algorithm':<26} | {'Support Recall':<14} | {'All-Facts Hit':<13} | {'Ans Present':<11} | {'Avg Tokens':<16} | {'Mix (Sum/Raw)':<13}")
    print("-" * 102)

    for name, _ in algos:
        st = stats[name]
        sr = sum(st["sup_recalls"]) / n * 100
        fh = sum(st["full_hits"]) / n * 100
        ah = sum(st["ans_hits"]) / n * 100
        tk = sum(st["tokens"]) / n
        avg_sum = sum(st["sum_counts"]) / n
        avg_raw = sum(st["raw_counts"]) / n
        print(
            f"{name:<26} | {sr:>6.1f}%        | {fh:>6.1f}%       | {ah:>6.1f}%     | "
            f"{tk:>5.1f} / {budget:<4} ({tk/budget*100:4.1f}%) | {avg_sum:4.1f} / {avg_raw:4.1f}"
        )


def inspect_real_cases(rows: List[Dict[str, Any]], budget: int = 250):
    print("\n" + "=" * 102)
    print(f"CASE STUDY INSPECTIONS ON REAL HOTPOTQA QUESTIONS (Budget = {budget} tokens)")
    print("=" * 102)

    wins_over_topk = []
    bamr_losses = []

    for i, row in enumerate(rows):
        corpus, gold_supports = build_question_corpus(row)
        q, ans = row["question"], row["answer"]

        tk_top, it_top = retrieve_top_k(q, corpus, budget)
        sr_top, _, ans_top = score_hotpot_retrieval(it_top, gold_supports, ans)

        tk_bamr, it_bamr = retrieve_bamr_v8(q, corpus, budget)
        sr_bamr, _, ans_bamr = score_hotpot_retrieval(it_bamr, gold_supports, ans)

        if sr_bamr > sr_top:
            wins_over_topk.append((i, row, tk_top, sr_top, it_top, tk_bamr, sr_bamr, it_bamr))
        elif sr_bamr < sr_top:
            bamr_losses.append((i, row, tk_top, sr_top, it_top, tk_bamr, sr_bamr, it_bamr))

    print(f"Head-to-Head vs Naive Top-K (out of {len(rows)} real questions):")
    print(f"  - BAMR v8 beat Top-K on Support Recall:  {len(wins_over_topk)} questions")
    print(f"  - BAMR v8 tied Top-K on Support Recall:  {len(rows) - len(wins_over_topk) - len(bamr_losses)} questions")
    print(f"  - BAMR v8 lost to Top-K on Support Rec.: {len(bamr_losses)} questions")

    if wins_over_topk:
        print("\n--- Example Where Frozen BAMR v8 Beat Top-K ---")
        idx, row, tk_t, sr_t, _, tk_b, sr_b, it_b = wins_over_topk[0]
        print(f"Q[{idx}]: {row['question']} (Gold Answer: {row['answer']})")
        print(f"  Top-K:   {sr_t*100:.0f}% support recall ({tk_t} tk)")
        print(f"  BAMR v8: {sr_b*100:.0f}% support recall ({tk_b} tk) -> Mix: {[(x['id'], x['tier']) for x in it_b]}")

    if bamr_losses:
        print("\n--- Example Where Frozen BAMR v8 Lost to Top-K (Honest Failure Mode) ---")
        idx, row, tk_t, sr_t, _, tk_b, sr_b, it_b = bamr_losses[0]
        print(f"Q[{idx}]: {row['question']} (Gold Answer: {row['answer']})")
        print(f"  Top-K:   {sr_t*100:.0f}% support recall ({tk_t} tk)")
        print(f"  BAMR v8: {sr_b*100:.0f}% support recall ({tk_b} tk) -> Mix: {[(x['id'], x['tier']) for x in it_b]}")
        print(f"  Gold supporting titles: {list(dict.fromkeys(row['supporting_facts']['title']))}")


if __name__ == "__main__":
    rows = load_hotpot_rows(r"E:\bamr_experiment\data\hotpot_dev_50.json")
    print(f"Loaded {len(rows)} real HotpotQA validation multi-hop questions.")

    # Compute average raw corpus tokens per question for context
    avg_total_raw = sum(sum(d["raw_tokens"] for d in build_question_corpus(r)[0]) for r in rows) / len(rows)
    avg_total_sum = sum(sum(d["summary_tokens"] for d in build_question_corpus(r)[0]) for r in rows) / len(rows)
    print(f"Average 10-doc context size per question: {avg_total_raw:.1f} raw tokens | {avg_total_sum:.1f} summary tokens")

    run_hotpot_benchmark(rows, budget=250)
    run_hotpot_benchmark(rows, budget=400)
    inspect_real_cases(rows, budget=250)
