"""
Move 2: Real-World Scale Benchmark (50 Real Wikipedia Docs per Query)
====================================================================
Location: E:\\bamr_experiment\\test_hotpotqa_scale.py

Imports frozen `retrieve_bamr_v9` and all 4 baselines from `bamr_v9_prod.py`.
For each of the 50 HotpotQA questions:
- Builds a 50-document real Wikipedia pool (the question's 10 paragraphs +
  40 real distractor paragraphs from other questions in hotpot_dev_50.json).
- Average corpus size per query: ~6,600 raw tokens (so B = 250 / 400 represents
  strict ~3.8% - 6.0% context window compression, matching real RAG scale).
"""

import random
import time
from typing import List, Dict, Any, Tuple

from bamr import (
    retrieve_top_k,
    retrieve_pure_summaries,
    retrieve_greedy_knapsack_raw,
    retrieve_parent_child,
    retrieve_bamr,
)
from test_hotpotqa_realworld import (
    load_hotpot_rows,
    build_question_corpus as build_hotpot_corpus,
    score_hotpot_retrieval as score_hotpot,
)


def build_scaled_corpus(
    rows: List[Dict[str, Any]],
    target_idx: int,
    pool_size: int = 50,
    seed: int = 42
) -> Tuple[List[Dict[str, Any]], List[Tuple[str, str]]]:
    base_corpus, gold = build_hotpot_corpus(rows[target_idx])
    seen_summaries = {d["summary"] for d in base_corpus}

    rng = random.Random(seed + target_idx)
    other_indices = [i for i in range(len(rows)) if i != target_idx]
    rng.shuffle(other_indices)

    extras: List[Dict[str, Any]] = []
    for oi in other_indices:
        oc, _ = build_hotpot_corpus(rows[oi])
        for d in oc:
            if d["summary"] not in seen_summaries:
                d_copy = dict(d)
                d_copy["id"] = f"pool_{oi}_{d['id']}"
                extras.append(d_copy)
                seen_summaries.add(d["summary"])
                if len(base_corpus) + len(extras) >= pool_size:
                    break
        if len(base_corpus) + len(extras) >= pool_size:
            break

    return base_corpus + extras, gold


def run_scale_benchmark(rows: List[Dict[str, Any]], pool_size: int, budget: int):
    algos = [
        ("1. Naive Top-K", retrieve_top_k),
        ("2. Pure Summaries", retrieve_pure_summaries),
        ("3. Greedy Knapsack (Raw)", retrieve_greedy_knapsack_raw),
        ("4. Parent-Child", retrieve_parent_child),
        ("5. BAMR (v1.0)", retrieve_bamr),
    ]
    stats = {name: {"sr": [], "fh": [], "ah": [], "tk": [], "ms": 0.0} for name, _ in algos}

    total_raw_tokens = 0
    total_sum_tokens = 0

    for i, row in enumerate(rows):
        corpus, gold = build_scaled_corpus(rows, i, pool_size=pool_size)
        total_raw_tokens += sum(d["raw_tokens"] for d in corpus)
        total_sum_tokens += sum(d["summary_tokens"] for d in corpus)

        for name, fn in algos:
            t0 = time.perf_counter()
            tk, items = fn(row["question"], corpus, budget)
            dt = (time.perf_counter() - t0) * 1000.0
            sr, fh, ah = score_hotpot(items, gold, row["answer"])
            st = stats[name]
            st["sr"].append(sr)
            st["fh"].append(1.0 if fh else 0.0)
            st["ah"].append(1.0 if ah else 0.0)
            st["tk"].append(tk)
            st["ms"] += dt

    n = len(rows)
    avg_corpus_raw = total_raw_tokens / n
    avg_corpus_sum = total_sum_tokens / n

    print("\n" + "=" * 102)
    print(f"HOTPOTQA SCALE TEST: {n} Questions x {pool_size} Wikipedia Docs/Query "
          f"(Avg Corpus: {avg_corpus_raw:.0f} raw / {avg_corpus_sum:.0f} sum tk) | B = {budget}")
    print("=" * 102)
    print(f"{'Algorithm':<26} | {'Support Recall':<14} | {'All-Facts Hit':<13} | {'Ans Present':<11} | {'Avg Tokens':<18} | {'Avg ms':<7}")
    print("-" * 102)
    for name, _ in algos:
        st = stats[name]
        sr = sum(st["sr"]) / n * 100
        fh = sum(st["fh"]) / n * 100
        ah = sum(st["ah"]) / n * 100
        tk = sum(st["tk"]) / n
        ms = st["ms"] / n
        print(
            f"{name:<26} | {sr:>6.1f}%        | {fh:>6.1f}%       | {ah:>6.1f}%     | "
            f"{tk:>5.1f} / {budget:<4} ({tk/budget*100:4.1f}%) | {ms:>5.1f}"
        )


if __name__ == "__main__":
    rows = load_hotpot_rows(r"E:\bamr_experiment\data\hotpot_dev_50.json")
    run_scale_benchmark(rows, pool_size=50, budget=250)
    run_scale_benchmark(rows, pool_size=50, budget=400)
