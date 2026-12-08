"""
BAMR Unified Benchmark Runner
=============================
Evaluates the clean `bamr.py` module against 4 reference baselines
(Naive Top-K, Pure Summaries, Greedy Knapsack, Parent-Child) across:
1. Structured & Adversarial Suites (FinTech Alpha, Project Helios, Project Orion)
2. Real-World HotpotQA 50-Question Benchmark (10 Wikipedia docs/query)
3. Real-World HotpotQA 50-Doc Scale Benchmark (50 Wikipedia docs/query)
"""

import os
from bamr import (
    retrieve_top_k,
    retrieve_pure_summaries,
    retrieve_greedy_knapsack_raw,
    retrieve_parent_child,
    retrieve_bamr,
)
from bamr_v8_zero_residual import (
    build_fintech_corpus,
    build_engineering_corpus,
    build_adversarial_corpus,
    FINTECH_TESTS,
    ENGINEERING_TESTS,
    ADVERSARIAL_TESTS,
    evaluate_retrieved_evidence,
)
from bamr_v9_prod import load_hotpot_rows, build_hotpot_corpus, score_hotpot
from test_hotpotqa_scale import build_scaled_corpus

ALGOS = [
    ("1. Naive Top-K", retrieve_top_k),
    ("2. Pure Summaries", retrieve_pure_summaries),
    ("3. Greedy Knapsack (Raw)", retrieve_greedy_knapsack_raw),
    ("4. Parent-Child", retrieve_parent_child),
    ("5. BAMR (v1.0 / v9)", retrieve_bamr),
]


def run_structured_suites():
    suites = [
        ("FinTech Alpha (7 Queries, 40 Docs)", build_fintech_corpus(), FINTECH_TESTS, 220),
        ("FinTech Alpha Tight (7 Queries, 40 Docs)", build_fintech_corpus(), FINTECH_TESTS, 160),
        ("Project Helios Out-of-Domain (3 Queries, 25 Docs)", build_engineering_corpus(), ENGINEERING_TESTS, 160),
        ("Adversarial Flaw Probes (3 Queries, 18 Docs)", build_adversarial_corpus(), ADVERSARIAL_TESTS, 150),
    ]
    for sname, corpus, tests, budget in suites:
        print("\n" + "=" * 92)
        print(f"SUITE: {sname} | Budget B = {budget}")
        print("=" * 92)
        print(f"{'Algorithm':<26} | {'Mean Evidence Recall':<22} | {'Avg Tokens Used':<18} | {'Traps':<6}")
        print("-" * 92)
        for name, fn in ALGOS:
            recs, toks, traps = [], [], 0
            for tc in tests:
                tk, items = fn(tc["query"], corpus, budget)
                rec, trapped = evaluate_retrieved_evidence(items, tc)
                recs.append(rec)
                toks.append(tk)
                if trapped:
                    traps += 1
            mr = sum(recs) / len(recs) * 100
            at = sum(toks) / len(toks)
            print(f"{name:<26} | {mr:>6.1f}%                | {at:>5.1f} / {budget} ({at/budget*100:4.1f}%) | {traps:>2}")


def run_hotpot_suite(rows, pool_size: int, budget: int):
    stats = {name: {"sr": [], "fh": [], "ah": [], "tk": []} for name, _ in ALGOS}
    for i, row in enumerate(rows):
        if pool_size <= 10:
            corpus, gold = build_hotpot_corpus(row)
        else:
            corpus, gold = build_scaled_corpus(rows, i, pool_size=pool_size)

        for name, fn in ALGOS:
            tk, items = fn(row["question"], corpus, budget)
            sr, fh, ah = score_hotpot(items, gold, row["answer"])
            stats[name]["sr"].append(sr)
            stats[name]["fh"].append(1.0 if fh else 0.0)
            stats[name]["ah"].append(1.0 if ah else 0.0)
            stats[name]["tk"].append(tk)

    n = len(rows)
    print("\n" + "=" * 92)
    print(f"HOTPOTQA ({n} Queries x {pool_size} Wikipedia Docs/Query) | Budget B = {budget}")
    print("=" * 92)
    print(f"{'Algorithm':<26} | {'Support Recall':<14} | {'All-Facts Hit':<13} | {'Ans Present':<11} | {'Avg Tokens':<18}")
    print("-" * 92)
    for name, _ in ALGOS:
        st = stats[name]
        sr = sum(st["sr"]) / n * 100
        fh = sum(st["fh"]) / n * 100
        ah = sum(st["ah"]) / n * 100
        tk = sum(st["tk"]) / n
        print(f"{name:<26} | {sr:>6.1f}%        | {fh:>6.1f}%       | {ah:>6.1f}%     | {tk:>5.1f} / {budget:<4} ({tk/budget*100:4.1f}%)")


if __name__ == "__main__":
    run_structured_suites()
    hotpot_path = os.path.join(os.path.dirname(__file__), "data", "hotpot_dev_50.json")
    if os.path.exists(hotpot_path):
        rows = load_hotpot_rows(hotpot_path)
        run_hotpot_suite(rows, pool_size=10, budget=250)
        run_hotpot_suite(rows, pool_size=10, budget=400)
        run_hotpot_suite(rows, pool_size=50, budget=250)
        run_hotpot_suite(rows, pool_size=50, budget=400)
    else:
        print(f"\nNote: {hotpot_path} not found; skipped HotpotQA suites.")
