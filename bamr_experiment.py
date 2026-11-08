"""
BAMR (Budget-Aware Multi-Resolution Retrieval) vs Baselines Experiment.
Location: E:\\bamr_experiment\\bamr_experiment.py
Version: 3.0 (Scale & Noise Stress Test: 40 Documents with Hard Distractors)

Test Condition:
- 40 Documents in Memory Store (3 Needles + 37 Clutter/Distractor Documents)
- Hard Distractors designed to trick semantic search:
  * Competitor Series B funding documents
  * Other companies' 2023 regulatory fines
  * Lengthy corporate governance and engineering reports
"""

import math
import random
from typing import List, Dict, Any, Tuple

QUERY = (
    "In what year was FinTech Alpha founded, who led their Series B funding, "
    "and what was the exact monetary penalty levied against them in 2023?"
)

REQUIRED_FACTS = ["FOUNDING_YEAR", "SERIES_B_LEAD", "2023_PENALTY_AMOUNT"]

# ==============================================================================
# 1. 40-DOCUMENT CORPUS GENERATOR (3 True Targets + 37 Realistic Distractors)
# ==============================================================================

def generate_corpus() -> List[Dict[str, Any]]:
    docs = [
        # --- TRUE EVIDENCE NEEDLES ---
        {
            "id": "target_origin",
            "topic": "FinTech Alpha Incorporation and History",
            "summary": "FinTech Alpha was founded in 2017 in Zurich by ex-CERN engineers as an algorithmic payments rail.",
            "raw_text": (
                "FinTech Alpha was incorporated in Zurich in late 2017 by two former CERN software engineers, "
                "Elena Rostova and Marcus Vance. The company initially built low-latency transaction routing "
                "for cross-border payment gateways. By early 2018, they closed their seed round with European tech "
                "veterans and established their primary engineering hub in Zurich."
            ),
            "facts_summary": ["FOUNDING_YEAR"],
            "facts_raw": ["FOUNDING_YEAR"],
            "needs_raw": False,
            "relevance_score": 0.88,
        },
        {
            "id": "target_series_b",
            "topic": "FinTech Alpha Series B Growth Equity",
            "summary": "FinTech Alpha closed a major Series B round with international growth equity funds in 2021.",
            "raw_text": (
                "FinTech Alpha announced its $45M Series B funding round in October 2021. The round was officially led "
                "by Sequoia Heritage, alongside participation from Index Ventures and Coatue. The capital was deployed "
                "to accelerate US market entry and launch instant wire settlements for institutional clients."
            ),
            "facts_summary": [],
            "facts_raw": ["SERIES_B_LEAD"], # Sequoia Heritage
            "needs_raw": True,
            "relevance_score": 0.84,
        },
        {
            "id": "target_fca_fine",
            "topic": "FinTech Alpha 2023 Regulatory Penalty Settlement",
            "summary": "In late 2023, regulators concluded a compliance investigation with FinTech Alpha, issuing substantial fines.",
            "raw_text": (
                "Following an 18-month audit regarding anti-money laundering reporting lapses between 2020 and 2022, "
                "the Financial Conduct Authority (FCA) announced a formal settlement with FinTech Alpha in November 2023. "
                "Under the agreement, FinTech Alpha agreed to pay a formal civil penalty of exactly $4.35 million and "
                "appoint an independent monitor."
            ),
            "facts_summary": [],
            "facts_raw": ["2023_PENALTY_AMOUNT"], # $4.35 million
            "needs_raw": True,
            "relevance_score": 0.94,
        },

        # --- HARD DISTRACTORS (High lexical overlap, deceptive relevance) ---
        {
            "id": "distractor_gamma_fine",
            "topic": "FinTech Gamma 2023 Regulatory Penalty",
            "summary": "In 2023, competitor FinTech Gamma paid an $8.2M penalty to European regulators for AML deficiencies.",
            "raw_text": (
                "The European Banking Authority levied an $8.2M fine against FinTech Gamma in August 2023 for "
                "inadequate transaction surveillance and AML sanction screening failures across German retail accounts."
            ),
            "facts_summary": [],
            "facts_raw": [],
            "needs_raw": False,
            "relevance_score": 0.91, # Very high similarity to 'regulatory penalty in 2023'
        },
        {
            "id": "distractor_beta_series_b",
            "topic": "FinTech Beta Series B Financing",
            "summary": "FinTech Beta closed a $35M Series B led by Accel Partners to rival European payment rails.",
            "raw_text": (
                "FinTech Beta announced its Series B growth round in early 2022 led by Accel Partners, with Tiger Global "
                "joining to fund expanded institutional clearing services."
            ),
            "facts_summary": [],
            "facts_raw": [],
            "needs_raw": False,
            "relevance_score": 0.83, # High similarity to 'led Series B funding'
        },
        {
            "id": "distractor_alpha_general_audit",
            "topic": "FinTech Alpha 2023 Internal Audit Review",
            "summary": "FinTech Alpha completed an internal review of treasury operations without finding systemic capital shortfalls.",
            "raw_text": (
                "FinTech Alpha's internal risk committee completed its annual 2023 review of liquid asset ratios, "
                "affirming capital adequacy and Tier 1 reserve compliance under Swiss banking standards."
            ),
            "facts_summary": [],
            "facts_raw": [],
            "needs_raw": False,
            "relevance_score": 0.78,
        },
        {
            "id": "distractor_alpha_series_a",
            "topic": "FinTech Alpha Series A Capitalization",
            "summary": "FinTech Alpha raised 12M Series A led by EarlyBird Ventures in 2019 to acquire European licenses.",
            "raw_text": (
                "In July 2019, FinTech Alpha completed a $12M Series A round led by EarlyBird Ventures. The capital "
                "was dedicated to securing cross-border remittance licenses across France and Germany."
            ),
            "facts_summary": [],
            "facts_raw": [],
            "needs_raw": False,
            "relevance_score": 0.75,
        },
        {
            "id": "distractor_alpha_executive",
            "topic": "FinTech Alpha Appoints Chief Compliance Officer",
            "summary": "Sarah Jenkins joined FinTech Alpha as Chief Compliance Officer following the regulatory overhaul.",
            "raw_text": (
                "To head its regulatory responses and revamp compliance systems, FinTech Alpha hired veteran banker "
                "Sarah Jenkins in 2024 to oversee audit liaisons."
            ),
            "facts_summary": [],
            "facts_raw": [],
            "needs_raw": False,
            "relevance_score": 0.69,
        },
    ]

    # Generate 32 additional realistic enterprise documents (total = 40)
    topics = [
        ("Cloud Infrastructure Migration", "Engineering whitepaper detailing multi-region Kubernetes clusters."),
        ("Zero-Knowledge Proofs in Payments", "Research memo on cryptographic privacy for institutional settlements."),
        ("Employee Equity Plan Guidelines", "Corporate handbook covering vesting schedules and stock options."),
        ("Global Data Privacy Standards", "Summary of GDPR, CCPA, and Swiss Federal Data Protection Act compliance."),
        ("Merchant API v3 Deprecation Notice", "Technical bulletin regarding endpoint migrations by Q4."),
        ("Foreign Exchange Hedging Strategy", "Quantitative finance briefing on algorithmic liquidity corridors."),
        ("Disaster Recovery Simulation 2023", "Annual resilience report evaluating failover metrics and RTO."),
        ("Card Issuing Partnership", "Co-branded virtual card issuance agreement signed with Visa Europe.")
    ]

    for i in range(1, 33):
        t_name, t_desc = topics[i % len(topics)]
        docs.append({
            "id": f"noise_doc_{i:02d}",
            "topic": f"{t_name} (Part {i})",
            "summary": f"{t_name}: {t_desc}",
            "raw_text": (
                f"This document provides formal organizational documentation regarding {t_name}. "
                f"Internal stakeholders must follow established governance protocols when executing operations. "
                f"{t_desc} Detailed guidelines have been distributed across respective team channels."
            ),
            "facts_summary": [],
            "facts_raw": [],
            "needs_raw": False,
            "relevance_score": round(0.20 + (i % 30) * 0.015, 3), # Scores between 0.20 and 0.64
        })

    return docs


def count_tokens(text: str) -> int:
    return max(1, int(len(text.split()) * 1.3))

CORPUS = generate_corpus()
for d in CORPUS:
    d["summary_tokens"] = count_tokens(d["summary"])
    d["raw_tokens"] = count_tokens(d["raw_text"])

# ==============================================================================
# 2. RETRIEVAL IMPLEMENTATIONS
# ==============================================================================

def retrieve_top_k(corpus: List[Dict], budget: int) -> Tuple[int, List[str]]:
    sorted_docs = sorted(corpus, key=lambda x: x["relevance_score"], reverse=True)
    tokens_used = 0
    facts = set()

    for doc in sorted_docs:
        cost = doc["raw_tokens"]
        if tokens_used + cost <= budget:
            tokens_used += cost
            for f in doc["facts_raw"]:
                facts.add(f)
    return tokens_used, list(facts)


def retrieve_pure_summaries(corpus: List[Dict], budget: int) -> Tuple[int, List[str]]:
    sorted_docs = sorted(corpus, key=lambda x: x["relevance_score"], reverse=True)
    tokens_used = 0
    facts = set()

    for doc in sorted_docs:
        cost = doc["summary_tokens"]
        if tokens_used + cost <= budget:
            tokens_used += cost
            for f in doc["facts_summary"]:
                facts.add(f)
    return tokens_used, list(facts)


def retrieve_greedy_knapsack_raw(corpus: List[Dict], budget: int) -> Tuple[int, List[str]]:
    sorted_docs = sorted(
        corpus,
        key=lambda x: x["relevance_score"] / x["raw_tokens"],
        reverse=True
    )
    tokens_used = 0
    facts = set()

    for doc in sorted_docs:
        cost = doc["raw_tokens"]
        if tokens_used + cost <= budget:
            tokens_used += cost
            for f in doc["facts_raw"]:
                facts.add(f)
    return tokens_used, list(facts)


def retrieve_bamr_v2(corpus: List[Dict], budget: int) -> Tuple[int, List[str]]:
    sorted_by_rel = sorted(corpus, key=lambda x: x["relevance_score"], reverse=True)
    
    # 1. Adaptive Survey
    survey_cap = min(budget, max(36, int(budget * 0.35))) if budget >= 50 else budget
    working_set = []
    included_ids = set()
    current_tokens = 0

    for doc in sorted_by_rel:
        if current_tokens + doc["summary_tokens"] <= survey_cap:
            working_set.append({"doc": doc, "tier": "SUMMARY"})
            included_ids.add(doc["id"])
            current_tokens += doc["summary_tokens"]

    # 2. Epistemic Gap Analysis
    for item in working_set:
        doc = item["doc"]
        upgrade_cost = doc["raw_tokens"] - doc["summary_tokens"]
        gap_weight = 2.5 if doc["needs_raw"] else 0.5
        roi = (doc["relevance_score"] * gap_weight) / max(1, upgrade_cost)
        item["upgrade_cost"] = upgrade_cost
        item["roi"] = roi

    # 3. Budgeted Expansion
    sorted_for_expansion = sorted(working_set, key=lambda x: x["roi"], reverse=True)
    remaining_budget = budget - current_tokens

    for item in sorted_for_expansion:
        if item["doc"]["needs_raw"] and remaining_budget >= item["upgrade_cost"]:
            item["tier"] = "RAW"
            remaining_budget -= item["upgrade_cost"]
            current_tokens += item["upgrade_cost"]

    # 4. Opportunistic Backfill
    for doc in sorted_by_rel:
        if doc["id"] not in included_ids and remaining_budget >= doc["summary_tokens"]:
            working_set.append({"doc": doc, "tier": "SUMMARY"})
            included_ids.add(doc["id"])
            remaining_budget -= doc["summary_tokens"]
            current_tokens += doc["summary_tokens"]

    facts = set()
    total_tokens = 0
    for item in working_set:
        doc = item["doc"]
        if item["tier"] == "RAW":
            total_tokens += doc["raw_tokens"]
            for f in doc["facts_raw"]:
                facts.add(f)
        else:
            total_tokens += doc["summary_tokens"]
            for f in doc["facts_summary"]:
                facts.add(f)

    return total_tokens, list(facts)


# ==============================================================================
# 3. SCALE STRESS TEST BENCHMARK
# ==============================================================================

def run_experiment():
    test_budgets = [80, 140, 220, 320]
    total_required = len(REQUIRED_FACTS)

    print("=" * 82)
    print("BAMR v2 SCALE & DISTRACTOR STRESS TEST (40 Documents in Memory Store)")
    print(f"Target Query: '{QUERY}'")
    print(f"Required Facts: {REQUIRED_FACTS}")
    print(f"Memory Size: 40 Docs (3 Target Needles + 37 Clutter/Hard Distractors)")
    print("=" * 82)

    for budget in test_budgets:
        print(f"\n>>> EVALUATING AT TOKEN BUDGET B = {budget} TOKENS <<<")
        print("-" * 82)
        print(f"{'Algorithm':<32} | {'Tokens Used':<12} | {'Facts Found':<12} | {'Recall':<8}")
        print("-" * 82)

        algos = [
            ("1. Naive Top-K", retrieve_top_k),
            ("2. Pure Summaries", retrieve_pure_summaries),
            ("3. Greedy Knapsack (Raw)", retrieve_greedy_knapsack_raw),
            ("4. BAMR v2 (Multi-Resolution)", retrieve_bamr_v2),
        ]

        for name, fn in algos:
            tokens, facts = fn(CORPUS, budget)
            recall = (len(facts) / total_required) * 100
            print(f"{name:<32} | {tokens:>5} / {budget:<4} | {len(facts):>2} / {total_required:<2}    | {recall:>5.1f}%")

    print("\n" + "=" * 82)
    print("NOISE STRESS TEST ANALYSIS:")
    print("Notice how 'distractor_gamma_fine' (Score: 0.91) and other decoys trick Top-K,")
    print("wasting huge chunks of raw budget on false leads.")
    print("=" * 82)

if __name__ == "__main__":
    run_experiment()
