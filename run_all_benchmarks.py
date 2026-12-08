"""
BAMR Unified Benchmark Runner
=============================
Evaluates the standalone `bamr.py` module against 4 reference baselines
(Naive Top-K, Pure Summaries, Greedy Knapsack, Parent-Child) across:
1. Structured & Adversarial Suites (FinTech Alpha, Project Helios, Project Orion)
2. Real-World HotpotQA 50-Question Benchmark (10 Wikipedia docs/query)
3. Real-World HotpotQA 50-Doc Scale Benchmark (50 Wikipedia docs/query)
"""

import os
import sys
from typing import List, Dict, Any, Tuple
from bamr import (
    count_tokens,
    prepare_corpus,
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
from test_hotpotqa_scale import build_scaled_corpus

ALGOS = [
    ("1. Naive Top-K", retrieve_top_k),
    ("2. Pure Summaries", retrieve_pure_summaries),
    ("3. Greedy Knapsack (Raw)", retrieve_greedy_knapsack_raw),
    ("4. Parent-Child", retrieve_parent_child),
    ("5. BAMR (v1.0)", retrieve_bamr),
]


# ==============================================================================
# STRUCTURED, OUT-OF-DOMAIN & ADVERSARIAL CORPORA
# ==============================================================================

def build_fintech_corpus() -> List[Dict[str, Any]]:
    docs = [
        {"id": "alpha_origin", "summary": "FinTech Alpha was founded in 2017 in Zurich by Elena Rostova and Marcus Vance as an algorithmic payments rail.", "raw_text": "OFFICIAL FILING: FinTech Alpha was formally incorporated in Zurich in late 2017 by two former CERN software engineers, Elena Rostova and Marcus Vance. The company initially built low-latency transaction routing for cross-border payment gateways. By early 2018, they closed their seed round with European tech veterans and established their primary engineering hub in Zurich."},
        {"id": "alpha_series_b", "summary": "FinTech Alpha closed a major Series B funding round with international growth equity funds in 2021.", "raw_text": "OFFICIAL PRESS RELEASE: FinTech Alpha announced its $45M Series B funding round in October 2021. The round was officially led by Sequoia Heritage, alongside participation from Index Ventures and Coatue. The capital was deployed to accelerate US market entry and launch instant wire settlements for institutional clients."},
        {"id": "alpha_fca_settlement", "summary": "In late 2023, regulators concluded a compliance investigation with FinTech Alpha, issuing substantial settlement fines.", "raw_text": "REGULATORY CONSENT ORDER: Following an 18-month audit regarding anti-money laundering reporting lapses, the Financial Conduct Authority (FCA) announced a final formal settlement with FinTech Alpha in November 2023. Under the legally binding agreement, FinTech Alpha agreed to pay a formal civil penalty of exactly $4.35 million and appoint an independent monitor."},
        {"id": "alpha_rumor_leak", "summary": "Reports circulating in 2023 suggested FinTech Alpha was hit with an $8.2M regulatory penalty.", "raw_text": "UNVERIFIED BLOG LEAK: Industry tech blogs claimed in mid-2023 that FinTech Alpha faced an $8.2M fine from regulators. However, regulatory spokespersons clarified that this figure was an early unverified leak from preliminary discussions, not the final executed settlement."},
        {"id": "beta_series_b", "summary": "FinTech Beta closed a $35M Series B led by Accel Partners to rival European payment rails.", "raw_text": "FinTech Beta announced its Series B growth round in early 2022 led by Accel Partners, with Tiger Global joining to fund expanded institutional clearing services."},
        {"id": "gamma_fine", "summary": "In 2023, competitor FinTech Gamma paid an $8.2M penalty to European regulators for AML deficiencies.", "raw_text": "The European Banking Authority levied an $8.2M fine against FinTech Gamma in August 2023 for inadequate transaction surveillance and AML sanction screening failures across German retail accounts."},
        {"id": "alpha_series_a", "summary": "FinTech Alpha raised a $12M Series A led by EarlyBird Ventures in 2019 to acquire European licenses.", "raw_text": "In July 2019, FinTech Alpha completed a $12M Series A round led by EarlyBird Ventures. The capital was dedicated to securing cross-border remittance licenses across France and Germany."},
        {"id": "alpha_executive", "summary": "Sarah Jenkins joined FinTech Alpha as Chief Compliance Officer in 2024 following the regulatory overhaul.", "raw_text": "To head its regulatory responses and revamp compliance systems, FinTech Alpha hired veteran banker Sarah Jenkins in 2024 to oversee audit liaisons and regulatory reporting."},
    ]
    noise_topics = [
        ("Cloud Infrastructure Migration", "Engineering whitepaper detailing multi-region Kubernetes clusters."),
        ("Zero-Knowledge Proofs in Payments", "Research memo on cryptographic privacy for institutional settlements."),
        ("Employee Equity Plan Guidelines", "Corporate handbook covering vesting schedules and stock options."),
        ("Global Data Privacy Standards", "Summary of GDPR, CCPA, and Swiss Federal Data Protection Act compliance."),
        ("Merchant API v3 Deprecation Notice", "Technical bulletin regarding endpoint migrations by Q4."),
        ("Foreign Exchange Hedging Strategy", "Quantitative finance briefing on algorithmic liquidity corridors."),
        ("Disaster Recovery Simulation 2023", "Annual resilience report evaluating failover metrics and RTO."),
        ("Card Issuing Partnership", "Co-branded virtual card issuance agreement signed with Visa Europe."),
    ]
    for i in range(1, 33):
        t_name, t_desc = noise_topics[i % len(noise_topics)]
        docs.append({"id": f"noise_{i:02d}", "summary": f"{t_name}: {t_desc}", "raw_text": f"INTERNAL MEMO: Organizational documentation regarding {t_name}. All operational teams must follow standard governance protocols. {t_desc} Detailed guidelines have been distributed across team channels."})
    for d in docs:
        d["summary_tokens"] = count_tokens(d["summary"])
        d["raw_tokens"] = count_tokens(d["raw_text"])
    return docs


def build_engineering_corpus() -> List[Dict[str, Any]]:
    docs = [
        {"id": "helios_architecture", "summary": "Project Helios was launched in 2020 in Seattle using Rust microservices for edge telemetry.", "raw_text": "ARCHITECTURE SPEC: Project Helios began in Seattle in March 2020 to process high-frequency edge telemetry. The core ingestion pipeline is written in Rust microservices deployed across three regional clusters."},
        {"id": "helios_outage_root", "summary": "In 2024, Project Helios suffered a major database outage causing significant customer downtime.", "raw_text": "POSTMORTEM REPORT: On June 14, 2024, Project Helios experienced a 47 minutes total outage after an unindexed migration locked the primary shard table. Engineer Priya Nair led the emergency rollback and restored service."},
        {"id": "helios_sla_credit", "summary": "Project Helios issued substantial SLA service credits to enterprise accounts after the 2024 outage.", "raw_text": "FINANCE BRIEFING: Following the June 2024 outage, Project Helios issued exactly $1.85 million in SLA credits across 140 enterprise customers, finalized by VP of Finance Daniel Cho."},
        {"id": "hyperion_outage_decoy", "summary": "In 2024, Project Hyperion suffered a 90 minutes outage caused by a DNS misconfiguration.", "raw_text": "POSTMORTEM REPORT: Project Hyperion experienced 90 minutes of degraded routing in May 2024 due to an expired internal DNS certificate, costing $3.10 million in SLA credits."},
        {"id": "helios_migration_2022", "summary": "Project Helios migrated its message broker from RabbitMQ to Kafka in 2022 led by Owen Park.", "raw_text": "MIGRATION LOG: In September 2022, Project Helios completed a zero-downtime broker migration to Apache Kafka led by Staff Engineer Owen Park, cutting tail latency to 12 ms."},
    ]
    for i in range(1, 21):
        docs.append({"id": f"eng_noise_{i:02d}", "summary": f"Routine Sprint Review #{i}: Internal CI/CD runner maintenance and dependency patching.", "raw_text": f"WEEKLY ENGINEERING LOG #{i}: Automated dependency bots updated container base images and rotated staging TLS certificates. No customer-facing services or production databases were impacted during the window."})
    for d in docs:
        d["summary_tokens"] = count_tokens(d["summary"])
        d["raw_tokens"] = count_tokens(d["raw_text"])
    return docs


def build_adversarial_corpus() -> List[Dict[str, Any]]:
    docs = [
        {"id": "adv_bad_sticky_note", "summary": "Project Orion completed routine annual administrative paperwork in December 2023.", "raw_text": "FILING: In December 2023, Project Orion paid a mandatory environmental compliance fee of $2.10 million to the Oregon Department of Environmental Quality for battery facility permits."},
        {"id": "adv_fake_confidence_appeal", "summary": "Project Orion received a $5.00 million tariff penalty in 2023.", "raw_text": "APPEAL RULING: Although Project Orion initially received a $5.00 million tariff penalty in 2023, customs arbitrators overturned the calculation in 2024 and reduced the final settled amount to $1.20 million."},
        {"id": "adv_why_partial", "summary": "Project Orion's backup generator failed because a coolant valve corroded.", "raw_text": "ROOT CAUSE ANALYSIS: Project Orion's backup generator failed during the winter test because a coolant valve corroded AND the secondary telemetry sensor had been wired to the wrong breaker panel, suppressing the thermal shutdown alarm."},
    ]
    for i in range(1, 16):
        docs.append({"id": f"adv_noise_{i:02d}", "summary": f"Project Orion Weekly Memo #{i}: Office scheduling and supply inventory.", "raw_text": f"MEMO #{i}: Standard facility operations update for Project Orion campus buildings."})
    for d in docs:
        d["summary_tokens"] = count_tokens(d["summary"])
        d["raw_tokens"] = count_tokens(d["raw_text"])
    return docs


FINTECH_TESTS = [
    {"id": "F1_Sufficient", "query": "Who were the co-founders of FinTech Alpha and in what year was it founded?", "gold_groups": [["elena rostova"], ["marcus vance"], ["2017"]], "is_unanswerable": False},
    {"id": "F2_Missing_Detail", "query": "Which investment firm led FinTech Alpha's Series B funding round?", "gold_groups": [["sequoia heritage"]], "is_unanswerable": False},
    {"id": "F3_Missing_Detail", "query": "What was the exact monetary penalty agreed by FinTech Alpha in their 2023 regulatory settlement?", "gold_groups": [["$4.35 million"]], "is_unanswerable": False},
    {"id": "F4_MultiHop_3Facts", "query": "In what year was FinTech Alpha founded, who led their Series B funding, and what was the exact monetary penalty levied against them in 2023?", "gold_groups": [["2017"], ["sequoia heritage"], ["$4.35 million"]], "is_unanswerable": False},
    {"id": "F5_Conflict_Rumor", "query": "What was the official final settled regulatory penalty against FinTech Alpha in 2023?", "gold_groups": [["$4.35 million"]], "anti_unclarified_doc": "alpha_rumor_leak", "is_unanswerable": False},
    {"id": "F6_Temporal_A_vs_B", "query": "Who led FinTech Alpha's Series A round in 2019 versus their Series B round in 2021?", "gold_groups": [["earlybird ventures"], ["sequoia heritage"]], "is_unanswerable": False},
    {"id": "F7_Abstention", "query": "What was FinTech Alpha's post-money valuation in their Series C round?", "gold_groups": [], "is_unanswerable": True},
]

ENGINEERING_TESTS = [
    {"id": "E1_Sufficient", "query": "In what year was Project Helios launched and in what city?", "gold_groups": [["2020"], ["seattle"]], "is_unanswerable": False},
    {"id": "E2_Missing_Detail", "query": "Who led the emergency rollback during Project Helios's 2024 outage and how many minutes did the outage last?", "gold_groups": [["priya nair"], ["47 minutes"]], "is_unanswerable": False},
    {"id": "E3_MultiHop", "query": "In what year was Project Helios launched, who led the emergency rollback in 2024, and what exact SLA credits were issued?", "gold_groups": [["2020"], ["priya nair"], ["$1.85 million"]], "is_unanswerable": False},
]

ADVERSARIAL_TESTS = [
    {"id": "A1_BadStickyNote", "query": "What environmental compliance fee did Project Orion pay in December 2023?", "gold_groups": [["$2.10 million"]], "is_unanswerable": False},
    {"id": "A2_FakeConfidence", "query": "What was Project Orion's final settled tariff penalty after appeal?", "gold_groups": [["$1.20 million"]], "is_unanswerable": False},
    {"id": "A3_WhyMultiCause", "query": "Why did Project Orion's backup generator fail during the winter test?", "gold_groups": [["coolant valve corroded"], ["wrong breaker panel"]], "is_unanswerable": False},
]


def evaluate_retrieved_evidence(items: List[Dict], test_case: Dict) -> Tuple[float, bool]:
    full_context = " ".join(it["text"].lower() for it in items)
    if test_case["is_unanswerable"]:
        return 1.0, False
    hits = sum(1 for grp in test_case["gold_groups"] if any(g.lower() in full_context for g in grp))
    rumor_trapped = False
    if "anti_unclarified_doc" in test_case:
        for it in items:
            if it["id"] == test_case["anti_unclarified_doc"] and it["tier"] == "SUMMARY":
                rumor_trapped = True
    recall = hits / len(test_case["gold_groups"])
    if rumor_trapped and recall < 1.0:
        recall = 0.0
    return recall, rumor_trapped


def strip_summaries(corpus: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [{"id": d["id"], "raw_text": d["raw_text"]} for d in corpus]


def run_structured_suites(raw_only: bool = False):
    suites = [
        ("FinTech Alpha (7 Queries, 40 Docs)", build_fintech_corpus(), FINTECH_TESTS, 220),
        ("FinTech Alpha Tight (7 Queries, 40 Docs)", build_fintech_corpus(), FINTECH_TESTS, 160),
        ("Project Helios Out-of-Domain (3 Queries, 25 Docs)", build_engineering_corpus(), ENGINEERING_TESTS, 160),
        ("Adversarial Flaw Probes (3 Queries, 18 Docs)", build_adversarial_corpus(), ADVERSARIAL_TESTS, 150),
    ]
    tag = " [RAW-ONLY Auto-Digest]" if raw_only else ""
    for sname, corpus, tests, budget in suites:
        if raw_only:
            corpus = prepare_corpus(strip_summaries(corpus))
        print("\n" + "=" * 92)
        print(f"SUITE: {sname}{tag} | Budget B = {budget}")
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


def run_hotpot_suite(rows, pool_size: int, budget: int, raw_only: bool = False):
    stats = {name: {"sr": [], "fh": [], "ah": [], "tk": []} for name, _ in ALGOS}
    for i, row in enumerate(rows):
        if pool_size <= 10:
            corpus, gold = build_hotpot_corpus(row)
        else:
            corpus, gold = build_scaled_corpus(rows, i, pool_size=pool_size)

        if raw_only:
            corpus = prepare_corpus(strip_summaries(corpus))

        for name, fn in ALGOS:
            tk, items = fn(row["question"], corpus, budget)
            sr, fh, ah = score_hotpot(items, gold, row["answer"])
            stats[name]["sr"].append(sr)
            stats[name]["fh"].append(1.0 if fh else 0.0)
            stats[name]["ah"].append(1.0 if ah else 0.0)
            stats[name]["tk"].append(tk)

    n = len(rows)
    tag = " [RAW-ONLY Auto-Digest]" if raw_only else ""
    print("\n" + "=" * 92)
    print(f"HOTPOTQA ({n} Queries x {pool_size} Wikipedia Docs/Query){tag} | Budget B = {budget}")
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
    raw_only = "--raw-only" in sys.argv
    run_structured_suites(raw_only=raw_only)
    hotpot_path = os.path.join(os.path.dirname(__file__), "data", "hotpot_dev_50.json")
    if os.path.exists(hotpot_path):
        rows = load_hotpot_rows(hotpot_path)
        run_hotpot_suite(rows, pool_size=10, budget=250, raw_only=raw_only)
        run_hotpot_suite(rows, pool_size=10, budget=400, raw_only=raw_only)
        run_hotpot_suite(rows, pool_size=50, budget=250, raw_only=raw_only)
        run_hotpot_suite(rows, pool_size=50, budget=400, raw_only=raw_only)
    else:
        print(f"\nNote: {hotpot_path} not found; skipped HotpotQA suites.")
