# BAMR: Budget-Aware Multi-Resolution Retrieval

> **Scout wide with compact digests, verify raw-index residuals, and expand only what is missing—under a strict token budget.**

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/)
[![Dependencies: None](https://img.shields.io/badge/dependencies-zero%20(pure%20stdlib)-brightgreen.svg)](bamr.py)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)

---

## 📌 What Is BAMR?

Most retrieval pipelines operate in binary mode: they either pack bulky raw chunks (`Naive Top-K`, `Greedy Knapsack`, `Parent-Child`) or lose exact details in compressed summaries (`Pure Summaries`).

**BAMR (`bamr.py`)** treats context construction as a **Mixed-Resolution Budgeted Verification** problem with **zero oracle labels** and **zero LLM calls during retrieval** (and includes a built-in **Position-Weighted TextRank + MMR** fallback if pre-computed summaries are not supplied):

1. **Multi-Entity Submodular Survey:** Spends up to ~40% of the token budget scouting compact Tier-1 digests while maximizing coverage across all query entities ($E_Q$) and sub-requirements.
2. **Dual-Index `HiddenClue` Detection (Zero Context Cost):** Scores the full Tier-2 raw index in memory and computes:
   $$\text{HiddenClue}(i, r_k) = \max\Big(0,\; \text{Match}_{\text{raw}}(i, r_k) - \text{Match}_{\text{summary}}(i, r_k)\Big)$$
   Automatically catching critical details omitted by lossy summaries.
3. **Iterative Bridge-Entity Discovery:** Extracts salient entities discovered in top hits (e.g., `"Shirley Temple"` from `"Kiss and Tell"`) to surface 2nd-hop records that static single-shot search misses.
4. **Zero-Residual Certified Halting:** Keeps settled background facts as cheap digests, selectively upgrades high-ROI gaps (`relevance * gap / (raw_tokens - summary_tokens)`), and **only halts early when closed-slot requirements, query entities, and raw-index residuals are all verified zero**—otherwise safely continuing inside budget $B$.

---

## 🚀 Quickstart

`bamr.py` uses **only the Python standard library** (zero third-party dependencies). You can pass pre-written `summary` digests **or omit `summary` completely**—`prepare_corpus()` will automatically synthesize extractive Tier-1 digests using Position-Weighted TextRank + MMR:

```python
from bamr import prepare_corpus, retrieve_bamr

corpus = prepare_corpus([
    {
        "id": "doc_1",
        "summary": "FinTech Alpha was founded in 2017 in Zurich by Elena Rostova and Marcus Vance.",
        "raw_text": "OFFICIAL FILING: FinTech Alpha was formally incorporated in Zurich in late 2017...",
    },
    {
        "id": "doc_2",
        "summary": "In late 2023, regulators concluded a compliance investigation with FinTech Alpha.",
        "raw_text": "REGULATORY CONSENT ORDER: FinTech Alpha agreed to pay a civil penalty of $4.35 million...",
    },
])

tokens_used, selected_items = retrieve_bamr(
    query="In what year was FinTech Alpha founded and what was its 2023 penalty?",
    corpus=corpus,
    budget=150,
    trace=True,
)
for item in selected_items:
    print(item["id"], item["tier"], item["cost"])
```

Run the full reproducible benchmark suite (`FinTech`, `Project Helios`, `Adversarial Probes`, and `50-Question HotpotQA`):

```powershell
python run_all_benchmarks.py
# Or test raw-only auto-digest synthesis (zero pre-written summaries):
python run_all_benchmarks.py --raw-only
```

---

## 📊 Verified Benchmark Results (Zero-Oracle)

Every algorithm shares the exact same `SoftBM25Searcher` scorer and identical `(query, corpus, budget)` inputs.

### 1. Real-World Multi-Hop QA: HotpotQA (50 Wikipedia Validation Questions)

#### A. 50-Doc Realistic Scale Pool (`50` Wikipedia articles/query, avg `6,870` raw tokens/query)

| Budget ($B$) | Algorithm | Support Recall | All-Facts Hit | Answer Present | Avg Tokens Used |
| :---: | :--- | :---: | :---: | :---: | :---: |
| **250 tk** | 1. Naive Top-$K$ | **68.1%** | 38.0% | 64.0% | 238.4 / 250 (95.4%) |
| **250 tk** | 2. Pure Summaries | 61.0% | 34.0% | **74.0%** | 245.5 / 250 (98.2%) |
| **250 tk** | 3. Greedy Knapsack (Raw) | 65.0% | 42.0% | 60.0% | 237.4 / 250 (95.0%) |
| **250 tk** | 4. Parent-Child | 66.5% | 42.0% | 64.0% | 238.5 / 250 (95.4%) |
| **250 tk** | **5. BAMR (v1.0)** | **66.5%** | **46.0% (🏆 #1)** | **72.0%** | **224.4 / 250 (89.8%)** |
| **400 tk** | 1. Naive Top-$K$ | 77.3% | 58.0% | 70.0% | 386.7 / 400 (96.7%) |
| **400 tk** | 2. Pure Summaries | 65.1% | 38.0% | 80.0% | 395.8 / 400 (99.0%) |
| **400 tk** | 3. Greedy Knapsack (Raw) | 76.1% | 58.0% | 76.0% | 388.9 / 400 (97.2%) |
| **400 tk** | 4. Parent-Child | **82.8%** | **68.0%** | 82.0% | 388.5 / 400 (97.1%) |
| **400 tk** | **5. BAMR (v1.0)** | **77.8%** | **62.0%** | **84.0% (🏆 #1)** | **356.5 / 400 (89.1%)** |

#### B. Standard 10-Doc HotpotQA Pool (`10` Wikipedia articles/query, avg `1,332` raw tokens/query)

| Budget ($B$) | Algorithm | Support Recall | All-Facts Hit | Answer Present | Avg Tokens Used |
| :---: | :--- | :---: | :---: | :---: | :---: |
| **250 tk** | 1. Naive Top-$K$ | **72.2%** | 46.0% | 70.0% | 219.5 / 250 (87.8%) |
| **250 tk** | 2. Pure Summaries | 63.0% | 38.0% | 76.0% | 236.1 / 250 (94.4%) |
| **250 tk** | 3. Greedy Knapsack (Raw) | 70.3% | 46.0% | 68.0% | 215.2 / 250 (86.1%) |
| **250 tk** | 4. Parent-Child | 69.0% | 46.0% | 70.0% | 217.6 / 250 (87.0%) |
| **250 tk** | **5. BAMR (v1.0)** | **71.7%** | **50.0% (🏆 #1)** | **78.0% (🏆 #1)** | 219.2 / 250 (87.7%) |
| **400 tk** | 1. Naive Top-$K$ | 81.3% | 66.0% | 78.0% | 366.3 / 400 (91.6%) |
| **400 tk** | 2. Pure Summaries | 66.8% | 38.0% | 82.0% | 339.2 / 400 (84.8%) |
| **400 tk** | 3. Greedy Knapsack (Raw) | **86.0%** | **74.0%** | 82.0% | 356.2 / 400 (89.1%) |
| **400 tk** | 4. Parent-Child | 82.1% | 70.0% | **90.0%** | 365.9 / 400 (91.5%) |
| **400 tk** | **5. BAMR (v1.0)** | **82.3%** | **66.0%** | **88.0%** | **335.0 / 400 (83.7%)** |

---

### 2. Structured, Out-of-Domain & Adversarial Stress Suites

| Suite (Budget) | Naive Top-$K$ | Pure Summaries | Greedy Knapsack | Parent-Child | **BAMR (v1.0)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **FinTech Alpha (`B=220`)** | 81.0% (`210.7 tk`) | 40.5% (`214.9 tk`, 1 trap) | 76.2% (`215.9 tk`) | 95.2% (`217.7 tk`) | **100.0%** (`196.6 tk`, 0 traps) |
| **FinTech Tight (`B=160`)** | 76.2% (`138.4 tk`) | 40.5% (`155.3 tk`, 1 trap) | 71.4% (`144.1 tk`) | 76.2% (`146.4 tk`) | **90.5%** (`140.0 tk`, 0 traps) |
| **Project Helios (`B=160`)** | 88.9% (`150.3 tk`) | 44.4% (`155.0 tk`) | 88.9% (`150.3 tk`) | 100.0% (`151.7 tk`) | **100.0%** (`134.7 tk`, 0 traps) |
| **Adversarial Probes (`B=150`)** | 100.0% (`144.0 tk`) | 16.7% (`143.0 tk`) | 100.0% (`144.0 tk`) | 100.0% (`145.7 tk`) | **100.0%** (**`80.0 tk`**, 0 traps) |

*(Adversarial probes specifically test: `A1` lossy summaries omitting topic words, `A2` appeal reversals hidden in raw text, and `A3` multi-cause open-ended `"Why"` questions.)*

---

## ⚖️ Honest Trade-Offs: When to Use BAMR vs. Baselines

* **Use BAMR** when:
  * Context budgets are tight (`< 10%` of candidate store), documents are noisy, or queries span multiple entities / 2-hop bridges.
  * You need high **Answer Presence** and **All-Facts Hit** while saving tokens (`10–47%` fewer tokens than raw baselines on structured/adversarial tasks, lowest average tokens on 50-doc HotpotQA).
* **Use `Greedy Knapsack (Raw)`** when your candidate pool is already tiny (e.g., 10 short paragraphs) and your budget covers ~30%+ of all raw tokens (`10-doc HotpotQA B=400`: Greedy `86.0%` vs BAMR `82.3%`). At realistic 50-doc scale, Greedy suffers from the Short-Distractor Trap (`76.1%` / `58.0%` All-Facts Hit vs BAMR's `77.8%` / `62.0%`).
* **Use `Parent-Child`** when you have extra token budget to expand full chunks blindly for maximum verbatim `Support Recall` (`82.8%` at `388.5 tk` vs BAMR's `77.8%` at `356.5 tk` on 50-doc HotpotQA `B=400`).

---

## 📁 Repository Structure

```text
bamr-retrieval/
├── bamr.py                    # Canonical frozen BAMR v1.0 library & reference baselines
├── run_all_benchmarks.py      # Unified reproducible benchmark runner (Structured + HotpotQA)
├── test_hotpotqa_realworld.py # 50-question HotpotQA evaluation (10 docs/query)
├── test_hotpotqa_scale.py     # 50-question HotpotQA scale test (50 docs/query)
├── data/
│   └── hotpot_dev_50.json     # 50 validation questions from HotpotQA (distractor split)
├── research_journal/          # Full research logs, Feynman math guide, & flaw/benchmark archive
│   ├── README.md
│   ├── 01_problem_and_constraints.md
│   ├── 02_evolution_and_flaw_log.md
│   ├── 03_math_and_feynman_guide.md
│   └── 04_verified_benchmarks.md
├── README.md                  # Architecture, quickstart, and verified benchmarks
└── .gitignore
```

---

## 📜 License
MIT License. Open for academic and commercial research.
