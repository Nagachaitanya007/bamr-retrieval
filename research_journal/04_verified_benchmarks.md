# 04. Verified Benchmarks & Experimental Archive

All benchmarks below were executed directly in this repository with **zero oracle hints** and shared `SoftBM25Searcher` across every baseline.

---

## 1. Real-World Multi-Hop QA: HotpotQA (50 Wikipedia Validation Questions)

Corpus uses real Wikipedia paragraphs (`avg 1,331.9 raw tokens / 349.9 Lead-1 summary tokens` per 10-doc question; `~6,870 raw / ~1,780 summary tokens` per 50-doc question).

### A. 50-Doc Realistic Scale Pool (`50` Wikipedia Articles / Query)

| Budget ($B$) | Algorithm | Support Recall | All-Facts Hit | Answer Present | Avg Tokens Used |
| :---: | :--- | :---: | :---: | :---: | :---: |
| **250 tk** | 1. Naive Top-$K$ | **68.1%** | 38.0% | 64.0% | 238.4 / 250 (95.4%) |
| **250 tk** | 2. Pure Summaries | 61.0% | 34.0% | **74.0%** | 245.5 / 250 (98.2%) |
| **250 tk** | 3. Greedy Knapsack (Raw) | 65.0% | 42.0% | 60.0% | 237.4 / 250 (95.0%) |
| **250 tk** | 4. Parent-Child | 66.5% | 42.0% | 64.0% | 238.5 / 250 (95.4%) |
| **250 tk** | **5. BAMR (`v1.0`)** | **66.5%** | **46.0% (#1)** | **72.0%** | **224.4 / 250 (89.8%)** |
| **400 tk** | 1. Naive Top-$K$ | 77.3% | 58.0% | 70.0% | 386.7 / 400 (96.7%) |
| **400 tk** | 2. Pure Summaries | 65.1% | 38.0% | 80.0% | 395.8 / 400 (99.0%) |
| **400 tk** | 3. Greedy Knapsack (Raw) | 76.1% | 58.0% | 76.0% | 388.9 / 400 (97.2%) |
| **400 tk** | 4. Parent-Child | **82.8%** | **68.0%** | 82.0% | 388.5 / 400 (97.1%) |
| **400 tk** | **5. BAMR (`v1.0`)** | **77.8%** | **62.0%** | **84.0% (#1)** | **356.5 / 400 (89.1%)** |

### B. Standard 10-Doc HotpotQA Pool (`10` Wikipedia Articles / Query)

| Budget ($B$) | Algorithm | Support Recall | All-Facts Hit | Answer Present | Avg Tokens Used |
| :---: | :--- | :---: | :---: | :---: | :---: |
| **250 tk** | 1. Naive Top-$K$ | **72.2%** | 46.0% | 70.0% | 219.5 / 250 (87.8%) |
| **250 tk** | 2. Pure Summaries | 63.0% | 38.0% | 76.0% | 236.1 / 250 (94.4%) |
| **250 tk** | 3. Greedy Knapsack (Raw) | 70.3% | 46.0% | 68.0% | 215.2 / 250 (86.1%) |
| **250 tk** | 4. Parent-Child | 69.0% | 46.0% | 70.0% | 217.6 / 250 (87.0%) |
| **250 tk** | **5. BAMR (`v1.0`)** | **71.7%** | **50.0% (#1)** | **78.0% (#1)** | 219.2 / 250 (87.7%) |
| **400 tk** | 1. Naive Top-$K$ | 81.3% | 66.0% | 78.0% | 366.3 / 400 (91.6%) |
| **400 tk** | 2. Pure Summaries | 66.8% | 38.0% | 82.0% | 339.2 / 400 (84.8%) |
| **400 tk** | 3. Greedy Knapsack (Raw) | **86.0%** | **74.0%** | 82.0% | 356.2 / 400 (89.1%) |
| **400 tk** | 4. Parent-Child | 82.1% | 70.0% | **90.0%** | 365.9 / 400 (91.5%) |
| **400 tk** | **5. BAMR (`v1.0`)** | **82.3%** | **66.0%** | **88.0%** | **335.0 / 400 (83.7%)** |

---

## 2. Structured, Out-of-Domain & Adversarial Stress Suites

| Suite (Budget) | Naive Top-$K$ | Pure Summaries | Greedy Knapsack | Parent-Child | **BAMR (`v1.0`)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **FinTech Alpha (`B=220`)** | 81.0% (`210.7 tk`) | 40.5% (`214.9 tk`, 1 trap) | 76.2% (`215.9 tk`) | 95.2% (`217.7 tk`) | **100.0%** (`196.6 tk`, 0 traps) |
| **FinTech Tight (`B=160`)** | 76.2% (`138.4 tk`) | 40.5% (`155.3 tk`, 1 trap) | 71.4% (`144.1 tk`) | 76.2% (`146.4 tk`) | **90.5%** (`140.0 tk`, 0 traps) |
| **Project Helios (`B=160`)** | 88.9% (`150.3 tk`) | 44.4% (`155.0 tk`) | 88.9% (`150.3 tk`) | 100.0% (`151.7 tk`) | **100.0%** (`134.7 tk`, 0 traps) |
| **Adversarial Probes (`B=150`)** | 100.0% (`144.0 tk`) | 16.7% (`143.0 tk`) | 100.0% (`144.0 tk`) | 100.0% (`145.7 tk`) | **100.0%** (**`80.0 tk`**, 0 traps) |

---

## 3. Raw-Only Auto-Digest Benchmark (`run_all_benchmarks.py --raw-only`)

All pre-written summaries deleted; `prepare_corpus()` auto-synthesized digests using **Position-Weighted TextRank + MMR**:

| Suite (`Budget`) | Naive Top-$K$ | Greedy Knapsack | Parent-Child (Auto-Digest) | **BAMR (`v1.0` Auto-Digest)** |
| :--- | :---: | :---: | :---: | :---: |
| **FinTech Alpha (`B=220`)** | 81.0% (`210.7 tk`) | 76.2% (`215.9 tk`) | **90.5%** (`213.0 tk`) | 76.2% (`211.6 tk`) |
| **FinTech Tight (`B=160`)** | **76.2%** (`138.4 tk`) | 71.4% (`144.1 tk`) | **76.2%** (`139.6 tk`) | **76.2%** (`149.3 tk`) |
| **Project Helios (`B=160`)** | 88.9% (`150.3 tk`) | 88.9% (`150.3 tk`) | 88.9% (`150.3 tk`) | **100.0%** (`153.0 tk`) |
| **Adversarial Probes (`B=150`)** | 100.0% (`144.0 tk`) | 100.0% (`144.0 tk`) | 100.0% (`144.0 tk`) | **100.0%** (**`65.0 tk`**) |
| **10-Doc HotpotQA (`B=400`)** | 81.3% / 66% / 78% | **86.0% / 74%** / 82% | 73.1% / 58% / 78% | 73.0% / 50% / **84.0% Ans** (`329.9 tk`) |
| **50-Doc HotpotQA (`B=400`)** | **77.3% / 58%** / 70% | 76.1% / 58% / 76% | 70.8% / 52% / 74% | 71.4% / 48% / **78.0% Ans** (`346.9 tk`) |

---

## 4. Reviewer Ablation: Why `v1.0` (Explicit Survey) Beat `v2` (Dynamic Switching)

Tested in `bamr_math_v2_test.py` (with Lead-1 summaries on HotpotQA):

| HotpotQA Setup | **BAMR `v1.0` (Frozen)** | `v2` (Dynamic Switch + RM3) |
| :--- | :---: | :---: |
| **10 docs, `B=250`** | **71.7% Sup / 50.0% All / 78.0% Ans** (`219.2 tk`) | 68.2% / 46.0% / 64.0% (`195.6 tk`) |
| **10 docs, `B=400`** | **82.3% / 66.0% / 88.0%** (`335.0 tk`) | 73.8% / 54.0% / 70.0% (`288.1 tk`) |
| **50 docs, `B=250`** | **66.5% / 46.0% / 72.0%** (`224.4 tk`) | 63.1% / 42.0% / 60.0% (`208.1 tk`) |
| **50 docs, `B=400`** | **77.8% / 62.0% / 84.0%** (`356.5 tk`) | 72.4% / 52.0% / 68.0% (`313.5 tk`) |

---

## 5. Applied Integration Test: `mesh-mcp` + BAMR (10 Local Microservices)

Evaluated locally (`E:\bamr_mesh_local_test\run_local_demo.py`) using `mesh-mcp`'s Tree-Sitter/AST indexer across 10 polyglot microservices (`Order.tax_amount`: `34` nodes, `50` edges, `6` affected services, `218` tokens unbudgeted):

| Budget | Strategy | Tokens Used | Services Visible | Uncertain (`HEURISTIC`) Snippets |
| :---: | :--- | :---: | :---: | :---: |
| **115 tk** | Naive Truncated `mesh-mcp` | 103 / 115 | 3/6 (**50.0%**) | 2/2 (100.0%) |
| **115 tk** | Pure Digests Only | 42 / 115 | 6/6 (100.0%) | 0/2 (**0.0%**) |
| **115 tk** | **`mesh-mcp` + BAMR** | **92 / 115** | **6/6 (100.0%)** | **2/2 (100.0%)** |
| **145 tk** | Naive Truncated `mesh-mcp` | 144 / 145 | 4/6 (**66.7%**) | 2/2 (100.0%) |
| **145 tk** | Pure Digests Only | 42 / 145 | 6/6 (100.0%) | 0/2 (**0.0%**) |
| **145 tk** | **`mesh-mcp` + BAMR** | **122 / 145** | **6/6 (100.0%)** | **2/2 (100.0%)** |
