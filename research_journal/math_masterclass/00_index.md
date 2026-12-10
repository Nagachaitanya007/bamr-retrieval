# BAMR Math Masterclass: First-Principles Curriculum

> **Goal:** Master every single mathematical formula behind **BAMR** and all **4 baseline algorithms** (`Naive Top-K`, `Pure Summaries`, `Greedy Knapsack`, `Parent-Child`)—starting from simple counting, probability, linear algebra, and optimization—so nothing feels like magic.

---

## How Every Module Is Structured
Every file in this curriculum follows the same 5-part learning template:
1. **The Problem Before the Formula** (why simple counting breaks).
2. **First-Principles Derivation** (building the equation step by step until it clicks).
3. **Every Sign & Symbol Decoded** (a table explaining *every single letter, subscript, operator, and constant* in the formula).
4. **Feynman-Style Everyday Example** (no jargon, crystal-clear mental model).
5. **Real-World Example + Exact Code Mapping** in [bamr.py](file:///E:/bamr_experiment/bamr.py).

---

## Reading Order (One Concept Per File)

| # | Concept File | Core Math You Will Master | Where in `bamr.py` |
| :---: | :--- | :--- | :--- |
| **00** | [00_prerequisites_bootcamp.md](00_prerequisites_bootcamp.md) | **Start Here (Zero-to-One Bootcamp):** $\sum$, ratios, $\ln(x)$, probability, sets/logic, grids/random walks, ML habits | Foundation for all modules |
| **01** | [01_tf_idf_and_information_theory.md](01_tf_idf_and_information_theory.md) | Term Frequency, Shannon Surprise ($-\log P(w)$), Robertson–Sparck Jones IDF | `SoftBM25Searcher.__init__` |
| **02** | [02_okapi_bm25_and_soft_bm25.md](02_okapi_bm25_and_soft_bm25.md) | TF Saturation ($k_1$), Length Normalization ($b$), Soft Concept Bridging ($0.65$) | `SoftBM25Searcher.score` |
| **03** | [03_knapsack_and_baselines.md](03_knapsack_and_baselines.md) | 0–1 Knapsack, Dantzig's Greedy Ratio, Baseline Equations, Short-Distractor Trap | `retrieve_top_k` .. `retrieve_parent_child` |
| **04** | [04_multiple_choice_knapsack_and_marginal_cost.md](04_multiple_choice_knapsack_and_marginal_cost.md) | Multiple-Choice Knapsack ($x_i \in \{0,1,2\}$), Marginal Upgrade Cost ($\Delta_i = \|c_i\| - \|u_i\|$) | `retrieve_bamr` |
| **05** | [05_submodular_coverage_and_entity_consistency.md](05_submodular_coverage_and_entity_consistency.md) | Submodular Diminishing Returns, Survey Gain, Entity Consistency $\alpha(d, E_Q)$ | `compute_entity_consistency`, Phase 1 |
| **06** | [06_epistemic_sufficiency_and_hidden_clue.md](06_epistemic_sufficiency_and_hidden_clue.md) | `focus_ratio`, Epistemic Sufficiency $\sigma$, Visible Gap, `HiddenClue` Residual | `evaluate_clause_in_text`, Phase 2 |
| **07** | [07_bridge_discovery_and_certified_halting.md](07_bridge_discovery_and_certified_halting.md) | 2-Hop Bridge Propagation, Marginal ROI, 4-Lock Certified Halting | `extract_bridge_entities`, Halt Check |
| **08** | [08_textrank_markov_chains_and_mmr.md](08_textrank_markov_chains_and_mmr.md) | Markov Chains, Eigenvectors / Power Iteration ($d=0.85$), Positional Prior, MMR ($\lambda$) | `synthesize_digest` |
| **09** | [09_worked_numerical_walkthrough.md](09_worked_numerical_walkthrough.md) | Complete pen-and-paper numbers from raw text to final selected context | End-to-End Trace |
