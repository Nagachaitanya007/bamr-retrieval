# BAMR Research Journal

> **Chronological Lab Notebook, Mathematical Foundations (Feynman-Style), Flaw Analysis, and Verified Benchmarks for Budget-Aware Multi-Resolution Retrieval (`BAMR`).**

---

## Chapters

1. **[01_problem_and_constraints.md](01_problem_and_constraints.md)** — The original problem statement, strict constraints (zero-oracle, zero-LLM, strict token budget), and why existing paradigms (`Top-K`, `Pure Summaries`, `Greedy Knapsack`, `Parent-Child`) fall short.
2. **[02_evolution_and_flaw_log.md](02_evolution_and_flaw_log.md)** — Complete chronological engineering log from `v1`–`v5` oracle audits through `v6`, `v7`, `v8`, real-world HotpotQA contact, `v9`/`v1.0`, and the reviewer ablation (`v2 Math-Up` vs `v1.0`)—recording every flaw each step exposed and how it was fixed.
3. **[03_math_and_feynman_guide.md](03_math_and_feynman_guide.md)** — High-level overview of BAMR's equations paired with Feynman explanations.
4. **[04_verified_benchmarks.md](04_verified_benchmarks.md)** — Complete archive of verified experimental tables across Structured/Adversarial suites, 50-question HotpotQA (10-doc and 50-doc scale), Reviewer Ablations, Raw-Only Auto-Digest tests, and the local 10-microservice `mesh-mcp` integration.
5. **[math_masterclass/00_index.md](math_masterclass/00_index.md)** — **10-part First-Principles Math Masterclass** (one `.md` file per concept: Information Theory, BM25, Knapsack & Baselines, MCKP, Submodular Survey, Epistemic Sufficiency & `HiddenClue`, Bridge & Certified Halt, TextRank + MMR, and Pen-and-Paper Worked Examples, with every symbol decoded).
