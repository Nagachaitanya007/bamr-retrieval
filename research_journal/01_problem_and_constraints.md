# 01. Original Problem Statement & Constraints

## 1. The Origin Story (Intuition Before Math)

BAMR began from a simple practical observation about AI memory and Retrieval-Augmented Generation (RAG):

> **Problem:** An AI needs to answer a question using facts scattered across a large memory store, but it has a strict context-token budget $B$.
>
> **Goal:** Select enough relevant, reliable evidence to answer correctly while using fewer tokens than standard baselines.
>
> **Original Hypothesis:** Retrieve compact memories first, identify missing answer requirements, and selectively retrieve original records without exceeding the budget.

---

## 2. Why Standard Retrieval Algorithms Struggle

Imagine packing a backpack with a strict weight limit $B$:

| Strategy | How It Packs the Backpack | Where It Fails |
| :--- | :--- | :--- |
| **Naive Top-$K$** | Grabs the heaviest full folders in relevance order until the backpack is full. | Wastes 70–85% of budget on boilerplate around a 10-word fact; gets fooled by high-keyword decoys and runs out of space before reaching Hop 2 or 3. |
| **Pure Summaries** | Packs only tiny 1-line sticky notes. | Fits many topics cheaply, but loses exact numbers, names, qualifiers, and appeals (*"issued substantial fines"* instead of *"$4.35 million"*). |
| **Greedy Knapsack (0–1)** | Ranks full chunks by $\frac{\text{Relevance}}{\text{Tokens}}$ and packs greedily. | Falls into the **Short-Distractor Trap** in noisy corpora: short, mediocre memos have tiny denominators and crowd out longer documents holding real answers. |
| **Parent-Child** | Searches small digests, then blindly expands every hit to its full parent text. | All-or-nothing: even when a digest *already* answers a simple fact (*"founded in 2017"*), it still pays full raw cost for every single hit. |

---

## 3. Hard Design Constraints

To ensure BAMR was a genuine, standalone retrieval algorithm—and not a fragile demo or an expensive LLM wrapper—we locked in **five strict constraints**:

1. **Zero Oracle Shortcuts:** The retriever must receive **only** `(query, corpus, budget)`. No `needs_raw` booleans, no ground-truth strings inside the retriever, no `is_unanswerable` flags, and no per-question `if/else` branching.
2. **Zero LLM Calls During Retrieval:** No calling GPT/Claude/Nova to read documents or judge gaps during selection. All decisions must run deterministically in pure Python in milliseconds.
3. **Zero External Dependencies in Core:** Pure Python standard library (`bamr.py`) so anyone can run or embed it anywhere.
4. **Fair Baseline Sharing:** Every baseline (`Top-K`, `Pure Summaries`, `Greedy Knapsack`, `Parent-Child`) must use the **exact same** search scorer (`SoftBM25Searcher`) and token counter (`count_tokens`).
5. **Generalization Beyond One Story:** Must hold up across out-of-domain corpora, adversarial failure probes, and real human-written Wikipedia multi-hop questions (**HotpotQA**).

---

## 4. The Core Formulation (Feynman Explanation)

### The Sticky-Note & Filing-Cabinet Analogy
Suppose you are an investigator with only **3 minutes to read** ($B$ tokens) before answering a 3-part question to a judge:
1. Every case file in the cabinet has a **20-token sticky note** (`summary`) taped to the front and a **70-to-200-token full folder** (`raw_text`) inside.
2. Reading sticky notes is cheap—you can scan 5 or 6 files in seconds to see the big picture.
3. When a sticky note *already* gives an exact verified answer (e.g., *"Founded in 2017 in Zurich"*), opening the thick folder adds **zero new truth**—so you keep the sticky note!
4. When a sticky note is vague (*"issued substantial fines"*), hedged (*"reports suggested..."*), or missing details that the full folder secretly matches (`HiddenClue`), you pay the **extra** reading time (`raw_tokens - summary_tokens`) to open **only** that folder.

Mathematically, instead of a binary choice $x_i \in \{0, 1\}$ per document (`skip` or `take raw`), BAMR solves a **Mixed-Resolution Multiple-Choice Knapsack** problem where every document $i$ has three states $x_i \in \{0, 1, 2\}$:
* $x_i = 0$: Skip ($0$ tokens)
* $x_i = 1$: Keep Tier-1 Digest $u_i$ ($|u_i|$ tokens)
* $x_i = 2$: Upgrade to Tier-2 Raw Record $c_i$ ($|c_i|$ tokens, marginal upgrade cost $\Delta_i = |c_i| - |u_i|$)

$$\max_{x \in \{0,1,2\}^N} \sum_{k=1}^{m} \mathbb{I}\big(\text{Requirement } r_k \text{ is grounded in } S(x)\big) \quad \text{s.t.} \quad \sum_{i=1}^{N} \text{cost}(x_i) \le B$$
