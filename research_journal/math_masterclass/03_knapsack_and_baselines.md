# 03. The 0–1 Knapsack Problem & All 4 Baselines

> **Code connection:** `retrieve_top_k`, `retrieve_pure_summaries`, `retrieve_greedy_knapsack_raw`, and `retrieve_parent_child` in [bamr.py](file:///E:/bamr_experiment/bamr.py#L541-L602)

---

## 1. The Problem Before the Formula

Once `SoftBM25` scores every document $i \in \{1, \dots, N\}$, we face a **budget problem**:
* Each document $i$ has a relevance score $v_i$ and a token cost $w_i$.
* The AI context window has a strict token budget $B$.
* **Goal:** Pick a subset of documents $S$ maximizing total value without overflowing $B$:

$$\max_{x \in \{0, 1\}^N} \sum_{i=1}^{N} v_i\, x_i \quad \text{subject to} \quad \sum_{i=1}^{N} w_i\, x_i \le B$$

---

## 2. First-Principles Derivation: Dantzig's Greedy Knapsack (1957)

How do you solve a 0–1 Knapsack fast without checking all $2^N$ combinations?

George Dantzig asked: *"What if I were allowed to take **fractions** of an item (like pouring gold dust instead of whole gold bars)?"*
If you can take fractions $x_i \in [0, 1]$, the optimal strategy is **100% mathematically exact**:
* Every item gives $\frac{v_i}{w_i}$ **value per pound** (or relevance per token).
* Sort items from highest **density** $\frac{v_i}{w_i}$ to lowest, and pack until the bag is full!

For whole (0–1) text chunks (`x_i` must be `0` or `1`, we can't cut a paragraph mid-sentence blindly), **Greedy Knapsack** adapts Dantzig's rule: sort by $\frac{v_i}{w_i}$ descending and skip any chunk that doesn't fit in remaining budget.

---

## 3. Exact Mathematical Equations of All 4 Baselines

Let $c_i$ be document $i$'s **raw text** (cost $|c_i|$ tokens), and $u_i$ be its **compact summary** (cost $|u_i|$ tokens).

### Baseline 1: Naive Top-$K$ (`retrieve_top_k`)
Ranks by raw relevance $v_i^{\text{raw}} = \text{SoftBM25}(Q, c_i)$, taking full raw chunks:
$$\text{Priority}_{\text{Top-}K}(i) = \text{SoftBM25}(Q, c_i), \quad \text{Cost}(i) = |c_i|, \quad \text{Output Tier} = \text{RAW}$$

### Baseline 2: Pure Summaries (`retrieve_pure_summaries`)
Ranks by summary relevance $v_i^{\text{sum}} = \text{SoftBM25}(Q, u_i)$, taking summaries only:
$$\text{Priority}_{\text{PureSum}}(i) = \text{SoftBM25}(Q, u_i), \quad \text{Cost}(i) = |u_i|, \quad \text{Output Tier} = \text{SUMMARY}$$

### Baseline 3: Greedy Knapsack Raw (`retrieve_greedy_knapsack_raw`)
Ranks by value-per-token density on raw text:
$$\text{Priority}_{\text{Greedy}}(i) = \frac{\text{SoftBM25}(Q, c_i)}{\max(1, |c_i|)}, \quad \text{Cost}(i) = |c_i|, \quad \text{Output Tier} = \text{RAW}$$

### Baseline 4: Parent-Child (`retrieve_parent_child`)
Searches over compact summaries, then blindly expands every hit to its full raw parent:
$$\text{Priority}_{\text{ParentChild}}(i) = \text{SoftBM25}(Q, u_i), \quad \text{Cost}(i) = |c_i|, \quad \text{Output Tier} = \text{RAW}$$

---

## 4. Every Sign & Symbol Decoded

| Symbol | Meaning |
| :---: | :--- |
| $x_i \in \{0, 1\}$ | Binary decision variable: $x_i = 1$ means include document $i$, $x_i = 0$ means leave it out. |
| $\{0, 1\}^N$ | The space of all $N$-length vectors of zeros and ones (one decision per document). |
| $v_i$ | Value (relevance score) of document $i$. |
| $w_i$ | Weight (token cost) of document $i$. |
| $c_i,\; \|c_i\|$ | Full raw text of document $i$, and its token count (`raw_tokens`). |
| $u_i,\; \|u_i\|$ | Compact summary of document $i$, and its token count (`summary_tokens`). |
| $B$ | Strict context-window token budget (`budget`). |
| $\sum_{i=1}^N (\cdot) \le B$ | Hard constraint: total tokens of all selected items cannot exceed $B$. |

---

## 5. Mathematical Proof of the "Short-Distractor Trap" (Why Greedy Fails at Scale!)

Look at Baseline 3's fraction: $\frac{\text{SoftBM25}(Q, c_i)}{|c_i|}$.
Suppose inside a 50-document corpus at $B = 250$:
* **True Needle $d^*$** (holds the 2023 fine): $\text{BM25} = 6.0$, length $|c^*| = 90$ tokens $\implies$ Density $= \frac{6.0}{90} = \mathbf{0.067}$.
* **Short Fluff Memo $d_{\text{junk}}$** (mentions `"2023"` and `"Alpha"` in a 20-token memo): $\text{BM25} = 2.0$, length $|c_{\text{junk}}| = 20$ tokens $\implies$ Density $= \frac{2.0}{20} = \mathbf{0.100}$!

Because $0.100 > 0.067$, **Greedy Knapsack ranks the 20-token junk memo ABOVE the 90-token needle**!
This exact theorem happened in real life on our **50-doc HotpotQA benchmark (`B = 400`)**:
* On small 10-doc pools, Greedy led (`86.0%` Support Recall).
* When scaled to 50 Wikipedia articles (`6,870` tokens), short irrelevant paragraphs dominated $\frac{\text{Score}}{|c_i|}$, dropping Greedy down to **`76.1%` Support Recall / `58.0%` All-Facts Hit** (beaten by BAMR's `77.8%` / `62.0%` / `84.0%` Answer Present)!

---

## 6. Feynman-Style Everyday Example

Imagine packing a **5 kg carry-on bag** ($B$) for a winter trip:
* **Top-$K$:** Grabs your winter coat (2 kg), boots (2 kg), and snow pants (1 kg)—5 kg full! Leaves behind your passport, phone charger, and socks.
* **Pure Summaries:** Packs only photos of your clothes—0.1 kg, super light, **useless when it snows!**
* **Greedy Knapsack:** Divides usefulness by weight, so a **5-gram toothpick** scores huge (`useful / 0.005 kg`) and fills your bag with 100 tiny trinkets instead of your heavy coat!
* **Parent-Child:** Looks at a tiny index card of your closet, then shoves the entire heavy winter wardrobe box into the bag—even for items you didn't need in full!
