# 02. Okapi BM25 & `SoftBM25Searcher`

> **Code connection:** `SoftBM25Searcher._term_score` and `score` in [bamr.py](file:///E:/bamr_experiment/bamr.py#L89-L138)

---

## 1. The Two Flaws in Plain TF-IDF

In Module 01, we saw plain $\text{TF-IDF} = \sum f(w, d)\cdot \text{IDF}(w)$. In real search engines, plain TF-IDF fails in two classic ways:

1. **Spam / Repetition Trap (Linear TF fails):**
   If Doc A mentions `"penalty"` **100 times** (spam or table of contents) and never mentions `"FinTech Alpha"`, should `"penalty"` be worth **100x** more than mentioning `"penalty"` **once**?
   No! Seeing `"penalty"` 1 $\to$ 2 times confirms the doc is genuinely about penalties. Seeing it 50 $\to$ 51 times adds almost zero new evidence (**diminishing returns / saturation**).
2. **Long-Document Bias:**
   A 500-word report naturally contains words 5x more often than a 50-word memo just by being longer—not because it is more focused on the question.

In the 1990s, Stephen Robertson and Karen Spärck Jones solved both problems in **Okapi BM25** ("Best Matching 25")—still the gold-standard lexical retriever today.

---

## 2. First-Principles Derivation of Okapi BM25

### Step 1: Saturating Curve for Term Frequency (`k1`)
We want a curve $g(f)$ where:
* $g(0) = 0$ (word absent $\to$ score $0$).
* $g(1) = 1$ (clean unit baseline when word appears once).
* As $f \to \infty$, $g(f)$ **flattens out** to a hard ceiling $(k_1 + 1)$ instead of exploding to infinity!

Take the classic Michaelis–Menten / hyperbolic saturation curve from chemistry and economics:
$$g(f) = \frac{f \cdot (k_1 + 1)}{f + k_1}$$

Test it with standard $k_1 = 1.5$:
* $f = 0 \implies \frac{0}{1.5} = 0$
* $f = 1 \implies \frac{1 \times 2.5}{1 + 1.5} = 1.00$
* $f = 2 \implies \frac{2 \times 2.5}{2 + 1.5} = 1.43$ *(not $2.0$!)*
* $f = 5 \implies \frac{5 \times 2.5}{5 + 1.5} = 1.92$
* $f = 100 \implies \frac{100 \times 2.5}{100 + 1.5} = 2.46$ *(hard ceiling is $k_1 + 1 = 2.5$!)*

Even if someone spams `"penalty"` 1,000 times, they can **never** earn more than $2.5\times$ a single occurrence!

### Step 2: Document Length Normalization (`b`)
How do we punish a doc only if it is *unusually long* compared to the average document length $\bar{L}$?
Define the **length ratio** $\frac{|d|}{\bar{L}}$:
* If $|d| = \bar{L}$ (average length): ratio $= 1.0$ (no penalty, no boost).
* If $|d| = 2\bar{L}$ (twice as long): ratio $= 2.0$.
* If $|d| = 0.5\bar{L}$ (half as long): ratio $= 0.5$.

Instead of scaling `k1` by the full ratio (which can penalize long docs too aggressively), blend $1.0$ (no normalization) and $\frac{|d|}{\bar{L}}$ (full normalization) using knob $b \in [0, 1]$:

$$B_{\text{norm}}(d) = (1 - b) + b \cdot \frac{|d|}{\bar{L}}$$

Standard $b = 0.75$ gives a $75\%$ length adjustment. Multiply $k_1$ by $B_{\text{norm}}(d)$ in the denominator:

$$\text{BM25}(Q, d) = \sum_{w \in Q} \text{IDF}(w) \cdot \frac{f(w, d) \cdot (k_1 + 1)}{f(w, d) + k_1 \cdot \left(1 - b + b \cdot \frac{|d|}{\bar{L}}\right)}$$

Look at what happens when a document is twice as long ($\frac{|d|}{\bar{L}} = 2$): $B_{\text{norm}} = 0.25 + 0.75(2) = 1.75$, raising the denominator so one stray mention in a giant document earns *less* than one focused mention in a crisp memo!

### Step 3: Extending BM25 to `SoftBM25` (Fixing Exact-Word Brittleness)
Standard BM25 has one weakness: `"penalty"` and `"fines"` score **zero** overlap!
In `SoftBM25Searcher` (`bamr.py` lines 128–137):
1. All words are normalized via `light_stem(w)` (`"fines"` $\to$ `"fine"`, `"founded"` $\to$ `"found"`), keeping compound designators like `"series_b"` intact.
2. If query term $w$ is absent from $d$, check its domain-general concept synonyms $\text{Syn}(w)$ and take the best match discounted by $0.65$:

$$\text{SoftBM25}(Q, d) = \sum_{w \in Q} \begin{cases} \text{term\_score}(w, d) & \text{if } f(w, d) > 0 \\ 0.65 \cdot \max_{s \in \text{Syn}(w)} \text{term\_score}(s, d) & \text{if } f(w, d) = 0 \end{cases}$$

---

## 3. Every Sign & Symbol Decoded

| Symbol | Meaning |
| :---: | :--- |
| $Q$ | Set/sequence of stemmed content tokens in the user's query (`content_tokens(query)`). |
| $d$ | A single document (either its `summary` or `raw_text`, depending on which index we score). |
| $f(w, d)$ | Count of word $w$ inside document $d$ (`tf[term]`). |
| $\|d\|$ | Total number of content tokens in document $d$ (`dl`). |
| $\bar{L}$ | Average document length across all documents in the corpus (`avg_dl`). |
| $k_1$ | **Saturation constant** (`1.5`). Controls how quickly extra word repetitions stop adding score; max TF multiplier is $k_1 + 1 = 2.5$. |
| $b$ | **Length normalization slope** (`0.75`). $b=0$ ignores length; $b=1$ normalizes completely by length. |
| $\text{IDF}(w)$ | Rarity weight of word $w$ from Module 01. |
| $\text{Syn}(w)$ | Symmetric concept neighbors of $w$ (e.g., `{"penalty", "fine", "sanction", "forfeiture"}`). |
| $0.65$ | Synonym discount factor—exact matches beat synonyms ($1.0 > 0.65$), while synonyms still prevent zero-score misses. |

---

## 4. Feynman-Style Everyday Example

Imagine grading **how well a chef's recipe matches "spicy tomato pasta"**:
* **Saturation ($k_1$):** Saying *"tomato"* once proves it's a tomato pasta (`1.0` point). Saying *"tomato"* twice is a bit clearer (`1.43` points). Writing *"tomato, tomato, tomato..."* 100 times on the page does **not** make it 100x more tomato-y—it hits a ceiling of `2.5`!
* **Length normalization ($b$):** Finding `"spicy"` once in a 10-line recipe card means spice is central. Finding `"spicy"` once inside a 10-page cookbook chapter probably means it's just a passing footnote!
* **Soft bridge ($0.65$):** If the recipe says `"chili"` instead of `"spicy"`, you don't throw it in the trash—you give it 65% partial credit!

---

## 5. Real-World Example (Wikipedia HotpotQA)

Consider HotpotQA question: *"Which investment firm led FinTech Alpha's Series B?"*
* A 12-word summary says: `"FinTech Alpha closed a major Series B round..."`
* A 200-word annual engineering report mentions `"FinTech Alpha"` once in the footer.

Even if both mention `"FinTech Alpha"` once, BM25 length normalization ($b = 0.75$) gives the 12-word focused document a **significantly higher score** than the 200-word report, because $|d| / \bar{L}$ is small for the memo and huge for the report!
