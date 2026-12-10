# 01. TF, IDF & Information Theory (How Search Engines Measure "Importance")

> **Code connection:** `SoftBM25Searcher.__init__` in [bamr.py](file:///E:/bamr_experiment/bamr.py#L89-L108)

---

## 1. The Problem Before the Formula

Suppose you have 1,000 company documents and a user asks:
> *"What was FinTech Alpha's regulatory penalty?"*

How does a computer rank which document is most relevant?

### Attempt 1 (Naive Word Counting — Fails!)
Count how many words from the query appear in each document.
* Query words: `["what", "was", "fintech", "alpha", "regulatory", "penalty"]`
* Document A (an HR handbook) contains `"what"` 12 times and `"was"` 30 times $\implies$ score = **42**!
* Document B (the actual legal filing) contains `"fintech"`, `"alpha"`, `"regulatory"`, `"penalty"` once each $\implies$ score = **4**!

Document A beat Document B just because common words appear everywhere.

**Key insight:** Not all words carry the same information. A match on `"the"` or `"was"` tells us almost nothing; a match on `"penalty"` or `"Sequoia"` is rare and informative.

---

## 2. First-Principles Derivation of IDF (From Claude Shannon, 1948)

### Step 1: Probability of Seeing a Word
Suppose our database has $N$ total documents, and word $w$ appears in $\text{df}(w)$ of them ("document frequency").
If you pick a random document from the drawer, the probability that it contains word $w$ is:
$$P(w) = \frac{\text{df}(w)}{N}$$

### Step 2: Turning Probability into "Surprise" (Information Content)
Claude Shannon asked: *"How much information (surprise) do you learn when an event of probability $P$ happens?"*
* If $P(w) = 1$ (word `"the"` is in **100%** of documents), surprise must be **$0$**.
* If two *independent* rare words $w_1$ and $w_2$ both appear together, total surprise should **add** up:
  $$\text{Surprise}(P_1 \cdot P_2) = \text{Surprise}(P_1) + \text{Surprise}(P_2)$$

The **only** smooth mathematical function that turns multiplication into addition *and* equals $0$ when input is $1$ is the **negative logarithm**:
$$\text{IDF}_{\text{basic}}(w) = -\log\big(P(w)\big) = \log\!\left(\frac{N}{\text{df}(w)}\right)$$

Check it with real numbers ($N = 1,000$ documents):
* Common word `"company"` appears in $900$ docs: $\log(1000 / 900) \approx 0.105$ (almost worthless!).
* Rare word `"Sequoia"` appears in $2$ docs: $\log(1000 / 2) \approx 6.21$ (**60x more valuable!**).

### Step 3: Why `bamr.py` Uses Probabilistic IDF (`Robertson–Sparck Jones`)
Plain $\log(N / \text{df})$ has two small edge problems:
1. If $\text{df}(w) = 0$ (division by zero!).
2. If $\text{df}(w) > N/2$, a closely related probabilistic odds formula $\log\frac{N - \text{df}(w)}{\text{df}(w)}$ can turn **negative**, which would actually *subtract* points for matching a query word!

So modern BM25 adds $+0.5$ smoothing and $+1.0$ inside the logarithm (guaranteeing IDF is always strictly $> 0$):

$$\text{IDF}(w) = \ln\!\left(1 + \frac{N - \text{df}(w) + 0.5}{\text{df}(w) + 0.5}\right)$$

---

## 3. Every Sign & Symbol Decoded

| Symbol | Meaning |
| :---: | :--- |
| $w$ | A single stemmed content word (term), e.g. `"penalti"` or `"sequoia"`. |
| $N$ | Total number of documents in the corpus (`self.corpus_size`). |
| $\text{df}(w)$ | **Document Frequency**: how many distinct documents contain word $w$ at least once (`self.df[w]`). |
| $N - \text{df}(w)$ | Number of documents that do **not** contain word $w$. |
| $+ 0.5$ | **Laplace / Bayesian smoothing**: prevents division by $0$ when $\text{df}(w)=0$ or $\text{df}(w)=N$. |
| $\ln(\cdot)$ | Natural logarithm (base $e \approx 2.718$; `math.log` in Python). |
| $1 + (\dots)$ | Ensures the value inside $\ln$ is always $> 1$, so $\text{IDF}(w) > 0$ even for very frequent words! |

And **TF-IDF** simply multiplies **Term Frequency** (how often $w$ appears in *this* document $d$) by **IDF** (how rare $w$ is across *all* documents):

$$\text{TF-IDF}(Q, d) = \sum_{w \in Q} f(w, d) \cdot \text{IDF}(w)$$

* $\sum_{w \in Q}$: Sum across every word $w$ inside query $Q$.
* $f(w, d)$: Raw count of how many times word $w$ appears inside document $d$.

---

## 4. Feynman-Style Everyday Example

Imagine you're trying to find **one specific friend** in a crowded stadium of $1,000$ people, and someone gives you 3 clues:
1. *"He is wearing shoes."* ($\text{df} = 999 / 1000 \implies \text{IDF} \approx 0.001$) — useless clue!
2. *"He has a blue jacket."* ($\text{df} = 80 / 1000 \implies \text{IDF} \approx 2.44$) — helpful!
3. *"He is holding a glowing green umbrella."* ($\text{df} = 1 / 1000 \implies \text{IDF} \approx 6.50$) — **boom, instant match!**

**IDF is literally the math of clue rarity.**

---

## 5. Real-World Example

In an enterprise legal search engine indexing **$N = 40$** corporate documents:
* `"fintech"` appears in `8` docs $\implies \text{IDF} = \ln\big(1 + \frac{40 - 8 + 0.5}{8 + 0.5}\big) = \ln(1 + 3.82) \approx 1.57$
* `"settlement"` appears in `2` docs $\implies \text{IDF} = \ln\big(1 + \frac{40 - 2 + 0.5}{2 + 0.5}\big) = \ln(1 + 15.4) \approx 2.80$
* `"sequoia"` appears in `1` doc $\implies \text{IDF} = \ln\big(1 + \frac{40 - 1 + 0.5}{1 + 0.5}\big) = \ln(1 + 26.33) \approx 3.31$

Now suppose a **bug** appears with plain TF-IDF: what if a 2,000-word spam document repeats `"settlement"` 50 times? Plain TF-IDF gives it $50 \times 2.80 = 140$ points and lets spam beat the real 1-paragraph filing! That exact flaw leads directly to **Module 02: Okapi BM25**.
