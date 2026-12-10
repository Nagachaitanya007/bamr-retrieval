# 08. TextRank (Markov Chains & Eigenvectors) + MMR

> **Code connection:** `_sent_similarity` and `synthesize_digest` in [bamr.py](file:///E:/bamr_experiment/bamr.py#L141-L243)

---

## 1. The Problem Before the Formula

A reviewer rightly asked: *"What if a developer only has raw documents—no pre-written summaries and no budget to run an LLM summarizer at ingestion time?"*

We need a **pure math** summarizer that reads a multi-sentence document $c = [s_0, s_1, \dots, s_{m-1}]$ and picks the best compact subset under a token cap (`max(32, int(raw_tok * 0.32))`):
1. Which sentences are **most central / important**? $\implies$ **TextRank** (PageRank on a sentence graph).
2. How do we avoid picking two nearly **identical** sentences? $\implies$ **MMR (Maximal Marginal Relevance)**.
3. How do we stop TextRank from dropping the crucial opening sentence (like Wikipedia's entity definition)? $\implies$ **Positional Lead Prior**.

---

## 2. First-Principles Derivation of TextRank (Mihalcea & Tarau, 2004 / Page et al., 1998)

### Step 1: Sentences Voting for Each Other
Suppose a paragraph has $m$ sentences. Two sentences are connected if they share content words (`_sent_similarity` normalized by log lengths so long sentences don't automatically dominate):

$$\text{Sim}(s_i, s_j) = \frac{|T_i \cap T_j|}{\ln(1 + |T_i|) + \ln(1 + |T_j|) + \epsilon}$$

Build an $m \times m$ transition matrix $W$ (with $W_{ii} = 0$ so a sentence doesn't vote for itself), where each row is normalized to sum to $1$:

$$W_{ij} = \frac{\text{Sim}(s_i, s_j)}{\sum_{k \neq i} \text{Sim}(s_i, s_k)}$$

### Step 2: Random Walk & Stationary Distribution (Markov Chain)
Imagine a reader jumping randomly from sentence $s_i$ to a related sentence $s_j$ with probability $W_{ij}$.
If $\pi_i^{(t)}$ is the probability the reader is sitting on sentence $s_i$ at step $t$, then at step $t + 1$:
$$\pi_j^{(t+1)} = \sum_{i=0}^{m-1} \pi_i^{(t)} W_{ij} \quad \Longleftrightarrow \quad \pi^{(t+1)} = W^\top \pi^{(t)}$$

Sentences that are strongly connected to *other* important sentences get visited more often—their steady-state probability $\pi$ is literally the **principal eigenvector** of the transition matrix!

### Step 3: Why Damping Factor $d = 0.85$ Is Needed
What if sentence $s_4$ shares **zero** words with all other sentences (a "dangling node" or disconnected island)? Then probability gets trapped or vanishes!
Google's PageRank trick (damping factor $d = 0.85$):
* With probability **$85\%$** ($d$), follow a link $W_{ij}$ to a similar sentence.
* With probability **$15\%$** ($1 - d$), teleport randomly to *any* sentence in the document with uniform probability $\frac{1}{m}$:

$$\pi_j^{(t+1)} = \frac{1 - d}{m} + d \sum_{i=0}^{m-1} \pi_i^{(t)} W_{ij}$$

Start with uniform $\pi^{(0)} = [\frac{1}{m}, \dots, \frac{1}{m}]$ and run 12 steps of **power iteration** (guaranteed to converge quickly because $d < 1$ makes the operator a contraction mapping!).

### Step 4: Positional Lead Prior (What Our HotpotQA Ablation Taught Us!)
When we tested pure unweighted TextRank on HotpotQA, it dropped Wikipedia's opening sentence (`s_0`: `"Shirley Temple Black was an American actress..."`) in favor of wordier middle sentences—hurting `Parent-Child` recall by **-15.8%**.
So after normalizing $\pi$ by $\max(\pi)$, we multiply by a decaying **positional prior** (`L194`):

$$\pi_i^{\text{pos}} = \frac{\pi_i}{\max_k \pi_k} \cdot \left(1 + \frac{0.65}{1 + i}\right), \quad \tilde{\pi}_i^{\text{pos}} = \frac{\pi_i^{\text{pos}}}{\max_k \pi_k^{\text{pos}}}$$

Check the multiplier by sentence position $i$:
* Sentence $i = 0$ (lead): $\times (1 + 0.65/1) = \mathbf{1.65}$
* Sentence $i = 1$: $\times (1 + 0.65/2) = \mathbf{1.325}$
* Sentence $i = 2$: $\times (1 + 0.65/3) = \mathbf{1.217}$
* Sentence $i = 5$: $\times (1 + 0.65/6) = \mathbf{1.108}$

---

## 3. First-Principles Derivation of MMR (Carbonell & Goldstein, 1998)

Suppose sentences $s_0$ and $s_3$ both have huge centrality ($\tilde{\pi}^{\text{pos}} \approx 1.0$) because they say the exact same thing in slightly different words. Picking both wastes precious digest tokens!

**Maximal Marginal Relevance (MMR)** trades off **Importance** ($\tilde{\pi}_i^{\text{pos}}$) against **Redundancy** ($\max_{s_j \in \text{Sel}} \text{Sim}(s_i, s_j)$) using knob $\lambda = 0.75$:

$$s^* = \arg\max_{s_i \notin \text{Sel}} \Big[\, \lambda \cdot \tilde{\pi}_i^{\text{pos}} - (1 - \lambda) \max_{s_j \in \text{Sel}} \text{Sim}(s_i, s_j) \,\Big]$$

* **First pick ($\text{Sel} = \emptyset$):** Redundancy term is $0 \implies$ picks highest $\tilde{\pi}_i^{\text{pos}}$ (no cap check yet, ensuring at least 1 complete sentence).
* **Subsequent picks:** Only accepts sentences fitting inside `budget_cap = max(32, int(raw_tok * 0.32))`, penalizing sentences similar to what was already picked by $0.25 \cdot \text{max\_sim}$, then re-sorts selected sentences back into original order for readable prose (`L224`).

---

## 4. Every Sign & Symbol Decoded

| Symbol | Meaning |
| :---: | :--- |
| $m$ | Number of sentences in `raw_text`. |
| $T_i$ | Set of stemmed content tokens in sentence $s_i$. |
| $W_{ij}$ | Probability of jumping from sentence $i$ to sentence $j$ (row-normalized similarity). |
| $W^\top$ | Matrix transpose of $W$ (rows become columns so column $j$ sums incoming votes to sentence $j$). |
| $\pi_i^{(t)}$ | TextRank centrality score (importance) of sentence $i$ at iteration $t$. |
| $d$ | **Damping factor** (`0.85`): probability of following a sentence similarity link vs. random jump (`0.15`). |
| $\epsilon$ | Tiny constant (`1e-6`) preventing `0 / 0` division. |
| $i \in \{0, \dots, m-1\}$ | Sentence position index ($0$ = opening sentence). |
| $\text{Sel}$ | Set of sentence indices already chosen for the digest. |
| $\lambda$ | **MMR relevance-diversity trade-off** (`0.75`): `75%` weight on importance, `25%` penalty on repeating already-picked sentences. |
| $\arg\max$ | "Pick the sentence $s_i$ that gives the largest value." |

---

## 5. Feynman-Style Everyday Example

Suppose you have to summarize a **10-page news article into 2 sentences** for a busy friend:
* **TextRank:** Every sentence in the article "votes" for sentences that talk about the same core ideas. Sentences connected to lots of other key sentences win the popularity contest.
* **Damping ($0.85$):** Every so often you glance randomly at another paragraph so you don't get stuck reading one corner forever.
* **Positional Lead Boost ($1 + \frac{0.65}{1+i}$):** Journalists always put the headline facts (*Who, What, Where*) in Sentence #1—so Sentence #1 gets a `1.65x` head start!
* **MMR ($\lambda = 0.75$):** Once you pick Sentence #1 (*"Apple announced a \$2B battery plant in Texas"*), you reject Sentence #2 if it just repeats *"The Texas plant costs \$2B"*—picking a fresh sentence instead (*"Production starts in 2027"*).
