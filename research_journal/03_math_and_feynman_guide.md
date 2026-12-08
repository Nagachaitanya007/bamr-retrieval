# 03. Mathematical Specification & Feynman Explanations

This document pairs every mathematical equation in [bamr.py](file:///E:/bamr_experiment/bamr.py) with a plain-English **Feynman explanation** (no unexplained symbols).

---

## 1. Shared Retrieval Scorer: `SoftBM25Searcher`

### Math
For query tokens $q \in Q$ and document $d$ of length $|d|$ (with corpus average length $\bar{L}$, $k_1 = 1.5$, $b = 0.75$):
$$\text{TF-IDF}_{\text{BM25}}(t, d) = \text{IDF}(t) \cdot \frac{f(t, d)\,(k_1 + 1)}{f(t, d) + k_1\!\left(1 - b + b \frac{|d|}{\bar{L}}\right)}$$
$$\text{SoftBM25}(Q, d) = \sum_{q \in Q} \begin{cases} \text{TF-IDF}_{\text{BM25}}(q, d) & \text{if } q \in d \\ 0.65 \cdot \max_{s \in \text{Syn}(q)} \text{TF-IDF}_{\text{BM25}}(s, d) & \text{otherwise} \end{cases}$$

### Feynman Explanation
Think of BM25 as counting how many query words appear in a document, while giving **bonus points** to rare words (like `"Sequoia"` or `"2017"`) and penalizing overly long documents so they don't win just by rambling. `SoftBM25` adds one simple rule: if the exact word `"penalty"` is missing, check closely related words like `"fine"` at `65%` credit. **Every baseline uses this exact same scorer** so comparisons stay 100% fair.

---

## 2. Multi-Entity Consistency Factor $\alpha(d, E_Q)$

### Math
Let $E_Q = \{e_1, \dots, e_k\}$ be the set of named entities extracted from the query, and let $R(d, E_Q)$ be sibling entities in $d$ that share a prefix with an entity in $E_Q$ without belonging to $E_Q$ (e.g., `FinTech Beta` when $E_Q = \{\text{FinTech Alpha}\}$):
$$\alpha(d, E_Q) = \begin{cases} 1.00 & \text{if } d \text{ mentions } \ge 1 \text{ entity in } E_Q \text{ and } R(d, E_Q) = \emptyset \\ 0.85 & \text{if } d \text{ mentions both } E_Q \text{ and rival } R(d, E_Q) \\ 0.65 & \text{if } d \text{ mentions neither (neutral doc)} \\ 0.12 & \text{if } d \text{ mentions } R(d, E_Q) \text{ without any } e \in E_Q \end{cases}$$

### Feynman Explanation
If you ask about **FinTech Alpha**, a document about **FinTech Beta** will share almost all the same financial words (`Series B`, `2023`, `fine`). $\alpha$ gently turns down the volume on rival-only documents ($\times 0.12$) so decoys don't crowd the survey—**without** ever treating a *second* query entity (like `Esma Sultan Mansion` alongside `Laleli Mosque`) as an enemy!

---

## 3. Phase 1: Multi-Entity Submodular Survey

### Math
Up to survey cap $B_{\text{survey}} = \min(B, \max(45, \lfloor 0.40 B \rfloor))$, BAMR greedily adds the unseen digest $u_i$ maximizing gain per summary token:
$$\text{SurveyGain}(i \mid S) = \frac{\alpha(d_i, E_Q) \cdot \Big[ 2.5 \sum_{e \in E_Q \cap d_i} (1 - \text{cov}_e) + 1.8 \sum_{r \in R} (1 - \text{cov}_r)\, m(d_i, r) + 0.35 \, S_{\text{disc}}(i, Q) \Big]}{|u_i|}$$
where $S_{\text{disc}}(i, Q) = \max\big(\text{SoftBM25}(Q, u_i),\; 0.90 \cdot \text{SoftBM25}(Q, c_i)\big)$, and requirement coverage updates submodularly via $\text{cov}_r \leftarrow 1 - (1 - \text{cov}_r)(1 - 0.6 \cdot m(d_i, r))$.

### Feynman Explanation
"Submodular" is just a fancy word for **diminishing returns (don't hoard duplicates)**:
* If you already picked one sticky note covering `FinTech Alpha`'s Series B, the reward for picking a *second* Series B sticky note shrinks—automatically pushing the algorithm to pick a sticky note about the **uncovered** 2023 fine or the **2nd entity** in a comparison question!
* And because $S_{\text{disc}}$ peeks at the full-text score in RAM (at **zero context tokens**), even a badly written sticky note still gets discovered.

---

## 4. Epistemic Sufficiency $\sigma$, Gap, and `HiddenClue`

### Math
For a sub-requirement $r$ (with $K_r$ focus keywords and expected answer type $T_r$), evaluate each sentence $s \in \text{text}$ bound to $E_Q$:
$$\text{focus\_ratio}(s, r) = \frac{\text{concept\_hits}(s, K_r)}{|K_r|}$$
A concrete type match (e.g., `YEAR`, `MONEY`, `ORG_OR_PERSON`, `LOCATION`) gives sufficiency $\sigma(s, r)$:
* $\sigma \in [0.80, 0.95]$ if concrete, unhedged, non-vague, and $\text{focus\_ratio} \ge 0.50$,
* $\sigma = 0.45$ (capped below `0.70`!) if $T_r = \text{GENERAL}$ (`"Why"`/`"How"`) and $s$ is only from a `SUMMARY`,
* $\sigma = 0.30$ if hedged/rumor (`"suggested"`, `"reports circulating"`) or vague (`"substantial"`),
* $\sigma = 0.25$ if collateral overlap ($\text{focus\_ratio} < 0.50$, e.g. matching only `"2023"` out of 6 terms),
* $\sigma = 0.05$ if topically relevant with no concrete answer.

From this, the **Upgrade Gap** for a `SUMMARY` item $i$ on an uncovered requirement $r$ is:
$$\text{HiddenClue}(i, r) = \max\Big(0,\; \text{focus\_ratio}(c_i, r) - \text{focus\_ratio}(u_i, r)\Big)$$
$$\text{Gap}(i, r) = \underbrace{\text{topic}(u_i, r)\cdot\big(1 - \sigma(u_i, r)\big)}_{\text{Visible Digest Gap}} + \underbrace{1.5 \cdot \text{HiddenClue}(i, r)}_{\text{Omitted-Detail Signal}}$$

### Feynman Explanation
Suppose a question asks *"What was Project Orion's final settled tariff penalty after appeal?"*
1. **Visible Gap:** If the sticky note says *"faced substantial penalties"* (no `$` number), `1 - 0.05 = 0.95` $\implies$ big visible gap!
2. **HiddenClue:** What if the sticky note says *"$5.00 million tariff penalty in 2023"* (looks complete!), while the full folder inside mentions `"appeal"` and `"settled"` (`$1.20M`)? Inside RAM, the raw folder matches **more** query keywords than the sticky note (`focus_ratio_raw > focus_ratio_sum`). Subtracting the two exposes the hidden detail (`HiddenClue > 0`) **before spending a single extra context token**!

---

## 5. Marginal Epistemic ROI & Certified Zero-Residual Halting

### Math
Every `SUMMARY` item $i \in S$ competes for expansion to `RAW` using marginal cost $\Delta_i = |c_i| - |u_i|$:
$$\text{ROI}_{\text{upgrade}}(i) = \frac{\text{Rel}_{\text{eff}}(i) \cdot \Big(\sum_{r \in \text{Uncovered}} \text{Gap}(i, r) + \text{BridgeBonus}(i) + \text{ConflictBonus}(i)\Big)}{\max(1, |c_i| - |u_i|)}$$

**Certified Early Halt** triggers *if and only if* **all four** conditions hold:
1. Every requirement $r \in R(Q)$ has $\sigma \ge 0.70$ without conflicting extracted values,
2. Every query entity $e \in E_Q$ is covered in $S$,
3. Both **same-document** ($\text{HiddenClue} > 0.12$) and **corpus-wide** raw-index residuals are zero,
4. No active discovered bridge entities remain unverified at `RAW`.

### Feynman Explanation
* **Why divide by $|c_i| - |u_i|$?** Because you *already* paid $|u_i|$ tokens for the sticky note! Upgrading only costs the *extra* tokens $\Delta_i$.
* **Why the strict 4-part lock on stopping early?** Stopping early with leftover budget is dangerous if a sticky note tricked you. So BAMR puts 4 locks on the exit door: only stop early if *every* part of the question is concretely answered, *every* entity is covered, *zero* raw clues remain hidden, and *no* new bridge lead is waiting. Otherwise, keep checking within budget $B$!

---

## 6. Automatic Fallback: Position-Weighted TextRank + MMR (`synthesize_digest`)

### Math
When a document omits `"summary"`, split `raw_text` into sentences $[s_0, \dots, s_{m-1}]$, build row-normalized similarity matrix $W_{ij}$ over content tokens, iterate damped PageRank ($d = 0.85$):
$$\pi^{(t+1)} = \frac{1 - d}{m}\mathbf{1} + d \cdot W^\top \pi^{(t)}$$
Apply a **positional lead prior**:
$$\pi_i^{\text{pos}} = \pi_i \cdot \left(1 + \frac{0.65}{1 + i}\right)$$
Then greedily select non-redundant sentences under cap $\max(32, \lfloor 0.32 \cdot |c| \rfloor)$ via Maximal Marginal Relevance ($\lambda = 0.75$):
$$\text{MMR}(s_i) = \lambda \cdot \tilde{\pi}_i^{\text{pos}} - (1 - \lambda)\max_{s_j \in \text{Sel}} \text{Sim}(s_i, s_j)$$

### Feynman Explanation
If a user hands BAMR raw documents with no sticky notes, BAMR writes its own sticky notes automatically without calling an LLM:
1. Sentences that share ideas with many other sentences get higher "importance" votes (`TextRank`).
2. Sentence #0 (the opening sentence) gets an extra boost (`1.65x`) because authors almost always introduce *who/what* the article is about in the first sentence.
3. `MMR` picks the top sentence, then picks the next important sentence that says something *different* (no repeating the same point) until the mini-digest hits ~32% of the full length.
