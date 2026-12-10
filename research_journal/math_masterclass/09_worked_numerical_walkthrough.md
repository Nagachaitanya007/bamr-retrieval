# 09. Pen-and-Paper Worked Numerical Walkthrough

Let's trace **every single equation by hand** with exact numbers on two mini-examples so you can see every line of [bamr.py](file:///E:/bamr_experiment/bamr.py) execute in slow motion.

---

## Part A: End-to-End BAMR Retrieval Walkthrough

### Setup ($N = 3$ Documents, Budget $B = 45$ Tokens)
**Query $Q$:** `"In what year was FinTech Alpha founded and what was its 2023 penalty?"`

1. **`extract_query_entities(Q)`:** `E_Q = ["fintech alpha"]`
2. **`parse_query_requirements(Q)`:**
   * $r_1$ (`YEAR`): `K_1 = ["found"]` (`"year"` dropped as framing word)
   * $r_2$ (`MONEY`): `K_2 = ["2023", "penalty"]`

**The 3 Documents:**
* **Doc 0 (`origin`):**
  * Summary $u_0$: `"FinTech Alpha was founded in 2017."` (6 words $\implies |u_0| = \lceil 6 \times 1.3 \rceil = \mathbf{8}$ tk)
  * Raw $c_0$: `"FinTech Alpha was formally incorporated in late 2017 in Zurich."` (10 words $\implies |c_0| = \mathbf{13}$ tk)
  * `content_tokens(u_0)` = `["fintech", "alpha", "found", "2017"]` ($|u_0|_c = 4$)
* **Doc 1 (`settlement`):**
  * Summary $u_1$: `"In 2023, regulators concluded a FinTech Alpha investigation, issuing substantial fines."` (11 words $\implies |u_1| = \mathbf{15}$ tk)
  * Raw $c_1$: `"Following an audit, the regulator announced a formal FinTech Alpha 2023 settlement where the firm paid a penalty of $4.35 million."` (22 words $\implies |c_1| = \mathbf{29}$ tk)
  * `content_tokens(u_1)` = `["2023", "regulator", "conclud", "fintech", "alpha", "investigation", "issu", "substantial", "fine"]` ($|u_1|_c = 9$)
  * `content_tokens(c_1)` = `["follow", "audit", "regulator", "announc", "formal", "fintech", "alpha", "2023", "settle", "firm", "paid", "penalty", "35", "million"]` ($|c_1|_c = 14$)
* **Doc 2 (`gamma_decoy`):**
  * Summary $u_2$: `"Competitor FinTech Gamma paid an $8M 2023 penalty."` (8 words $\implies |u_2| = \mathbf{11}$ tk)
  * Raw $c_2$: `"Competitor FinTech Gamma paid an $8M fine in 2023."` (9 words $\implies |c_2| = \mathbf{12}$ tk)
  * `content_tokens(u_2)` = `["competitor", "fintech", "gamma", "paid", "8m", "2023", "penalty"]` ($|u_2|_c = 7$)

---

### Step 1: Compute IDF & `SoftBM25` on Summaries ($N = 3$)
Average summary content length: $\bar{L}_{\text{sum}} = \frac{4 + 9 + 7}{3} = \mathbf{6.67}$.

Look at query word `"penalty"` ($Q_{\text{content}} = [\text{"fintech"}, \text{"alpha"}, \text{"found"}, \text{"2023"}, \text{"penalty"}]$):
* Appears directly in `u_2` (`df = 1`) $\implies \text{IDF}(\text{"penalty"}) = \ln\big(1 + \frac{3 - 1 + 0.5}{1 + 0.5}\big) = \ln(1 + 1.667) = \mathbf{0.981}$.
* Appears as `"fine"` in `u_1` (`df = 1`) $\implies \text{IDF}(\text{"fine"}) = \mathbf{0.981}$.
* In `u_1` ($|u_1|_c = 9$): length ratio $= 9 / 6.67 = 1.35$, $B_{\text{norm}} = 0.25 + 0.75(1.35) = 1.262$.
  * `"fine"` term score $= 0.981 \times \frac{1 \times 2.5}{1 + 1.5(1.262)} = 0.981 \times 0.864 = 0.848$.
  * Because `"fine"` is a **concept synonym** of `"penalty"`, `SoftBM25` gives `u_1` $0.65 \times 0.848 = \mathbf{0.551}$ points instead of $0$!
* Meanwhile `u_2` (`FinTech Gamma`) gets full direct `"penalty"` score, say $\text{SoftBM25}(Q, u_2) \approx 2.6$, `u_1` gets $\approx 2.1$, `u_0` gets $\approx 2.4$.

---

### Step 2: Apply Entity Consistency $\alpha(d_i, E_Q)$
* **Doc 0 (`origin`):** Mentions `"fintech alpha"`, no rival $\implies \alpha_0 = \mathbf{1.00}$
* **Doc 1 (`settlement`):** Mentions `"fintech alpha"`, no rival $\implies \alpha_1 = \mathbf{1.00}$
* **Doc 2 (`gamma_decoy`):** Mentions rival `"fintech gamma"` (`fintech` shares prefix with `fintech alpha`), NO `"fintech alpha"` $\implies \alpha_2 = \mathbf{0.12}$!

Look at effective relevance ($\alpha_i \cdot S_{\text{disc}}(i)$):
* Doc 2 drops from $2.6 \to 2.6 \times 0.12 = \mathbf{0.31}$ (decoy crushed!).
* Doc 0 ($2.40$) and Doc 1 ($\approx 2.30$) rise cleanly to the top!

---

### Step 3: Phase 1 Submodular Survey ($B_{\text{survey}} = \min(45, \max(45, \lfloor 0.40 \times 45 \rfloor)) = 45$ tk)
1. **Pick 1:** Doc 0 (`origin`, $|u_0| = 8$ tk): covers entity `fintech alpha` ($\text{cov}_e: 0 \to 1$) and $r_1$ (`"found"`, $\text{cov}_{r_1}: 0 \to 0.60$). High gain per token ($\approx \frac{1.0 \cdot (2.5 + 1.8(1.0) + 0.35(2.4))}{8} = \mathbf{0.64}$).
   * Tokens used: **8** (`origin` = `SUMMARY`).
2. **Pick 2:** Doc 1 (`settlement`, $|u_1| = 15$ tk): $r_2$ (`2023, penalty`) is still completely uncovered ($1 - \text{cov}_{r_2} = 1.0$)! `req_raw_match` on $c_1$ matches both `"2023"` and `"penalty"` (`focus_ratio = 1.0`), giving `0.90` survey match.
   * Tokens used: $8 + 15 = \mathbf{23}$ tk (`origin` = `SUMMARY`, `settlement` = `SUMMARY`).

*(Note: Doc 2 `gamma_decoy` has $\alpha_2 = 0.12$, so even if added or skipped, it cannot beat Doc 1!)*

---

### Step 4: Epistemic Sufficiency $\sigma$ & `HiddenClue` Check
Evaluate working set $\{u_0, u_1\}$:
1. **Requirement $r_1$ (`YEAR`, `K_1 = ["found"]`) on $u_0$ (`"FinTech Alpha was founded in 2017."`):**
   * `focus_ratio` $= 1 / 1 = \mathbf{1.00} \ge 0.65$.
   * Concrete `YEAR` match `"2017"`, unhedged, non-vague $\implies \sigma(u_0, r_1) = \mathbf{0.95} \ge 0.70$!
   * Same-doc `HiddenClue`: $\text{focus\_ratio}(c_0, r_1) = 1.00$ (`"incorporated"` is synonym of `"found"` $\to 0.85 \implies$ diff $= 0 - 1.0 \le 0$). Zero hidden clue!
   * **$r_1$ is CERTIFIED COVERED** while `origin` stays a cheap **8-token SUMMARY**!
2. **Requirement $r_2$ (`MONEY`, `K_2 = ["2023", "penalty"]`) on $u_1$ (`"In 2023... issuing substantial fines."`):**
   * `"substantial"` is in `VAGUE_PHRASES` AND no `$` figure appears!
   * $\implies \sigma(u_1, r_2) = \mathbf{0.05} < 0.70$.
   * Visible gap $= 0.925 \cdot (1 - 0.05) = 0.879$.
   * `HiddenClue` $= \text{focus\_ratio}(c_1, r_2) - \text{focus\_ratio}(u_1, r_2) = 1.00 - 0.925 = 0.075$.
   * **$r_2$ is UNCOVERED!** Early halting is **VETOED**!

---

### Step 5: Marginal ROI Upgrade & Certified Halt
Upgrade Doc 1 (`settlement`) from `SUMMARY` (`15 tk`) to `RAW` (`29 tk`):
* Marginal cost $\Delta_1 = |c_1| - |u_1| = 29 - 15 = \mathbf{14}$ extra tokens.
* New total tokens: $23 + 14 = \mathbf{37 \le 45}$!
* Re-evaluate $r_2$ on `c_1` (`"...paid a penalty of $4.35 million"`):
  * `focus_ratio` $= 2 / 2 = 1.00$, concrete `MONEY` match `"$4.35 million"` $\implies \sigma(c_1, r_2) = \mathbf{0.95} \ge 0.70$!
* Re-check all 4 halt locks:
  1. Uncovered reqs: $\emptyset$
  2. Uncovered entities: $\emptyset$
  3. Unverified bridges: `False` (`need_bridge_chase = False`)
  4. Raw residuals: $0$
* **CERTIFIED HALT at `37 / 45` tokens!**
* Final output mix: `origin` (**SUMMARY**, 8 tk) + `settlement` (**RAW**, 29 tk) = **100% of answers (`2017` + `$4.35 million`) in 37 tokens** (whereas Top-$K$ / Parent-Child expanding both raw docs needed $13 + 29 = 42$ tokens, or failed completely if $B = 40$!).

---

## Part B: Pen-and-Paper TextRank + MMR Walkthrough (`synthesize_digest`)

Suppose a user passes a 3-sentence document **without** a summary:
* $s_0$: `"FinTech Alpha was founded in 2017."` $\to T_0 = \{\text{fintech}, \text{alpha}, \text{found}, \text{2017}\}$ ($|T_0|=4$)
* $s_1$: `"FinTech Alpha paid a penalty."` $\to T_1 = \{\text{fintech}, \text{alpha}, \text{paid}, \text{penalty}\}$ ($|T_1|=4$)
* $s_2$: `"Office coffee machine maintenance scheduled Friday."` $\to T_2 = \{\text{office}, \text{coffee}, \text{machine}, \text{mainten}, \text{schedul}, \text{friday}\}$ ($|T_2|=6$)

1. **Pairwise Sentence Similarity (`_sent_similarity`):**
   $$\text{Sim}(s_0, s_1) = \frac{|T_0 \cap T_1|}{\ln(1+4) + \ln(1+4)} = \frac{2}{1.6094 + 1.6094} = \mathbf{0.6213}$$
   $$\text{Sim}(s_0, s_2) = 0, \qquad \text{Sim}(s_1, s_2) = 0$$

2. **Row-Normalized Transition Matrix $W$:**
   $$W = \begin{pmatrix} 0 & 1.0 & 0 \\ 1.0 & 0 & 0 \\ 0 & 0 & 0 \end{pmatrix}$$

3. **Power Iteration (`d = 0.85`, start $\pi^{(0)} = [0.3333, 0.3333, 0.3333]$):**
   $$\pi_0^{(1)} = \frac{1 - 0.85}{3} + 0.85\big(0.3333 \cdot 1.0\big) = 0.05 + 0.2833 = \mathbf{0.3333}$$
   $$\pi_1^{(1)} = 0.05 + 0.85\big(0.3333 \cdot 1.0\big) = \mathbf{0.3333}$$
   $$\pi_2^{(1)} = 0.05 + 0 = \mathbf{0.0500}$$
   Normalized by max ($0.3333$): $\pi = [1.000,\; 1.000,\; 0.150]$.

4. **Apply Positional Lead Prior $\big(1 + \frac{0.65}{1 + i}\big)$:**
   * $s_0$: $1.000 \times (1 + 0.65/1) = 1.650 \implies \tilde{\pi}_0^{\text{pos}} = \frac{1.650}{1.650} = \mathbf{1.000}$
   * $s_1$: $1.000 \times (1 + 0.65/2) = 1.325 \implies \tilde{\pi}_1^{\text{pos}} = \frac{1.325}{1.650} = \mathbf{0.803}$
   * $s_2$: $0.150 \times (1 + 0.65/3) = 0.1825 \implies \tilde{\pi}_2^{\text{pos}} = \frac{0.1825}{1.650} = \mathbf{0.111}$

5. **MMR Greedy Selection ($\lambda = 0.75$):**
   * **Pick 1 ($\text{Sel} = \emptyset$):** $s_0$ wins ($0.75 \times 1.000 = \mathbf{0.750}$). $\text{Sel} = \{0\}$.
   * **Pick 2 (if budget permits):**
     * $s_1$: $0.75(0.803) - 0.25(0.6213) = 0.602 - 0.155 = \mathbf{0.447}$
     * $s_2$: $0.75(0.111) - 0.25(0) = \mathbf{0.083}$
     * $s_1$ wins cleanly over the off-topic coffee sentence $s_2$!
