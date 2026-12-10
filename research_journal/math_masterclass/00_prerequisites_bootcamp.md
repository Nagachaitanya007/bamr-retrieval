# 00. Zero-to-One Math & ML Prerequisites Bootcamp

> **Start here if you feel rusty or "bad at math."**  
> You do **not** need calculus, neural networks, or advanced equations to master BAMR. Every single formula in Modules `01`–`09` is built from just **7 simple building blocks**, and this guide explains every one of them from scratch using everyday analogies and Python equivalents.

---

## Lesson 1: Variables, Subscripts ($x_i$), and Loops ($\sum$)

### Why Math Uses $x_i$ Instead of `x[i]`
In Python, if you have 5 documents, you store their token counts in a list:
```python
costs = [20, 45, 18, 60, 32]
# costs[0] is 20, costs[1] is 45, ...
```
Mathematicians didn't have keyboards with square brackets `[]` hundreds of years ago—so they wrote the index slightly lowered as a **subscript**:
$$c_1 = 20,\quad c_2 = 45,\quad c_3 = 18,\quad c_4 = 60,\quad c_5 = 32$$
When they want to talk about *any* item without picking a specific number, they write $c_i$ (meaning `costs[i]`).

### What $\sum$ (Sigma) Means
$\sum$ is just the Greek capital letter **S** (for **Sum**). It is literally a `for`-loop:

$$\sum_{i=1}^{N} c_i \quad \Longleftrightarrow \quad \text{Python: } \texttt{sum(c[1..N])}$$

* **Bottom ($i = 1$):** Where the loop starts.
* **Top ($N$):** Where the loop stops.
* **Inside ($c_i$):** What gets added at each step.

**Example:** If $c = [20, 45, 18]$, then:
$$\sum_{i=1}^{3} c_i = 20 + 45 + 18 = 83$$

### Four Other Quick Loop/Rounding Shortcuts You'll See
| Math Sign | Python Equivalent | Plain English Meaning | Quick Example |
| :---: | :--- | :--- | :--- |
| $\max(a, b)$ | `max(a, b)` | Pick the bigger number | $\max(1, 0) = 1$ |
| $\min(a, b)$ | `min(a, b)` | Pick the smaller number | $\min(220, 88) = 88$ |
| $\arg\max_{i}$ | `idx of max(...)` | Don't tell me the max score—tell me **which item $i$** won! | If Doc 2 has highest score `8.5`, $\max = 8.5$, $\arg\max = \text{Doc 2}$ |
| $\lfloor x \rfloor$ | `int(x)` (floor) | Round down to whole integer | $\lfloor 0.40 \times 220 \rfloor = \lfloor 88.0 \rfloor = 88$ |
| $\|d\|$ | `len(d)` | Size / length / count of items in $d$ | If $d$ has 15 words, $\|d\| = 15$ |

---

## Lesson 2: Ratios, Density & Curves That Flatten Out

### 1. Why Dividing Creates "Efficiency" (Density)
Suppose Snack A gives **100 calories** for **\$2**, and Snack B gives **150 calories** for **\$5**. Which is better value per dollar?
$$\text{Value per dollar} = \frac{\text{Value}}{\text{Cost}}$$
* Snack A: $\frac{100}{2} = \mathbf{50}$ calories per dollar.
* Snack B: $\frac{150}{5} = \mathbf{30}$ calories per dollar.

That simple fraction $\frac{\text{Relevance}}{\text{Tokens}}$ is the heart of **Greedy Knapsack** (Module `03`) and **BAMR Upgrade ROI** (Module `04`).

### 2. Why Division by Zero Must Be Guarded (`max(1, x)`)
In math and code, $\frac{5}{0}$ crashes (**undefined!**). Whenever a denominator could accidentally become $0$ (e.g., if `raw_tokens == summary_tokens`, so `raw - summary = 0`), BAMR writes:
$$\max(1,\; |c_i| - |u_i|)$$
Meaning: *"Divide by the extra tokens, or by `1` if the difference is zero."*

### 3. The Magic Trick: Putting $f$ on BOTH Top and Bottom $\left(\frac{f}{f + k}\right)$
Suppose a document repeats the word `"penalty"` $f$ times. We don't want 100 repetitions to be worth 100x more than 1 repetition. Watch what happens when you put $f$ on **both top and bottom**:

$$\text{Curve}(f) = \frac{f}{f + 1.5}$$

| Repetitions ($f$) | Calculation | Output Score | What You Should Notice |
| :---: | :---: | :---: | :--- |
| $0$ | $0 / (0 + 1.5)$ | **`0.000`** | Absent $\to$ zero points |
| $1$ | $1 / (1 + 1.5)$ | **`0.400`** | Huge jump for appearing once! |
| $2$ | $2 / (2 + 1.5)$ | **`0.571`** | Still decent boost for appearing twice |
| $5$ | $5 / (5 + 1.5)$ | **`0.769`** | Slowing down |
| $50$ | $50 / (50 + 1.5)$ | **`0.971`** | Almost flat! |
| $1,000$ | $1000 / (1000 + 1.5)$ | **`0.9985`** | **Can NEVER reach 1.0!** |

*(And in BM25, multiplying top by $(k_1 + 1) = 2.5$ just scales this curve so $f = 1$ gives cleanly $1.00$ and the ceiling is $2.50$ instead of $1.00$!)*

**Feynman takeaway:** Anytime you see $\frac{f}{f + k}$, don't panic—it's just a **built-in speed limiter** that stops spam from blowing up the score!

---

## Lesson 3: Logarithms ($\ln x$) — The "Number Squasher"

Forget memorizing high-school log rules. Here is all you ever need to understand $\ln(x)$ (`math.log(x)` in Python):

### What Problem Does $\ln(x)$ Solve?
Suppose Word A appears in **1 out of 2** documents (`rarity = 2`), Word B appears in **1 out of 100** (`rarity = 100`), and Word C appears in **1 out of 10,000** (`rarity = 10,000`).
If we used raw rarity directly as a score, Word C (`10,000`) would completely drown out 99 other important clues!

**$\ln(x)$ is a gentle number-squasher:**

| Input ($x$) | $\ln(x)$ | How Big It Feels |
| :---: | :---: | :--- |
| $1$ | **`0.00`** | Zero! (No surprise) |
| $2$ | **`0.69`** | Small |
| $10$ | **`2.30`** | Medium |
| $100$ | **`4.61`** | Notice: multiplying input by $10\times$ only **adds** $+2.30$! |
| $1,000$ | **`6.91`** | Still only adds another $+2.30$! |
| $10,000$ | **`9.21`** | Still manageable! |

### The 3 Properties of $\ln(x)$ Used in Search & ML
1. **$\ln(1) = 0$:** Something that happens 100% of the time (`rarity = 1`) carries zero surprise.
2. **Always growing, slowly:** Bigger inputs always give bigger outputs, just compressed.
3. **Turns Multiplication into Addition:**
   $$\ln(a \times b) = \ln(a) + \ln(b)$$
   Why do search engines love that? Because if two independent rare clues both hit, their combined rarity multiplies ($P_1 \cdot P_2$), and $\ln$ turns that into **simple addition** of word scores!

*(Warning: $\ln(0)$ crashes to $-\infty$, which is why search formulas write $\ln(1 + \dots)$ or add $+0.5$ smoothing—so the inside is always $> 1$ and $\ln$ is always positive!)*

---

## Lesson 4: Probability $P(A)$ & Conditional Probability $P(A \mid B)$

### 1. Basic Probability $P(A)$ = Just a Fraction!
Probability is nothing scarier than **"how many times it happened $\div$ total chances"**, always between `0.0` (impossible) and `1.0` (guaranteed):
$$P(w) = \frac{\text{documents containing } w}{\text{total documents } N}$$
* If $2$ out of $40$ documents mention `"settlement"`: $P(\text{"settlement"}) = \frac{2}{40} = \mathbf{0.05}$ (`5%`).

### 2. Conditional Probability $P(A \mid B)$ = "Zoom In on Pile $B$"
Whenever you see a vertical bar **`|`** inside parentheses, read it as **"given that..."** (or **"zoom in on only..."**):
* $P(\text{fine is \$4.35M} \mid \text{doc is about FinTech Alpha})$
* **How to read it:** Throw away all documents *not* about `FinTech Alpha`. Now look inside **only** the `FinTech Alpha` pile and compute the fraction!

### 3. Information Content ("Surprise") = $-\log P(w)$
Claude Shannon connected probability to information with one line:
$$\text{Surprise}(w) = -\ln\big(P(w)\big) = \ln\!\left(\frac{1}{P(w)}\right)$$
* High probability ($P = 0.90$, common word `"company"`) $\implies -\ln(0.90) = \mathbf{0.11}$ (boring!).
* Low probability ($P = 0.025$, rare word `"Sequoia"`) $\implies -\ln(0.025) = \mathbf{3.69}$ (**33x more informative!**).

---

## Lesson 5: Sets & Logic Symbols (The Shorthand Dictionary)

You will see these symbols throughout Modules `03`–`09`. Every single one maps to plain English and Python:

| Symbol | Spoken Words | Python Equivalent | Real BAMR Example |
| :---: | :--- | :--- | :--- |
| $x \in A$ | "$x$ is inside $A$" | `x in A` | `"2017" ∈ doc` |
| $x \notin A$ | "$x$ is NOT inside $A$" | `x not in A` | `"beta" ∉ E_Q` |
| $\emptyset$ | "empty set (nothing)" | `set()` | `Uncovered = ∅` ("all covered!") |
| $A \cap B$ | "intersection (in **both** $A$ and $B$)" | `A & B` | Shared words in Sentence 1 $\cap$ Sentence 2 |
| $A \cup B$ | "union (combined from $A$ or $B$)" | `A \| B` | All words in Sentence 1 $\cup$ Sentence 2 |
| $A \subseteq B$ | "$A$ is inside (or equal to) $B$" | `A <= B` | Survey set $S \subseteq \text{Corpus}$ |
| $A \land B$ | "$A$ **and** $B$" | `A and B` | `ConcreteMatch ∧ ¬Hedged` |
| $A \lor B$ | "$A$ **or** $B$" | `A or B` | `UncoveredReqs ∨ ComplexHop` |
| $\neg A$ | "**not** $A$" | `not A` | `¬Vague` ("NOT vague") |
| $\forall x \in A$ | "for **every** $x$ in $A$" | `all(... for x in A)` | $\forall r \in R$: every requirement covered |
| $\exists x \in A$ | "**there exists** at least one $x$ in $A$" | `any(... for x in A)` | $\exists d \in S$: at least one doc answers it |
| $\nexists$ | "there does **not** exist any..." | `not any(...)` | $\nexists$ better raw doc left un-upgraded |
| $\iff$ | "**if and only if**" (exact match) | `==` | `CertifiedHalt ⟺ all 4 locks true` |
| $\mathbb{I}(\text{cond})$ | "**1** if true, **0** if false" | `1 if cond else 0` | Counts how many facts were grounded |

---

## Lesson 6: Grids (Matrices) & Random Walks (For Module 08 Only)

Don't be scared of words like *"transition matrix"* or *"principal eigenvector."* Here is all they mean in `synthesize_digest()` (`TextRank`):

### 1. A Matrix $W_{ij}$ Is Just a Grid / Spreadsheet
Suppose a paragraph has 3 sentences: $s_0, s_1, s_2$.
Write a $3 \times 3$ table where row $i$, column $j$ holds the **chance of jumping from sentence $i$ to sentence $j$**:
$$W = \begin{pmatrix} 0 & 1.0 & 0 \\ 0.5 & 0 & 0.5 \\ 0 & 1.0 & 0 \end{pmatrix}$$
* Read $W_{1, 2} = 0.5$ as: *"From Sentence 1 (row 1), there is a `50%` chance of jumping to Sentence 2 (column 2)."*
* Notice every row adds up to `1.0` (`100%`).

### 2. Power Iteration = Watching People Wander Around the Grid
Imagine 100 tiny robots start spread out across the 3 sentences: $\pi^{(0)} = [0.33, 0.33, 0.33]$.
Every round, each robot jumps along the arrows in table $W$:
* **New visitors to Sentence $j$** = $\sum_i (\text{how many were at } i) \times (\text{chance } i \text{ jumps to } j)$!
* That's literally what $\pi^{(t+1)} = W^\top \pi^{(t)}$ means ($W^\top$ just flips rows and columns so we add *incoming* jumps into column $j$).

After 12 rounds of jumping, the fraction of robots standing on each sentence stops changing—say $[0.25, 0.50, 0.25]$.
* **That steady list of percentages is called the "principal eigenvector"**! Sentence 1 holds `50%` of the traffic, so it's the most central sentence!

---

## Lesson 7: Core ML & Retrieval Habits (How We Know What Actually Works)

1. **Recall vs. Precision (Token Efficiency):**
   * **Recall:** *"Out of all the true facts needed, what % did we actually find?"* (e.g., finding 2 out of 3 facts = `66.7%` recall).
   * **Token Efficiency:** Anyone can get 100% recall if you dump the entire 10,000-token library into the prompt (`B = 10,000`)! The whole art is getting maximum recall inside a tiny budget $B$.
2. **Overfitting vs. Generalization:**
   * If you tune magic numbers (`0.35`, `2.5`) on one FinTech story, your script looks genius on FinTech and fails on Wikipedia (**HotpotQA**). Real ML tests on **unseen data** (like Project Helios and 50 HotpotQA questions).
3. **Ablation Study ("Change One Piece at a Time"):**
   * When testing `BAMR v2` (`TextRank + RM3 + Dynamic Switch`), we didn't guess—we tested it side-by-side against frozen `v1.0`. That immediately proved `TextRank+MMR` helped missing-summary cases while Dynamic Switching hurt HotpotQA (`-14%` to `-18%`), saving us from shipping a worse algorithm!

---

## Quick 5-Question Self-Check (Answers Below!)

1. What does $\sum_{i=1}^{4} x_i$ equal if $x = [10, 20, 5, 15]$?
2. Without using a calculator, is $\frac{50}{50 + 1.5}$ closer to `1.0` or to `50.0`?
3. If `rarity = 1` (word is in *every* document), what is $\ln(1)$?
4. Translate into plain English: `("2017" ∈ doc) ∧ ("beta" ∉ doc)`.
5. If a paragraph has 3 sentences and `uncovered_reqs = ∅`, are there any uncovered requirements left?

### Answers
1. **`50`** ($10 + 20 + 5 + 15$).
2. **Closer to `1.0`** (`50 / 51.5 ≈ 0.97`). Remember: same variable on top and bottom flattens near `1`!
3. **`0`** ($\ln(1)$ is always `0`).
4. `"2017" is in doc AND "beta" is NOT in doc.`
5. **No!** $\emptyset$ means empty—zero uncovered requirements left!

---

Now you are 100% ready for **[01_tf_idf_and_information_theory.md](01_tf_idf_and_information_theory.md)**!
