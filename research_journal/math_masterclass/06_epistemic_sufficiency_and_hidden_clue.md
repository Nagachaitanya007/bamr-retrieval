# 06. Epistemic Sufficiency $\sigma$, `focus_ratio`, & `HiddenClue`

> **Code connection:** `evaluate_clause_in_text` ([bamr.py](file:///E:/bamr_experiment/bamr.py#L434-L534)) & Phase 2 (`L750-L895`)

---

## 1. The Problem Before the Formula

In early `v7`, BAMR broke on 3 adversarial probes (`A1`, `A2`, `A3`):
* **`A1` (Collateral 1-word match):** Query asked *"What **environmental compliance fee** did Project Orion pay in **December 2023**?"* A different document (*"tariff penalty in 2023"*) matched just **1 word (`"2023"`)** + `$5.00M` and falsely declared the question answered!
* **`A2` (Fake Confidence):** Summary said *"$5.00 million tariff penalty in 2023"*, hiding that the raw text contained `"appeal"` and `"reduced to $1.20 million"`.
* **`A3` (Open-Ended `"Why"`):** Summary gave 1 cause (*"coolant valve corroded"*), hiding a 2nd cause (*"wrong breaker panel"*) in raw text.

We needed **mathematical precision** to measure:
1. Did a sentence truly match the requirement's *full focus* (`focus_ratio`), not one stray year?
2. Is the answer concrete and trustworthy (`sufficiency` $\sigma$)?
3. Did compression hide extra clues inside `raw_text` (`HiddenClue`)?

---

## 2. First-Principles Derivation

### Step 1: `focus_ratio` (Preventing 1-Word Accidents)
Let $K_r$ be the focus keywords of sub-requirement $r$ (excluding target entity words and generic framing words like `"exact"`, `"year"`).
For any entity-bound sentence $s$, define weighted keyword hits:
$$\text{hits}(s, K_r) = \sum_{k \in K_r} \begin{cases} 1.00 & \text{if } k \in \text{tokens}(s) \\ 0.85 & \text{if } k \notin \text{tokens}(s) \;\land\; \exists\, k' \in \text{Syn}(k) \cap \text{tokens}(s) \\ 0.00 & \text{otherwise} \end{cases}$$

Then the **focus ratio** is bounded cleanly in $[0, 1]$:

$$\text{focus\_ratio}(s, r) = \frac{\text{hits}(s, K_r)}{\max(1, |K_r|)}$$

Check `A1` right away:
* Query keywords $K_r = \{\text{environmental}, \text{compliance}, \text{fee}, \text{pay}, \text{december}, \text{2023}\}$ ($|K_r| = 6$).
* On `"tariff penalty in 2023"`: $\text{focus\_ratio} = \frac{1}{6} = \mathbf{0.167} < 0.50$ $\implies$ **Rejected as collateral overlap!**

### Step 2: Epistemic Sufficiency $\sigma(s, r) \in [0, 1]$
Let $V(s, T_r)$ indicate whether sentence $s$ contains an entity-valid syntactic match for expected answer type $T_r$ (`YEAR`, `MONEY`, `DURATION_OR_NUM`, `ORG_OR_PERSON`, `LOCATION`, `GENERAL`), and let $\text{Hedge}(s)$ / $\text{Vague}(s)$ flag rumors or vague words (`"suggested"`, `"substantial"`, `"unverified"`):

$$\sigma(s, r) = \begin{cases}
0.95 & \text{if } V \land \neg\text{Hedge} \land \neg\text{Vague} \land \text{focus\_ratio} \ge 0.65 \land (T_r \neq \text{GENERAL} \lor \text{is\_raw}) \\
0.80 & \text{if } V \land \neg\text{Hedge} \land \neg\text{Vague} \land 0.50 \le \text{focus\_ratio} < 0.65 \land (T_r \neq \text{GENERAL} \lor \text{is\_raw}) \\
0.45 & \text{if } V \land T_r = \text{GENERAL} \land \neg\text{is\_raw} \quad \text{(Open-ended summary cap!)} \\
0.30 & \text{if } V \land (\text{Hedge} \lor \text{Vague}) \quad \text{(Rumor/vague needs verification!)} \\
0.25 & \text{if } V \land \text{focus\_ratio} < 0.50 \quad \text{(Collateral 1-word overlap)} \\
0.05 & \text{if } \neg V \quad \text{(Topical mention, missing concrete value)}
\end{cases}$$
*(And if both a target entity and a rival entity appear in the same sentence $s$, $\sigma$ is multiplied by $0.40$ because ownership is ambiguous!)*

Notice the magic threshold **`0.70`**:
* **Above `0.70` (`0.80`, `0.95`):** Sufficient! No need to expand.
* **Below `0.70` (`0.45`, `0.30`, `0.25`, `0.05`):** Insufficient! Demands raw verification.

### Step 3: Deriving `HiddenClue` From Information Loss
When raw text $c_i$ is compressed into summary $u_i$, the compression loses information whenever the raw text matches *more* focus terms of $r$ than the summary does:

$$\text{HiddenClue}(i, r) = \max\!\Big(0,\; \text{focus\_ratio}(c_i, r) - \text{focus\_ratio}(u_i, r)\Big)$$

Notice why bounded `focus_ratio` $\in [0, 1]$ works cleanly without Z-score normalization:
* If you Z-scored `raw` and `summary` *independently* ($\frac{M_{\text{raw}}-\mu_{\text{raw}}}{\sigma_{\text{raw}}} - \frac{M_{\text{sum}}-\mu_{\text{sum}}}{\sigma_{\text{sum}}}$), different corpus means $\mu$ and variances $\sigma$ could create fake positive differences even when $u_i$ preserved 100% of $c_i$'s information!
* Because `focus_ratio` uses the exact same denominator $|K_r|$ on **both** $c_i$ and $u_i$, $\text{focus\_ratio}(c_i, r) - \text{focus\_ratio}(u_i, r)$ equals **$0$** whenever the summary preserves all query concepts, and spikes strictly $> 0$ whenever compression omitted query concepts!

### Step 4: Total Epistemic Upgrade Gap (`L874-L881`)
For an uncovered requirement $r$:
$$\text{VisGap}(i, r) = \text{topic}(u_i, r) \cdot \big(1 - \sigma(u_i, r)\big)$$
$$\text{Gap}(i, r) = \text{VisGap}(i, r) + 1.5 \cdot \text{HiddenClue}(i, r) + 0.6 \cdot \big(0.8\,\text{focus\_ratio}(c_i, r)\big)\cdot\mathbb{I}\big(\text{HiddenClue}(i,r) > 0.12\big)$$

---

## 3. Every Sign & Symbol Decoded

| Symbol | Meaning |
| :---: | :--- |
| $K_r,\; \|K_r\|$ | List of stemmed focus keywords for requirement $r$, and how many there are. |
| $\text{Syn}(k)$ | Concept synonyms of keyword $k$ (e.g., `fine` for `penalty`). |
| $\exists$ | "There exists at least one." |
| $\cap$ | Set intersection (elements in **both** sets). |
| $\neg$ | Logical **NOT** (e.g. $\neg\text{Hedge}$ = "NOT hedged"). |
| $\lor$ | Logical **OR**. |
| $V(s, T_r)$ | Boolean: did sentence $s$ contain a concrete pattern of type $T_r$ (`YEAR`, `MONEY`, etc.)? |
| $\sigma(s, r)$ | Epistemic sufficiency score in $[0, 1]$ (`sufficiency`). |
| $\text{HiddenClue}(i, r)$ | Extra focus coverage hidden in raw text $c_i$ that summary $u_i$ missed. |
| $\text{VisGap}(i, r)$ | Uncertainty visible from reading the summary alone: $\text{topic} \cdot (1 - \sigma)$. |
| $\mathbb{I}(\text{cond})$ | Indicator function: equals `1` if condition is true, `0` otherwise. |

---

## 4. Feynman-Style Everyday Example

Think of a **restaurant health-inspection summary card**:
* **Visible Gap:** The card says *"Kitchen had violations."* What violations? No details! $\implies \sigma = 0.05$, huge Visible Gap!
* **Hedged / Rumor ($\sigma = 0.30$):** Card says *"Unconfirmed rumors suggested 12 violations."* Might be wrong $\implies$ check the official folder!
* **Collateral 1-word match ($\sigma = 0.25$):** You asked *"Did they pass the **fire sprinkler test** in **2024**?"* A card saying *"Passed **2024** pastry inspection"* only matches `1/4` of your words (`"2024"`). Don't trust it!
* **`HiddenClue`:** You asked *"What was the **final** fine **after appeal**?"* Card says *"Fined \$5,000 in 2024."* Looks finished! But your index peeks inside the full folder and sees the words **`"appeal"`** and **`"final"`** that weren't on the card $\implies$ `HiddenClue` screams *"Wait—open this folder!"*
* **Open-ended `"Why"` ($\sigma = 0.45$):** You asked *"Why did the roof leak?"* A 1-line card can never prove it listed *all* causes—so never stop at the card!

---

## 5. Real-World Verification

On our **Adversarial Suite (`B = 150`)**:
* Before these equations (`v7`): BAMR scored **`16.7%`** (`A1: 0%`, `A2: 0%`, `A3: 50%`).
* With `focus_ratio`, `GENERAL` summary cap, and `HiddenClue` (`v8`/`v1.0`): BAMR jumped to **`100.0%` recall** using just **`80.0 / 150` tokens**!
