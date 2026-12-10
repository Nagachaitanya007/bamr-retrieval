# 07. 2-Hop Bridge Discovery & Zero-Residual Certified Halting

> **Code connection:** `extract_bridge_entities`, `harvest_bridges_from_ws`, and `can_certify_halt` in [bamr.py](file:///E:/bamr_experiment/bamr.py#L315-L335) & [L709-L860](file:///E:/bamr_experiment/bamr.py#L709-L860)

---

## 1. The Problem Before the Formula

On **HotpotQA**, we hit a classic multi-hop wall:
> *"What government position was held by the woman who portrayed Corliss Archer in the film **Kiss and Tell**?"*

Look at the two Wikipedia paragraphs:
* **Doc A (`Kiss and Tell`):** *"Kiss and Tell is a 1945 American comedy film starring then 17-year-old **Shirley Temple** as Corliss Archer."*
* **Doc B (`Shirley Temple`):** *"Shirley Temple Black... was an American actress... and also served as **Chief of Protocol** of the United States."*

Notice the mathematical impossibility for single-shot search:
* **Doc B** contains **zero** mention of `"Kiss and Tell"` or `"Corliss Archer"`.
* So $\text{BM25}(Q, \text{Doc B}) \approx 0$! Static Top-$K$ and Greedy Knapsack cannot see Doc B reliably.
* Agentic RAG systems (like IRCoT or Self-RAG) solve this by calling an LLM repeatedly to generate new search queries—slow and expensive.

BAMR solves it with **zero LLM calls** using **Graph Bridge Propagation**, protected by a **4-Lock Certified Halt**.

---

## 2. First-Principles Derivation: Zero-LLM Bridge Propagation

Think of documents as nodes in an entity co-occurrence graph:
1. Start at query entities $E_Q = \{\text{corliss archer}\}$.
2. After Phase 1 pulls high-relevance documents $S$ (e.g., `Kiss and Tell`), scan the top 3 items in $S$ (`harvest_bridges_from_ws`) for salient multi-word capitalized entities **not** in $E_Q$.
3. Extract bridge candidates $B_{\text{found}} = \{\text{shirley temple}, \dots\}$ with decaying confidence weight by discovery rank $k \in \{0, 1, 2, 3\}$:

$$w(b) = \max\!\big(0.5,\; \text{Rel}(d_{\text{parent}}) \cdot 0.85^k\big)$$

4. Compute the **Bridge Boost** for any corpus document $m$ mentioning bridge $b$:

$$\text{BridgeBonus}(m) = \max_{b \in B_{\text{found}}} \begin{cases} 2.0 \cdot w(b) & \text{if } b \in \text{summary}(m) \\ 1.6 \cdot w(b) & \text{if } b \in \text{raw\_text}(m) \\ 0.0 & \text{otherwise} \end{cases}$$

Look at what happens immediately:
* `Kiss and Tell` unlocks `b = "shirley temple"` with $w(b) > 0$.
* `doc_1_Shirley Temple` suddenly gets $\text{BridgeBonus} = 2.0 \cdot w(b)$ because `"shirley temple"` is right in its summary!
* Action 1 pulls `doc_1_Shirley Temple`, Action 2 upgrades both hops to `RAW`, and `"Chief of Protocol"` lands in context with **zero LLM calls**!

### Crucial Safety Rule (`need_bridge_chase`)
In `v9` early testing, chasing bridge entities even when all requirements were *already satisfied* caused BAMR to chase `"Elena Rostova"` inside settled facts (`216.6` tk instead of `196.6` tk on FinTech).
So bridge chasing activates **only when needed**:
$$\text{need\_bridge\_chase} = \big(\text{UncoveredReqs} \neq \emptyset\big) \;\lor\; \text{IsComparisonOrBridge}(Q)$$

---

## 3. First-Principles Derivation: The 4-Lock Certified Stopping Rule

Early stopping saves tokens *only* if you don't stop before the truth is complete. BAMR permits early halting (`break` before spending all of budget $B$) **if and only if** all 4 mathematical predicates hold simultaneously:

$$\text{CertifiedHalt} \iff \underbrace{\big(\text{UncoveredReqs} = \emptyset\big)}_{\text{Lock 1: All Slots Satisfied}} \;\land\; \underbrace{\big(\text{UncoveredEntities} = \emptyset\big)}_{\text{Lock 2: All } e \in E_Q \text{ Seen}} \;\land\; \underbrace{\big(\neg\text{UnverifiedBridge}\big)}_{\text{Lock 3: Active Bridges Checked}} \;\land\; \underbrace{\big(\text{AllRawResiduals} = 0\big)}_{\text{Lock 4: Zero HiddenClue}}$$

Where inside **Lock 1 + Lock 4**, a requirement $r$ is marked covered iff:
1. $\max_{i \in S} \sigma(i, r) \ge 0.70$ (unhedged, non-vague, `focus_ratio >= 0.50`, not a `GENERAL` summary),
2. **No value conflict:** $|\{\text{extracted\_val}(i, r) : i \in S,\, \sigma(i, r) \ge 0.70\}| \le 1$,
3. **No same-doc residual:** $\text{HiddenClue}(i, r) \le 0.12$ on any satisfying summary,
4. **No corpus-wide raw residual:** $\nexists\, d \notin S_{\text{RAW}}$ with $\alpha(d) \ge 0.80$ such that $\text{focus\_ratio}(c_d, r) > \max_{i \in S} \text{focus\_ratio}(i, r) + 0.15$ and $\text{focus\_ratio}(c_d, r) \ge 0.45$.

### Safe Dominance When Halt Is NOT Certified (`L888-L941`)
If `CertifiedHalt == False` (e.g., an ambiguous 1-clause HotpotQA question), BAMR **never leaves budget idle**:
* If no explicit gap exceeds $0.12$, remaining relevant summaries receive a baseline upgrade weight (`0.25`) so unused tokens convert into verified `RAW` text and unseen summaries backfill up to $B$.

---

## 4. Every Sign & Symbol Decoded

| Symbol | Meaning |
| :---: | :--- |
| $B_{\text{found}}$ | Dictionary of discovered bridge entity names $\to$ priority weights. |
| $w(b)$ | Confidence weight of bridge entity $b$, decaying by $0.85^k$ for rank $k$. |
| $\iff$ | "If and only if" (exact logical equivalence). |
| $\land,\; \lor,\; \neg$ | Logical **AND**, **OR**, **NOT**. |
| $\nexists$ | "There does **not** exist any..." |
| $S_{\text{RAW}}$ | Subset of documents in working set currently upgraded to `RAW` tier. |
| $\text{UncoveredReqs}$ | Query requirements that failed at least one of the 4 coverage checks. |
| $\text{UncoveredEntities}$ | Entities in $E_Q$ not yet present in any working-set document. |

---

## 5. Feynman-Style Everyday Example

Think of a **detective following a witness clue**:
1. **Bridge Discovery:** You are looking for *"who drove the getaway car in the Bank of Zurich heist?"* The bank security file mentions *"driver was **Marcus Vance**"* (`Bridge`). Now you don't search the file cabinet for `"Bank of Zurich"` anymore—you flip straight to the `"Marcus Vance"` folder!
2. **The 4-Lock Exit Door:** When is the detective allowed to close the case early and go home?
   * **Lock 1:** Every question from the judge has a solid, non-vague answer (and no two files disagree).
   * **Lock 2:** Every person/company named in the question has been checked.
   * **Lock 3:** Any new name (`Marcus Vance`) uncovered during the search has actually had its full folder opened—unless the case was already closed before that name popped up!
   * **Lock 4:** No other unopened folder in the filing cabinet matches the question keywords better than what's already on your desk.

---

## 6. Real-World Verification (`Q[1]` on HotpotQA, `B = 250`)

* **Naive Top-$K$:** Missed `"Chief of Protocol"` cleanly if Hop-2 didn't rank high (`70.0%` Answer Presence across 50 questions).
* **BAMR (`v1.0`):** Surveyed `Kiss and Tell` $\to$ discovered `'shirley temple'` $\to$ pulled `doc_1_Shirley Temple` $\to$ upgraded both hops to `RAW` $\to$ **100% Support Recall & `"Chief of Protocol"` inside `239 / 250` tokens** (`78.0%` Answer Presence `#1` across all 50 questions)!
