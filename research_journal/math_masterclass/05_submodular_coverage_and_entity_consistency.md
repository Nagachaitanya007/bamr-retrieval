# 05. Submodular Set Cover & Entity Consistency $\alpha(d, E_Q)$

> **Code connection:** `compute_entity_consistency` and Phase 1 Survey in [bamr.py](file:///E:/bamr_experiment/bamr.py#L412-L424) & [L659-L708](file:///E:/bamr_experiment/bamr.py#L659-L708)

---

## 1. Two Problems That Break Simple Survey Ranking

Suppose our question is:
> *"In what year was FinTech Alpha founded, who led their Series B, and what was their 2023 penalty?"*

If Phase 1 simply picks summaries sorted by raw BM25 relevance:
1. **The Duplicate Hoarding Problem:** Suppose the database has 4 memos about `FinTech Alpha Series B`. All 4 rank near the top, filling the 40% survey with Series B memos while completely ignoring the 2023 penalty!
2. **The Decoy Crowding Problem:** Documents about `FinTech Beta` (Series B) and `FinTech Gamma` (2023 penalty) share 80% of the same words and crowd out `FinTech Alpha`.

We solve these mathematically using **Submodular Coverage** and **Entity Consistency ($\alpha$)**.

---

## 2. First-Principles Derivation: Submodular Diminishing Returns

### What Does "Submodular" Mean?
A set function $F(S)$ is **submodular** if adding a new element $d$ gives **more** marginal value when set $S$ is small/empty than when $S$ already covers that topic:
$$F(A \cup \{d\}) - F(A) \;\ge\; F(B \cup \{d\}) - F(B) \quad \text{whenever } A \subseteq B$$

*(Classic theorem by Nemhauser, Wolsey & Fisher, 1978: greedy selection on a monotone submodular function achieves at least $1 - \frac{1}{e} \approx 63.2\%$ of the NP-hard global optimum!)*

### How `bamr.py` Builds Submodular Coverage (`L663–L707`)
We track a coverage state $\text{cov}_r \in [0, 1]$ for every requirement $r \in R$, starting at $\text{cov}_r = 0$, and $\text{cov}_e \in \{0, 1\}$ for every query entity $e \in E_Q$.

When considering adding digest $i$ to survey set $S$, we weight each requirement $r$ by **how uncovered it still is** ($1 - \text{cov}_r$):

$$\text{SurveyGain}(i \mid S) = \frac{\alpha(d_i, E_Q) \cdot \Big[\, 2.5 \sum_{e \in E_Q \cap d_i} (1 - \text{cov}_e) + 1.8 \sum_{r \in R} (1 - \text{cov}_r)\, m(d_i, r) + 0.35\, S_{\text{disc}}(i, Q) \,\Big]}{\max(1, |u_i|)}$$

Once digest $i$ is added to $S$, each requirement's coverage updates multiplicatively:

$$\text{cov}_r^{\text{new}} = 1 - (1 - \text{cov}_r)\big(1 - 0.6 \cdot m(d_i, r)\big)$$

Look at the math of that update:
* Initially $\text{cov}_r = 0$ (uncovered weight $= 1.0$).
* Doc 1 matches $r$ strongly ($m = 1.0$) $\implies \text{cov}_r = 1 - 1.0(1 - 0.6) = \mathbf{0.60}$ (remaining uncovered weight drops to $1 - 0.60 = \mathbf{0.40}$).
* Doc 2 also matches $r$ ($m = 1.0$) $\implies \text{cov}_r = 1 - 0.40(0.40) = \mathbf{0.84}$ (remaining uncovered weight drops to $\mathbf{0.16}$!).
* Meanwhile, an untouched requirement $r_3$ still has remaining uncovered weight $\mathbf{1.00}$ — **6.25x higher priority** than $r_1$!

### Why Keep the `40%` Survey Cap? (`L660`)
In our reviewer ablation (`bamr_math_v2_test.py`), we tested deleting the explicit $B_{\text{survey}} = \min(B, \max(45, \lfloor 0.40 B \rfloor))$ cap and switching dynamically after 1–2 docs.
* Result: Dynamic switching jumped to upgrading Doc 1 too early, starving multi-hop discovery and dropping Answer Presence by **-14% to -18%** on HotpotQA!
* Why? Because an explicit $40\%$ scout phase guarantees we **always** scan broad enough to spot Hop-2 / comparison docs before committing heavy raw tokens.

---

## 3. First-Principles Derivation: Entity Consistency $\alpha(d, E_Q)$

From Bayes' rule, the probability that document $d$ actually describes the user's target entity $e \in E_Q$ drops sharply if $d$ talks exclusively about a sibling/rival entity $r \in R(d, E_Q)$ (`FinTech Beta` vs `FinTech Alpha`):

$$\alpha(d, E_Q) = \begin{cases}
1.00 & \text{if } |E_Q \cap d| > 0 \;\land\; R(d, E_Q) = \emptyset \\
0.85 & \text{if } |E_Q \cap d| > 0 \;\land\; R(d, E_Q) \neq \emptyset \\
0.65 & \text{if } |E_Q \cap d| = 0 \;\land\; R(d, E_Q) = \emptyset \\
0.12 & \text{if } |E_Q \cap d| = 0 \;\land\; R(d, E_Q) \neq \emptyset
\end{cases}$$

Notice the **Multi-Entity Protection**:
If the query is *"Are the **Laleli Mosque** and **Esma Sultan Mansion** in the same neighborhood?"*, then $E_Q = \{\text{laleli mosque}, \text{esma sultan mansion}\}$. Neither target entity is ever placed in $R(d, E_Q)$—so $\alpha = 1.00$ for **both**!

---

## 4. Every Sign & Symbol Decoded

| Symbol | Meaning |
| :---: | :--- |
| $S$ | Current set of documents already added to the survey (`working_set`). |
| $E_Q$ | Set of all named entities/titles extracted from the query (`query_entities`). |
| $R(d, E_Q)$ | Rival/sibling entities in $d$ that share a prefix with $E_Q$ but are not in $E_Q$. |
| $\land$ | Logical **AND** ("both conditions are true"). |
| $\emptyset$ | The **empty set** ("zero items"). |
| $\alpha(d_i, E_Q)$ | Multiplicative entity consistency score in $\{0.12, 0.65, 0.85, 1.00\}$. |
| $\text{cov}_e \in \{0, 1\}$ | `1` if entity $e$ is already covered by a doc in $S$; `0` if still missing. |
| $\text{cov}_r \in [0, 1]$ | Current fractional survey coverage of requirement $r$ (`survey_cov[r]`). |
| $1 - \text{cov}_r$ | **Remaining uncovered need** for requirement $r$. |
| $m(d_i, r)$ | Combined requirement match: $\max(\text{focus\_sum}(i,r),\; 0.90\cdot \text{focus\_raw}(i,r))$. |
| $S_{\text{disc}}(i, Q)$ | Zero-context-cost discovery score: $\max(\text{BM25}_{\text{sum}}, 0.90\cdot\text{BM25}_{\text{raw}})$. |
| $\lfloor 0.40 B \rfloor$ | Floor of $40\%$ of token budget (`int(budget * 0.40)`). |

---

## 5. Feynman-Style Everyday Example

Imagine sending **scouts out to map 3 treasure islands** before digging:
* **Without Submodular Diminishing Returns:** All 4 scouts visit Island A because Island A has the brightest lighthouse—and nobody visits Islands B or C.
* **With Submodular Diminishing Returns:** Once Scout 1 radios *"Found Island A!"*, the bonus for checking Island A drops by 60%, so Scout 2 immediately heads for Island B, and Scout 3 heads for Island C.
* **With $\alpha$ (Entity Consistency):** If a radio signal comes from `"Treasure Island Beta"` instead of `"Treasure Island Alpha"`, its score gets cut by 88% ($\times 0.12$) so scouts don't chase fake islands!
