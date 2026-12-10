# 04. Multiple-Choice Knapsack & Marginal Upgrade Cost

> **Code connection:** `retrieve_bamr` states and `upgrade_cost` in [bamr.py](file:///E:/bamr_experiment/bamr.py#L605-L905)

---

## 1. The Problem Before the Formula

All 4 baselines in Module 03 force a **rigid all-or-nothing** world:
* Either every chosen document is `SUMMARY` (loses details), **or**
* Every chosen document is `RAW` (burns through budget $B$ instantly).

Why can't a single prompt contain **both**?
* Keep `doc_origin` (*"FinTech Alpha was founded in 2017 in Zurich..."*) as a **23-token summary** because it *already* answers `"year founded"`.
* Upgrade `doc_fca_settlement` (*"...issuing substantial fines"*) to its **67-token raw text** so we get the exact `"$4.35 million"` figure!

---

## 2. First-Principles Derivation: Multiple-Choice Knapsack (MCKP)

### Step 1: Expanding $\{0, 1\}$ to $\{0, 1, 2\}$
Instead of a binary switch $x_i \in \{0, 1\}$ per document, give each document $i$ **three mutually exclusive choices**:

$$x_i \in \{0, 1, 2\}$$

* $x_i = 0$: **Absent** $\implies \text{cost}(0) = 0$
* $x_i = 1$: **Summary tier ($u_i$)** $\implies \text{cost}(1) = |u_i|$
* $x_i = 2$: **Raw tier ($c_i$)** $\implies \text{cost}(2) = |c_i|$

In combinatorial optimization, choosing *at most one option* out of multiple resolution classes $\{0, 1, 2\}$ per group $i$ under a capacity limit $B$ is the **Multiple-Choice Knapsack Problem (MCKP)**.

### Step 2: Deriving Marginal Upgrade Cost ($\Delta_i$)
Suppose document $i$ is **already** sitting in our working set at `SUMMARY` tier ($x_i = 1$). We already paid $|u_i|$ tokens out of budget $B$.
Now we ask: *"How many **extra** tokens does it cost to swap summary $u_i$ out and replace it with full raw $c_i$?"*

$$\Delta_i = \text{cost}(x_i = 2) - \text{cost}(x_i = 1) = |c_i| - |u_i|$$

Look at the Upgrade Return-On-Investment (ROI) formula (`bamr.py` lines 866, 891):

$$\text{ROI}_{\text{upgrade}}(i) = \frac{\text{Rel}_{\text{eff}}(i) \cdot \text{UpgradeWeight}(i)}{\max(1,\; |c_i| - |u_i|)}$$

Notice why dividing by $\Delta_i = |c_i| - |u_i|$ (and **not** $|c_i|$!) is mathematically right:
* You already spent $|u_i|$ tokens during the survey.
* Replacing $u_i$ with $c_i$ removes $u_i$ from the prompt and puts $c_i$ in its place—so the net increase in prompt size is strictly $|c_i| - |u_i|$.
* $\max(1, \Delta_i)$ guards against division by zero if a short 1-sentence document has $|c_i| = |u_i|$ (in which case upgrading to raw costs `0` extra tokens—free verification!).

---

## 3. Every Sign & Symbol Decoded

| Symbol | Meaning |
| :---: | :--- |
| $x_i \in \{0, 1, 2\}$ | State of document $i$: `0` = excluded, `1` = `SUMMARY`, `2` = `RAW`. |
| $\text{cost}(x_i)$ | Token cost consumed in state $x_i$: $0$, $\|u_i\|$, or $\|c_i\|$. |
| $\|u_i\|, \|c_i\|$ | Token length of summary $u_i$ and raw text $c_i$ (`summary_tokens`, `raw_tokens`). |
| $\Delta_i$ | **Marginal upgrade cost**: $\|c_i\| - \|u_i\|$ (`upgrade_cost` in `bamr.py`). |
| $\max(1, \Delta_i)$ | Safety floor: equals $\Delta_i$ when $\Delta_i \ge 1$, or $1$ if $|c_i| \le |u_i|$ so we never divide by zero. |
| $\text{Rel}_{\text{eff}}(i)$ | Effective entity-consistent relevance of document $i$ (`effective_rel`). |
| $\text{UpgradeWeight}(i)$ | Total epistemic gap + bridge + entity bonus driving the upgrade need (`upgrade_weight`). |

---

## 4. Feynman-Style Everyday Example

Imagine you already bought a **\$20 movie ticket** (`summary`), and at the counter they offer an upgrade to **IMAX VIP for \$35 total** (`raw`).
How much extra cash do you pull out of your wallet right now?
Not \$35—you only pay **$\$35 - \$20 = \$15$** (`upgrade_cost`)!

If you divide the excitement of IMAX by \$35, you'd underestimate how cheap the upgrade actually is. Dividing by the **incremental cost \$15** tells you the true bang-for-your-buck of upgrading!

---

## 5. Real-World Example

In our **Project Helios (`B = 160`)** benchmark (`bamr.py`):
* `helios_architecture` (`summary = 20 tk`, `raw = 48 tk`): its summary *already* states `"launched in 2020 in Seattle"`. Keeping $x_1 = 1$ costs **20 tokens** (saving 28 tokens!).
* `helios_outage_root` (`summary = 19 tk`, `raw = 52 tk`): its summary says `"major database outage"` without the duration or engineer's name. Upgrading $x_2: 1 \to 2$ costs only $\Delta_2 = 52 - 19 = \mathbf{33}$ extra tokens!
* By keeping settled facts at $x = 1$ and paying $\Delta$ only where needed, BAMR got **100.0% recall in 92 / 160 tokens** while Top-$K$ spent 150.3 tokens for 88.9%!
