# 02. Chronological Evolution & Flaw Log (`v1` $\to$ `v1.0`)

Every real algorithm evolves by building a hypothesis, stress-testing it until it breaks, diagnosing *why* it broke, and fixing the underlying rule. Below is the exact unvarnished log of what happened at every milestone.

---

## Stage 1: Auditing Early Prototypes (`v1`–`v5`) — Catching Hidden Oracles

### What Was Built
* `v1` (`bamr_experiment.py`): 40-doc FinTech Alpha simulation comparing Naive Top-$K$, Pure Summaries, Greedy Knapsack, and BAMR v2.
* `v3` (`bamr_v3_experiment.py`): Added `tiktoken` and real Okapi BM25.
* `v5` (`bamr_v5_generic_benchmark.py`): Introduced triplet proximity binding $\beta(E, R, V)$ and 10 FinTech questions evaluated with Amazon Nova Micro.

### Flaws Exposed by Audit
1. **`v1` Oracle Boolean:** `generate_corpus()` hardcoded `"needs_raw": True` on exact target docs and `False` on all 37 distractors, and `retrieve_bamr_v2()` literally checked `if item["doc"]["needs_raw"]`. Also, `survey_cap = int(220 * 0.35) = 77` matched the exact word sum of the top 4 summaries (`19 + 19 + 20 + 19 = 77`).
2. **`v3` Stopping Oracle:** `retrieve_bamr_v3()` called `verify_ground_truth()` *inside* the retriever loop—peeking at `"2017"`, `"Sequoia Heritage"`, and `"$4.35 million"` to decide when to stop.
3. **`v5` Answer-Regex Oracle:** `BENCHMARK_SPECIFICATIONS` passed exact answer patterns (`r"\b(elena|marcus)\b"`, `r"\bsarah\s+jenkins\b"`, `r"\$4\.35\s*(million|m)?"`) and `is_unanswerable=True/False` directly into `retrieve_bamr_v5()`, alongside hardcoded `KNOWN_RIVALS = ["beta", "gamma"]`.

**Decision:** Freeze all oracle prototypes as historical notes and build **`v6` (Zero-Oracle)** from scratch where every algorithm receives strictly `(query, corpus, budget)`.

---

## Stage 2: `v6` (Zero-Oracle) — Removing Answer Keys Exposes Lexical & Decoy Flaws

### What Changed
* Built syntactic `parse_query_requirements(query)` inferring expected **types** (`YEAR`, `MONEY`, `ORG_OR_PERSON`, `LOCATION`, `GENERAL`) purely from question grammar.
* Added automatic rival detection and hedged/rumor detection (`"reports circulating"`, `"suggested"`, `"unverified"`).

### Initial `v6` Failures Observed
1. **Single-Character Token Drop:** `len(w) > 1` stripped `"b"` from `"Series B"`, collapsing `"Series B"` into `"series"` so `"Series A"` falsely satisfied `"Series B"`.
2. **Morphological/Concept Gap:** Query `"penalty"` failed to match `"fines"` in `alpha_fca_settlement`.
3. **Unhedged Rumor Halt:** `alpha_rumor_leak` (*"Reports circulating in 2023 suggested... $8.2M"*) matched `2023` + `$` and caused premature halting.

### Fix & `v6` Outcome
* Preserved `series_a`/`series_b` compound tokens, added light stemming + `penalty <-> fine` bridging, and capped hedged/rumor summaries below the `0.70` halt threshold (`0.30`).
* **Result:** `v6` hit **`95.2%`** (`160.0 / 220 tk`, 0 traps) on FinTech `B=220` and **`100.0%`** (`115.3 / 160 tk`) on out-of-domain **Project Helios**.
* **Remaining `v6` Flaw:** `F4_MultiHop_3Facts` scored **`67%`** instead of `100%`, because `beta_series_b` and `gamma_fine` decoys crowded the 40% survey, running out of budget before reaching `alpha_fca_settlement`.

---

## Stage 3: `v7` (Math-Fixed) + Adversarial Probes — The Self-Sabotage Paradox

### What Changed
1. **Dual-Index Discovery + `HiddenClue`:** Scored `raw_text` in memory at **0 context tokens** to compute `max(0, match_raw - match_summary)`.
2. **Shared `SoftBM25Searcher`:** Applied stemming + symmetric concept groups fairly across **all 5 algorithms**.
3. **Entity-Consistent Submodular Survey:** Down-weighted rival-entity docs ($\alpha = 0.12$) and rewarded covering *uncovered* requirements.
4. **Added 3 Adversarial Probes (`Project Orion`):**
   * `A1_BadStickyNote`: Summary hides the topic (*"routine administrative paperwork"*), raw holds *"$2.10 million environmental compliance fee"*.
   * `A2_FakeConfidence`: Summary says *"$5.00 million tariff penalty in 2023"*, raw reveals *"overturned on appeal... reduced to $1.20 million"*.
   * `A3_WhyMultiCause`: Summary gives 1 cause (*"coolant valve corroded"*), raw has 2 causes (*"+ wrong breaker panel"*).

### What `v7` Fixed vs. What Broke
* **Fixed FinTech:** FinTech `B=220` hit **`100.0%`** (`143.0 tk`); FinTech Tight `B=160` jumped from `81.0%` $\to$ **`95.2%` (`119.0 tk`)**.
* **Broke Helios & Adversarial Probes:** Helios `E3_MultiHop` dropped from `100%` $\to$ `67%`, and Adversarial Probes collapsed to **`16.7%` (`52.0 / 150 tk`)** (`A1: 0%`, `A2: 0%`, `A3: 50%`)!

### Root Cause Diagnosed: The Self-Sabotage Paradox
All 4 failures came from **one flaw in BAMR's own early-stopping rule**—it was far too gullible:
1. **Collateral 1-Word Satisfaction (`A1`, `E3`):** `adv_fake_confidence_appeal` matched just **1 word** (`"2023"`) + `$5.00M` out of 6 query keywords (`environmental`, `compliance`, `fee`, `pay`, `december`, `2023`), falsely certifying `req_1_money` and halting at 52 tokens—ignoring `adv_bad_sticky_note`'s huge `HiddenClue`!
2. **`HiddenClue` Ignored at Halt Check (`A2`):** Even though `raw_text` matched `"appeal"` and `"settled"` while `summary` didn't, the halt check only tested summary sufficiency.
3. **Summary Halting on Open-Ended `"Why"` (`A3`):** Finding 1 plausible cause in a summary triggered halting, missing the 2nd cause in raw text.

---

## Stage 4: `v8` (Zero-Residual Certified Stopping) — Fixing the Stopping Paradox

### What Changed
Inverted the burden of proof: *"Use summaries to scout wide and keep settled facts cheap—but **never** trust a summary to halt early unless there is **zero mathematical residual** left in the raw index."*
1. **Focus-Term Ratio Gate:** Require `focus_ratio >= 0.50` in an entity-bound clause (kills `A1` 1-word overlap).
2. **Closed-Slot vs. Open-Ended Gate:** Cap `GENERAL` (`"Why"`/`"How"`) sufficiency at `0.45 < 0.70` at `SUMMARY` tier, forcing `RAW` verification (`A3`).
3. **Zero-Residual `HiddenClue` Veto:** Block early halting whenever **either** same-doc residual (`req_raw - req_sum > 0.12`, fixing `A2`) **or** corpus-wide raw residual (`A1`) exists.

### `v8` Outcome
* **100.0%** on FinTech `B=220` (`162.7 tk`), **95.2%** on FinTech Tight `B=160` (`125.3 tk`), **100.0%** on Project Helios (`92.0 tk`), and **100.0%** on Adversarial Probes `A1`–`A3` (`78.7 / 150 tk`)!

---

## Stage 5: Real-World Reality Check — Freezing `v8` on 50 HotpotQA Questions

### What Happened
We froze `v8` untouched and tested it on **50 real Wikipedia multi-hop questions (`HotpotQA` validation distractor split)** using Lead-1 sentences as summaries (`avg 1,331.9 raw / 349.9 summary tk` per 10-doc question).
* **Result:** `v8` lost to baselines on real Wikipedia data (`60.5%` Support Recall at `B=250` vs Greedy `71.3%`; `71.7%` at `B=400` vs Greedy `87.0%`).

### 3 Real-World Flaws Exposed by HotpotQA
1. **Single-Entity Assumption:** Real comparison questions name **2+ entities** (`Q[3]: "Laleli Mosque and Esma Sultan Mansion"`). Picking only 1 entity caused inconsistent scoring on the 2nd entity.
2. **2nd-Hop Bridge Blindness:** In bridge questions (`Q[1]: "...woman who portrayed Corliss Archer in Kiss and Tell"`), the Hop-2 article (`Shirley Temple`) contains **zero** words from `"Kiss and Tell"`. Single-shot BM25 couldn't find it.
3. **Leaving ~24% of Budget Unused on 1-Clause Questions:** HotpotQA questions are usually 1 sentence, so `v8` sometimes halted at `305 / 400` tokens after 1 plausible hit while missing Hop 2.

---

## Stage 6: `v9` / `v1.0` (`bamr.py`) — Production Upgrade & 50-Doc Scale Proof

### What Changed
1. **Multi-Entity Set Coverage ($E_Q$):** Extract *all* named entities & quoted titles; use submodular coverage across all of $E_Q$.
2. **Iterative Bridge-Entity Discovery:** Extract salient proper nouns from top hits (e.g. `"shirley temple"` from `Kiss and Tell`) and feed them back to pull Hop-2 documents.
3. **Safe Dominance & Conditional Halting:** Early halting requires all entities covered, zero raw residuals, and zero uninspected active bridges; otherwise BAMR keeps expanding/backfilling inside budget $B$.
4. **Move 1 Bridge-Halt Calibration:** Restricted bridge-chasing to `need_bridge_chase = bool(uncovered_reqs) or is_complex_hop`, preventing FinTech settled facts (`"Elena Rostova"`) from blocking early halting (bringing FinTech `B=220` back down from `216.6` $\to$ `196.6` tokens at `100.0%`).

### `v1.0` Outcome Across Both 10-Doc and 50-Doc Scale HotpotQA
* **10-Doc HotpotQA (`B=250`):** BAMR `#1` in **All-Facts Hit (`50.0%`)** and **Answer Present (`78.0%`)**, beating Top-$K$, Greedy, and Parent-Child.
* **50-Doc Scale HotpotQA (`6,870 raw tk/query`):** Greedy Knapsack dropped sharply due to the real-world Short-Distractor Trap (`58.0%` All-Facts Hit at `B=400`), while **BAMR beat Top-$K$ and Greedy across the board** at both `B=250` (`46.0%` All-Facts `#1`, `72.0%` Ans) and `B=400` (`62.0%` All-Facts, **`84.0%` Answer Present `#1`**) using the **fewest tokens** (`224.4` and `356.5`).

---

## Stage 7: Reviewer Ablation (`v2 Math-Up` vs. `v1.0`) & Final `TextRank+MMR` Fallback

### Hypothesis Tested (`bamr_math_v2_test.py`)
Tested 4 reviewer-suggested mathematical upgrades:
1. `TextRank + MMR` extractive auto-digests (removing pre-computed summary requirement),
2. Entity-guarded RM3 pseudo-relevance feedback,
3. Shared-scale score normalization,
4. Unified dynamic marginal-gain switching (eliminating the fixed `40%` survey split).

### Empirical Verdict
* **Unified Dynamic Switching Regressed on HotpotQA:** After adding 1–2 digests, `ROI_upgrade` overtook `ROI_add`, causing `v2` to stop scouting wide too early (leaving ~112/400 tokens unused and dropping **-14% to -18% Answer Presence** across all 4 HotpotQA setups). **The ~40% explicit survey phase in `v1.0` proved essential for multi-hop recall.**
* **Unweighted TextRank Dropped Lead Sentences:** On raw-only 50-doc HotpotQA `B=400`, `Parent-Child` dropped from `82.8%` (Lead-1) to `67.0%` (TextRank).
* **Final Resolution (`bamr.py`):** Kept `v1.0`'s retrieval loop 100% intact, and added **Position-Weighted TextRank + MMR** (boosting lead sentences via $1 + \frac{0.65}{1+i}$) inside `prepare_corpus()` strictly as an automatic fallback when `"summary"` is omitted—lifting Raw-Only 50-doc HotpotQA `B=400` from `69.8%` $\to$ `71.4%` Support Recall and `70.0%` $\to$ **`78.0%` Answer Presence** (`#1`) with **zero regression** when summaries are provided.
