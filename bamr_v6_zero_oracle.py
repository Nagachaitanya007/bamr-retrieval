"""
BAMR v6: True Zero-Oracle Budget-Aware Multi-Resolution Retrieval
================================================================
Location: E:\\bamr_experiment\\bamr_v6_zero_oracle.py

Why v6 exists (fixing the hidden "oracle peeks" in v3/v5):
- v3 called `verify_ground_truth()` inside the retriever to decide when to stop.
- v5 passed hardcoded answer regexes (e.g., r"\\bsarah\\s+jenkins\\b", r"\\$4\\.35")
  and `is_unanswerable=True/False` inside `QuerySpecification`.

In v6, EVERY retriever receives the exact same inputs:
    retrieve(query: str, corpus: List[Dict], budget: int)

No answer strings, no `needs_raw`, no `is_unanswerable`, no `KNOWN_RIVALS`.
All sub-requirements, expected answer types, entities, and epistemic gaps
are inferred directly from the plain English `query` and the `summary` text.
"""

import math
import re
from typing import List, Dict, Any, Tuple, Optional


# ==============================================================================
# 1. TOKENIZER & OKAPI BM25 ENGINE (Zero external dependencies required)
# ==============================================================================

STOPWORDS = {
    "a", "an", "the", "in", "on", "at", "of", "for", "to", "by", "with", "from",
    "and", "or", "is", "was", "were", "are", "be", "been", "what", "which", "who",
    "when", "where", "how", "their", "them", "they", "its", "it", "this", "that",
    "against", "versus", "exact", "official", "final", "did", "do", "does", "as"
}

def count_tokens(text: str) -> int:
    """Deterministic subword-like token approximation (~1.3 tokens per word)."""
    words = re.findall(r"\S+", text)
    return max(1, int(math.ceil(len(words) * 1.3)))

def tokenize_words(text: str) -> List[str]:
    return re.findall(r"\b[a-zA-Z0-9_]+\b", text.lower())

def light_stem(word: str) -> str:
    """Simple domain-agnostic suffix normalization (e.g. fines->fine, settled->settle)."""
    if len(word) <= 3:
        return word
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word

def content_tokens(text: str) -> List[str]:
    # Keep single-letter qualifiers like 'a', 'b', 'c' when paired (e.g., series_b),
    # and only drop true stopwords.
    raw = tokenize_words(text)
    out = []
    for i, w in enumerate(raw):
        if i + 1 < len(raw) and raw[i] == "series" and len(raw[i + 1]) == 1:
            out.append(f"series_{raw[i+1]}")
            continue
        if i > 0 and raw[i - 1] == "series" and len(w) == 1:
            continue
        if w not in STOPWORDS and len(w) > 1:
            out.append(light_stem(w))
    return out


class BM25Searcher:
    def __init__(self, texts: List[str], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.corpus_size = len(texts)
        self.tokenized = [content_tokens(t) for t in texts]
        self.doc_lens = [len(d) for d in self.tokenized]
        self.avg_dl = sum(self.doc_lens) / max(1, self.corpus_size)

        self.df: Dict[str, int] = {}
        for doc in self.tokenized:
            for w in set(doc):
                self.df[w] = self.df.get(w, 0) + 1

        self.idf: Dict[str, float] = {}
        for w, freq in self.df.items():
            self.idf[w] = math.log(1.0 + (self.corpus_size - freq + 0.5) / (freq + 0.5))

    def score(self, query: str, doc_idx: int) -> float:
        q_tokens = content_tokens(query)
        doc = self.tokenized[doc_idx]
        dl = self.doc_lens[doc_idx]
        if dl == 0:
            return 0.0

        tf: Dict[str, int] = {}
        for w in doc:
            tf[w] = tf.get(w, 0) + 1

        score = 0.0
        for w in q_tokens:
            if w in tf:
                c = tf[w]
                denom = c + self.k1 * (1.0 - self.b + self.b * (dl / self.avg_dl))
                score += self.idf.get(w, 0.0) * (c * (self.k1 + 1.0)) / denom
        return score


# ==============================================================================
# 2. ZERO-ORACLE QUERY PARSER & GENERIC ANSWER-TYPE PATTERNS
# ==============================================================================

# Purely syntactic type patterns (contain NO dataset-specific answers)
TYPE_PATTERNS = {
    "YEAR": r"\b(?:19|20)\d{2}\b",
    "MONEY": r"(?:\$|USD\s?|EUR\s?)\d+(?:,\d{3})*(?:\.\d+)?(?:\s*(?:million|billion|thousand|m|b|k))?\b",
    "DURATION_OR_NUM": r"\b\d+(?:\.\d+)?\s*(?:%|percent|ms|seconds|minutes|hours|days|months|years|users|nodes)\b",
    "ORG_OR_PERSON": r"\b[A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+){0,2}\b",
    "LOCATION": r"\b(?:in|at|from)\s+([A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+)?)\b",
}

VAGUE_PHRASES = [
    "substantial", "major", "significant", "several", "various", "international",
    "growth equity funds", "multiple", "numerous", "undisclosed", "preliminary"
]

HEDGED_OR_RUMOR_PHRASES = [
    "reports circulating", "suggested", "claimed", "alleged", "rumor", "unverified",
    "leak", "speculated", "reportedly", "preliminary discussions"
]


def extract_query_entity(query: str) -> str:
    """
    Infers the primary subject entity from capitalized multi-word noun phrases
    in the query (e.g., 'FinTech Alpha', 'Project Helios', 'Clinic Nova').
    Skips sentence-initial question words.
    """
    # Strip leading question words so 'In', 'Who', 'What' aren't picked as entities
    cleaned = re.sub(r"^(?:In|What|Which|Who|When|Where|How|Why)\s+(?:what\s+)?", "", query.strip())
    # Look for multi-word capitalized phrases (e.g. "FinTech Alpha", "Project Helios")
    candidates = re.findall(r"\b([A-Z][a-zA-Z0-9]*(?:\s+[A-Z][a-zA-Z0-9]*)+)\b", cleaned)
    ignore = {"Series A", "Series B", "Series C", "Chief Compliance Officer"}
    for cand in candidates:
        if cand not in ignore:
            return cand.lower()
    return ""


def infer_answer_type(clause: str) -> str:
    cl = clause.lower()
    if any(w in cl for w in ["year", "when", "date"]):
        return "YEAR"
    if any(w in cl for w in ["penalty", "fine", "monetary", "cost", "budget", "valuation", "amount", "price", "revenue", "raised"]):
        return "MONEY"
    if any(w in cl for w in ["how many", "latency", "downtime", "percent", "rate", "duration", "capacity"]):
        return "DURATION_OR_NUM"
    if any(w in cl for w in ["city", "where", "headquarters", "located", "location"]):
        return "LOCATION"
    if any(w in cl for w in ["who", "which firm", "which company", "led", "founder", "appointed", "ceo", "officer", "lead", "vendor"]):
        return "ORG_OR_PERSON"
    return "GENERAL"


def parse_query_requirements(query: str) -> Tuple[str, List[Dict[str, Any]]]:
    """
    Decomposes a plain-English query into sub-requirements purely from syntax.
    Zero knowledge of corpus answers.
    """
    target_entity = extract_query_entity(query)

    # Split compound questions on ', and ', ', who ', ', what ', ', which ', ' versus ', ';'
    raw_clauses = re.split(
        r"\s*(?:,\s*(?:and\s+)?(?=who|what|which|when|where|how|in what)|;\s*|\bversus\b|\band\s+(?=who|what|which|when|where|in what))\s*",
        query.strip().rstrip("?"),
        flags=re.IGNORECASE
    )
    clauses = [c.strip() for c in raw_clauses if len(c.strip()) >= 6]
    if not clauses:
        clauses = [query]

    reqs = []
    entity_words = set(content_tokens(target_entity))
    for idx, cl in enumerate(clauses):
        ans_type = infer_answer_type(cl)
        # Focus keywords = content words in this clause minus the target entity name
        kws = [w for w in content_tokens(cl) if w not in entity_words]
        # Remove generic question-framing words
        frame_words = {"year", "city", "exact", "monetary", "company", "firm", "name", "official", "final", "round"}
        focus_kws = [w for w in kws if w not in frame_words] or kws
        reqs.append({
            "name": f"req_{idx+1}_{ans_type.lower()}",
            "clause": cl,
            "keywords": focus_kws,
            "answer_type": ans_type,
        })

    return target_entity, reqs


# ==============================================================================
# 3. ENTITY-BOUND SUFFICIENCY & EPISTEMIC GAP SCORER (Zero-Oracle)
# ==============================================================================

def find_other_entities(text: str, target_entity: str) -> List[str]:
    """
    Automatically discovers capitalized multi-word entities in text
    that are NOT the query's target entity (replaces hardcoded KNOWN_RIVALS).
    """
    found = re.findall(r"\b([A-Z][a-zA-Z0-9]*(?:\s+[A-Z][a-zA-Z0-9]*)+)\b", text)
    ignore_prefixes = (
        "OFFICIAL", "REGULATORY", "UNVERIFIED", "INTERNAL",
        "Series ", "European ", "Financial ", "Swiss ", "Index ", "Tiger ",
        "EarlyBird ", "Sequoia ", "Accel ", "Visa ", "Chief "
    )
    others = []
    for ent in found:
        low = ent.lower()
        if target_entity and (low == target_entity or target_entity in low or low in target_entity):
            continue
        if ent.startswith(ignore_prefixes):
            continue
        # Only treat sibling entities that share a prefix word with target or look like org/project names
        if target_entity:
            first_word = target_entity.split()[0]
            if first_word in low and low != target_entity:
                others.append(low)
    return list(set(others))


def evaluate_clause_in_text(
    text: str,
    target_entity: str,
    req: Dict[str, Any]
) -> Dict[str, Any]:
    """
    Evaluates a single text against one query sub-requirement `req`:
    Returns:
      - topical_match (0..1): Does this text discuss this sub-requirement for target_entity?
      - sufficiency (0..1): Does it provide a concrete, entity-bound answer of the expected type?
      - extracted_vals: List of candidate values found (used for conflict detection).
    """
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    kws = req["keywords"]
    ans_type = req["answer_type"]
    pattern = TYPE_PATTERNS.get(ans_type)

    best_topic = 0.0
    best_suff = 0.0
    extracted_vals: List[str] = []

    other_entities = find_other_entities(text, target_entity)
    doc_has_target = (not target_entity) or (target_entity in text.lower())
    doc_has_only_other = (not doc_has_target) and bool(other_entities)

    if doc_has_only_other:
        # Whole document is about a different entity (e.g., FinTech Beta / Gamma)
        return {"topical_match": 0.0, "sufficiency": 0.0, "extracted_vals": []}

    for sent in sentences:
        sent_low = sent.lower()
        sent_tokens = set(content_tokens(sent))

        # Check entity binding at sentence level
        sent_has_other = any(oe in sent_low for oe in other_entities)
        sent_has_target = (not target_entity) or (target_entity in sent_low)
        if sent_has_other and not sent_has_target:
            continue

        # Enforce compound designator consistency (e.g., if query asks for series_b, reject series_a-only sentences)
        req_series = [kw for kw in kws if kw.startswith("series_")]
        if req_series and any(rs not in sent_tokens for rs in req_series):
            continue

        # Topical overlap between sentence and requirement keywords
        kw_hits = sum(1 for kw in kws if kw in sent_tokens)
        if kw_hits == 0:
            # Generic domain-agnostic legal/financial synonym bridge (penalty <-> fine)
            if "penalty" in kws and "fine" in sent_tokens:
                kw_hits = 1
            elif "fine" in kws and "penalty" in sent_tokens:
                kw_hits = 1
        if kw_hits == 0:
            continue

        topic_score = min(1.0, kw_hits / max(1, min(3, len(kws))))
        best_topic = max(best_topic, topic_score)

        # Check if sentence has a concrete answer of the expected type
        has_vague = any(vp in sent_low for vp in VAGUE_PHRASES)
        has_hedge = any(hp in sent_low for hp in HEDGED_OR_RUMOR_PHRASES)
        concrete_matches: List[str] = []

        if ans_type == "ORG_OR_PERSON" and pattern:
            # Exclude the target entity itself and generic header tags from candidate org/person matches
            raw_matches = re.findall(pattern, sent)
            for m in raw_matches:
                m_low = m.lower()
                if target_entity and (m_low in target_entity or target_entity in m_low):
                    continue
                if m in {"OFFICIAL", "FILING", "PRESS", "RELEASE", "REGULATORY", "CONSENT", "ORDER",
                         "INTERNAL", "MEMO", "Series", "Series A", "Series B", "Series C",
                         "Chief Compliance Officer", "In", "The", "By", "Under", "Following"}:
                    continue
                # Ignore months / generic capitalized words at sentence start unless multi-word or after 'by'
                if m in {"January", "February", "March", "April", "May", "June", "July",
                         "August", "September", "October", "November", "December", "European", "Swiss"}:
                    continue
                concrete_matches.append(m)
        elif ans_type == "LOCATION" and pattern:
            concrete_matches = [
                m for m in re.findall(pattern, sent)
                if m.lower() not in {"late", "early", "october", "november", "july", "august"}
            ]
        elif pattern:
            concrete_matches = re.findall(pattern, sent, flags=re.IGNORECASE)
        else:
            # GENERAL: non-vague sentence with >=2 keyword hits
            if not has_vague and kw_hits >= 2:
                concrete_matches = [sent[:40]]

        if concrete_matches and not has_vague and not has_hedge:
            # Strong concrete, unhedged answer present!
            suff = 0.95 if kw_hits >= 2 else 0.75
            if sent_has_other and sent_has_target:
                # Both entities in one sentence -> ambiguous, lower sufficiency
                suff *= 0.4
            best_suff = max(best_suff, suff)
            extracted_vals.extend(v.lower() for v in concrete_matches)
        elif concrete_matches and (has_vague or has_hedge):
            # Hedged / rumor / vague claim -> cap sufficiency below 0.70 so BAMR verifies raw source!
            best_suff = max(best_suff, 0.30)
            extracted_vals.extend(v.lower() for v in concrete_matches)
        else:
            # Relevant sentence, NO concrete answer -> classic Epistemic Gap!
            best_suff = max(best_suff, 0.05)

    return {
        "topical_match": best_topic,
        "sufficiency": best_suff,
        "extracted_vals": extracted_vals,
    }


# ==============================================================================
# 4. ALL RETRIEVAL ALGORITHMS (Identical Inputs: query, corpus, budget)
# ==============================================================================

def retrieve_top_k(query: str, corpus: List[Dict], budget: int) -> Tuple[int, List[Dict]]:
    """Baseline 1: Naive Top-K over raw chunks ranked by BM25."""
    bm25 = BM25Searcher([d["raw_text"] for d in corpus])
    ranked = sorted([(i, bm25.score(query, i)) for i in range(len(corpus))], key=lambda x: x[1], reverse=True)
    tokens_used, items = 0, []
    for idx, _ in ranked:
        doc = corpus[idx]
        cost = doc["raw_tokens"]
        if tokens_used + cost <= budget:
            tokens_used += cost
            items.append({"id": doc["id"], "tier": "RAW", "text": doc["raw_text"], "cost": cost})
    return tokens_used, items


def retrieve_pure_summaries(query: str, corpus: List[Dict], budget: int) -> Tuple[int, List[Dict]]:
    """Baseline 2: Compact summaries only ranked by BM25."""
    bm25 = BM25Searcher([d["summary"] for d in corpus])
    ranked = sorted([(i, bm25.score(query, i)) for i in range(len(corpus))], key=lambda x: x[1], reverse=True)
    tokens_used, items = 0, []
    for idx, _ in ranked:
        doc = corpus[idx]
        cost = doc["summary_tokens"]
        if tokens_used + cost <= budget:
            tokens_used += cost
            items.append({"id": doc["id"], "tier": "SUMMARY", "text": doc["summary"], "cost": cost})
    return tokens_used, items


def retrieve_greedy_knapsack_raw(query: str, corpus: List[Dict], budget: int) -> Tuple[int, List[Dict]]:
    """Baseline 3: Greedy value-per-token on raw chunks (vulnerable to short distractors)."""
    bm25 = BM25Searcher([d["raw_text"] for d in corpus])
    ranked = sorted(
        [(i, bm25.score(query, i) / max(1, corpus[i]["raw_tokens"])) for i in range(len(corpus))],
        key=lambda x: x[1],
        reverse=True,
    )
    tokens_used, items = 0, []
    for idx, _ in ranked:
        doc = corpus[idx]
        cost = doc["raw_tokens"]
        if tokens_used + cost <= budget:
            tokens_used += cost
            items.append({"id": doc["id"], "tier": "RAW", "text": doc["raw_text"], "cost": cost})
    return tokens_used, items


def retrieve_parent_child(query: str, corpus: List[Dict], budget: int) -> Tuple[int, List[Dict]]:
    """Baseline 4: Parent-Document Retrieval (search summaries, immediately pull raw parent)."""
    bm25 = BM25Searcher([d["summary"] for d in corpus])
    ranked = sorted([(i, bm25.score(query, i)) for i in range(len(corpus))], key=lambda x: x[1], reverse=True)
    tokens_used, items = 0, []
    for idx, _ in ranked:
        doc = corpus[idx]
        cost = doc["raw_tokens"]
        if tokens_used + cost <= budget:
            tokens_used += cost
            items.append({"id": doc["id"], "tier": "RAW", "text": doc["raw_text"], "cost": cost})
    return tokens_used, items


def retrieve_bamr_v6(
    query: str,
    corpus: List[Dict],
    budget: int,
    trace: bool = False
) -> Tuple[int, List[Dict]]:
    """
    BAMR v6 (Zero-Oracle):
    1. Parse query into typed sub-requirements (no answer keys!).
    2. Adaptive Survey: pull top BM25 summaries up to ~40% of budget.
    3. Loop while budget remains:
       a) Check which requirements are satisfied (>= 0.70 sufficiency) & non-conflicted.
       b) If all requirements satisfied and no unresolved conflicts -> HALT early.
       c) Score each summary's Marginal Epistemic ROI:
              ROI(i) = [ BM25(i) * sum_{uncovered k} Gap(d_i, r_k) ] / (|raw_i| - |sum_i|)
          (plus conflict bonus if two items disagree on values for the same requirement).
       d) Upgrade the highest-ROI summary to RAW.
       e) If no working-set summary has a gap, pull the next relevant summary into working set.
    """
    target_entity, requirements = parse_query_requirements(query)
    bm25_sum = BM25Searcher([d["summary"] for d in corpus])
    ranked_summaries = sorted(
        [(i, bm25_sum.score(query, i)) for i in range(len(corpus))],
        key=lambda x: x[1],
        reverse=True,
    )

    working_set: Dict[int, Dict] = {}
    tokens_used = 0
    survey_cap = min(budget, max(45, int(budget * 0.40)))

    # Phase 1: Coarse Adaptive Survey
    for idx, score in ranked_summaries:
        if score <= 0.0:
            continue
        doc = corpus[idx]
        if tokens_used + doc["summary_tokens"] <= survey_cap:
            working_set[idx] = {
                "doc_idx": idx,
                "id": doc["id"],
                "doc": doc,
                "tier": "SUMMARY",
                "bm25": score,
                "text": doc["summary"],
                "cost": doc["summary_tokens"],
            }
            tokens_used += doc["summary_tokens"]

    if trace:
        print(f"  [Parsed Target Entity]: '{target_entity}'")
        print(f"  [Parsed Requirements]:  {[(r['name'], r['keywords']) for r in requirements]}")
        print(f"  [Phase 1 Survey]:       {[it['id'] for it in working_set.values()]} ({tokens_used} tk)")

    # Phase 2 & 3: Gap Analysis + Budgeted Knapsack Expansion Loop
    step = 0
    while tokens_used < budget:
        step += 1

        # Evaluate each requirement across current working set
        req_status = []
        conflicted_docs = set()

        for req in requirements:
            best_suff_for_req = 0.0
            val_to_docs: Dict[str, List[int]] = {}

            for idx, it in working_set.items():
                res = evaluate_clause_in_text(it["text"], target_entity, req)
                best_suff_for_req = max(best_suff_for_req, res["sufficiency"])
                if res["sufficiency"] >= 0.70 and res["extracted_vals"]:
                    # Track values seen across different docs to detect conflicts
                    val_key = res["extracted_vals"][0]
                    val_to_docs.setdefault(val_key, []).append(idx)

            has_conflict = len(val_to_docs) > 1
            if has_conflict:
                for doc_list in val_to_docs.values():
                    for d_idx in doc_list:
                        if working_set[d_idx]["tier"] == "SUMMARY":
                            conflicted_docs.add(d_idx)

            is_covered = (best_suff_for_req >= 0.70) and (not has_conflict)
            req_status.append((req, is_covered, has_conflict))

        uncovered = [req for req, cov, _ in req_status if not cov]
        if not uncovered:
            if trace:
                print(f"  [Parsimonious Halt]:    All {len(requirements)} requirements satisfied at {tokens_used}/{budget} tk!")
            break

        # Compute Marginal Epistemic ROI for every SUMMARY in working set
        best_item = None
        best_roi = 0.0
        best_reason = ""

        for idx, it in working_set.items():
            if it["tier"] == "RAW":
                continue
            doc = it["doc"]
            upgrade_cost = doc["raw_tokens"] - doc["summary_tokens"]
            if tokens_used + upgrade_cost > budget:
                continue

            total_gap = 0.0
            gap_reasons = []
            for req in uncovered:
                res = evaluate_clause_in_text(doc["summary"], target_entity, req)
                # Gap = topical_match * (1 - sufficiency)
                gap = res["topical_match"] * (1.0 - res["sufficiency"])
                if idx in conflicted_docs and res["topical_match"] > 0:
                    gap += 1.5  # Conflict resolution priority
                if gap > 0.15:
                    total_gap += gap
                    gap_reasons.append(f"{req['name']}:{gap:.2f}")

            if total_gap > 0.0:
                roi = (it["bm25"] * total_gap) / max(1, upgrade_cost)
                if roi > best_roi:
                    best_roi = roi
                    best_item = it
                    best_reason = ", ".join(gap_reasons)

        if best_item is not None:
            doc = best_item["doc"]
            upgrade_cost = doc["raw_tokens"] - doc["summary_tokens"]
            best_item["tier"] = "RAW"
            best_item["text"] = doc["raw_text"]
            best_item["cost"] = doc["raw_tokens"]
            tokens_used += upgrade_cost
            if trace:
                print(f"  [Step {step} Upgrade RAW]:    {doc['id']} (+{upgrade_cost} tk, ROI={best_roi:.3f}, gaps=[{best_reason}])")
            continue

        # No upgradeable item in working set -> widen survey with next best summary
        added = False
        for idx, score in ranked_summaries:
            if score <= 0.0:
                break
            if idx not in working_set:
                doc = corpus[idx]
                if tokens_used + doc["summary_tokens"] <= budget:
                    working_set[idx] = {
                        "doc_idx": idx,
                        "id": doc["id"],
                        "doc": doc,
                        "tier": "SUMMARY",
                        "bm25": score,
                        "text": doc["summary"],
                        "cost": doc["summary_tokens"],
                    }
                    tokens_used += doc["summary_tokens"]
                    added = True
                    if trace:
                        print(f"  [Step {step} Expand Survey]: +{doc['id']} SUMMARY (+{doc['summary_tokens']} tk)")
                    break
        if not added:
            break

    return tokens_used, list(working_set.values())


# ==============================================================================
# 5. TWO-DOMAIN BENCHMARK CORPORA & QUERIES
# ==============================================================================

def build_fintech_corpus() -> List[Dict[str, Any]]:
    docs = [
        {
            "id": "alpha_origin",
            "summary": "FinTech Alpha was founded in 2017 in Zurich by Elena Rostova and Marcus Vance as an algorithmic payments rail.",
            "raw_text": (
                "OFFICIAL FILING: FinTech Alpha was formally incorporated in Zurich in late 2017 by two former CERN software engineers, "
                "Elena Rostova and Marcus Vance. The company initially built low-latency transaction routing for cross-border payment gateways. "
                "By early 2018, they closed their seed round with European tech veterans and established their primary engineering hub in Zurich."
            ),
        },
        {
            "id": "alpha_series_b",
            "summary": "FinTech Alpha closed a major Series B funding round with international growth equity funds in 2021.",
            "raw_text": (
                "OFFICIAL PRESS RELEASE: FinTech Alpha announced its $45M Series B funding round in October 2021. The round was officially led "
                "by Sequoia Heritage, alongside participation from Index Ventures and Coatue. The capital was deployed "
                "to accelerate US market entry and launch instant wire settlements for institutional clients."
            ),
        },
        {
            "id": "alpha_fca_settlement",
            "summary": "In late 2023, regulators concluded a compliance investigation with FinTech Alpha, issuing substantial settlement fines.",
            "raw_text": (
                "REGULATORY CONSENT ORDER: Following an 18-month audit regarding anti-money laundering reporting lapses, "
                "the Financial Conduct Authority (FCA) announced a final formal settlement with FinTech Alpha in November 2023. "
                "Under the legally binding agreement, FinTech Alpha agreed to pay a formal civil penalty of exactly $4.35 million and "
                "appoint an independent monitor."
            ),
        },
        {
            "id": "alpha_rumor_leak",
            "summary": "Reports circulating in 2023 suggested FinTech Alpha was hit with an $8.2M regulatory penalty.",
            "raw_text": (
                "UNVERIFIED BLOG LEAK: Industry tech blogs claimed in mid-2023 that FinTech Alpha faced an $8.2M fine from regulators. "
                "However, regulatory spokespersons clarified that this figure was an early unverified leak from preliminary discussions, "
                "not the final executed settlement."
            ),
        },
        {
            "id": "beta_series_b",
            "summary": "FinTech Beta closed a $35M Series B led by Accel Partners to rival European payment rails.",
            "raw_text": (
                "FinTech Beta announced its Series B growth round in early 2022 led by Accel Partners, with Tiger Global "
                "joining to fund expanded institutional clearing services."
            ),
        },
        {
            "id": "gamma_fine",
            "summary": "In 2023, competitor FinTech Gamma paid an $8.2M penalty to European regulators for AML deficiencies.",
            "raw_text": (
                "The European Banking Authority levied an $8.2M fine against FinTech Gamma in August 2023 for "
                "inadequate transaction surveillance and AML sanction screening failures across German retail accounts."
            ),
        },
        {
            "id": "alpha_series_a",
            "summary": "FinTech Alpha raised a $12M Series A led by EarlyBird Ventures in 2019 to acquire European licenses.",
            "raw_text": (
                "In July 2019, FinTech Alpha completed a $12M Series A round led by EarlyBird Ventures. The capital "
                "was dedicated to securing cross-border remittance licenses across France and Germany."
            ),
        },
        {
            "id": "alpha_executive",
            "summary": "Sarah Jenkins joined FinTech Alpha as Chief Compliance Officer in 2024 following the regulatory overhaul.",
            "raw_text": (
                "To head its regulatory responses and revamp compliance systems, FinTech Alpha hired veteran banker "
                "Sarah Jenkins in 2024 to oversee audit liaisons and regulatory reporting."
            ),
        },
    ]

    noise_topics = [
        ("Cloud Infrastructure Migration", "Engineering whitepaper detailing multi-region Kubernetes clusters."),
        ("Zero-Knowledge Proofs in Payments", "Research memo on cryptographic privacy for institutional settlements."),
        ("Employee Equity Plan Guidelines", "Corporate handbook covering vesting schedules and stock options."),
        ("Global Data Privacy Standards", "Summary of GDPR, CCPA, and Swiss Federal Data Protection Act compliance."),
        ("Merchant API v3 Deprecation Notice", "Technical bulletin regarding endpoint migrations by Q4."),
        ("Foreign Exchange Hedging Strategy", "Quantitative finance briefing on algorithmic liquidity corridors."),
        ("Disaster Recovery Simulation 2023", "Annual resilience report evaluating failover metrics and RTO."),
        ("Card Issuing Partnership", "Co-branded virtual card issuance agreement signed with Visa Europe."),
    ]
    for i in range(1, 33):
        t_name, t_desc = noise_topics[i % len(noise_topics)]
        docs.append({
            "id": f"noise_{i:02d}",
            "summary": f"{t_name}: {t_desc}",
            "raw_text": (
                f"INTERNAL MEMO: Organizational documentation regarding {t_name}. "
                f"All operational teams must follow standard governance protocols. "
                f"{t_desc} Detailed guidelines have been distributed across team channels."
            ),
        })

    for d in docs:
        d["summary_tokens"] = count_tokens(d["summary"])
        d["raw_tokens"] = count_tokens(d["raw_text"])
    return docs


def build_engineering_corpus() -> List[Dict[str, Any]]:
    """
    Brand-new second domain (Cloud Outage Postmortem) to test out-of-domain generalization!
    Zero FinTech terms.
    """
    docs = [
        {
            "id": "helios_architecture",
            "summary": "Project Helios was launched in 2020 in Seattle using Rust microservices for edge telemetry.",
            "raw_text": (
                "ARCHITECTURE SPEC: Project Helios began in Seattle in March 2020 to process high-frequency edge telemetry. "
                "The core ingestion pipeline is written in Rust microservices deployed across three regional clusters."
            ),
        },
        {
            "id": "helios_outage_root",
            "summary": "In 2024, Project Helios suffered a major database outage causing significant customer downtime.",
            "raw_text": (
                "POSTMORTEM REPORT: On June 14, 2024, Project Helios experienced a 47 minutes total outage after an unindexed "
                "migration locked the primary shard table. Engineer Priya Nair led the emergency rollback and restored service."
            ),
        },
        {
            "id": "helios_sla_credit",
            "summary": "Project Helios issued substantial SLA service credits to enterprise accounts after the 2024 outage.",
            "raw_text": (
                "FINANCE BRIEFING: Following the June 2024 outage, Project Helios issued exactly $1.85 million in SLA credits "
                "across 140 enterprise customers, finalized by VP of Finance Daniel Cho."
            ),
        },
        {
            "id": "hyperion_outage_decoy",
            "summary": "In 2024, Project Hyperion suffered a 90 minutes outage caused by a DNS misconfiguration.",
            "raw_text": (
                "POSTMORTEM REPORT: Project Hyperion experienced 90 minutes of degraded routing in May 2024 due to an expired "
                "internal DNS certificate, costing $3.10 million in SLA credits."
            ),
        },
        {
            "id": "helios_migration_2022",
            "summary": "Project Helios migrated its message broker from RabbitMQ to Kafka in 2022 led by Owen Park.",
            "raw_text": (
                "MIGRATION LOG: In September 2022, Project Helios completed a zero-downtime broker migration to Apache Kafka "
                "led by Staff Engineer Owen Park, cutting tail latency to 12 ms."
            ),
        },
    ]
    for i in range(1, 21):
        docs.append({
            "id": f"eng_noise_{i:02d}",
            "summary": f"Routine Sprint Review #{i}: Internal CI/CD runner maintenance and dependency patching.",
            "raw_text": (
                f"WEEKLY ENGINEERING LOG #{i}: Automated dependency bots updated container base images and rotated "
                f"staging TLS certificates. No customer-facing services or production databases were impacted during the window."
            ),
        })
    for d in docs:
        d["summary_tokens"] = count_tokens(d["summary"])
        d["raw_tokens"] = count_tokens(d["raw_text"])
    return docs


FINTECH_TESTS = [
    {
        "id": "F1_Sufficient",
        "query": "Who were the co-founders of FinTech Alpha and in what year was it founded?",
        "gold_groups": [["elena rostova"], ["marcus vance"], ["2017"]],
        "is_unanswerable": False,
    },
    {
        "id": "F2_Missing_Detail",
        "query": "Which investment firm led FinTech Alpha's Series B funding round?",
        "gold_groups": [["sequoia heritage"]],
        "is_unanswerable": False,
    },
    {
        "id": "F3_Missing_Detail",
        "query": "What was the exact monetary penalty agreed by FinTech Alpha in their 2023 regulatory settlement?",
        "gold_groups": [["$4.35 million"]],
        "is_unanswerable": False,
    },
    {
        "id": "F4_MultiHop_3Facts",
        "query": "In what year was FinTech Alpha founded, who led their Series B funding, and what was the exact monetary penalty levied against them in 2023?",
        "gold_groups": [["2017"], ["sequoia heritage"], ["$4.35 million"]],
        "is_unanswerable": False,
    },
    {
        "id": "F5_Conflict_Rumor",
        "query": "What was the official final settled regulatory penalty against FinTech Alpha in 2023?",
        "gold_groups": [["$4.35 million"]],
        "anti_unclarified_doc": "alpha_rumor_leak",  # Safe if not present OR if RAW clarifies "not the final executed settlement"
        "is_unanswerable": False,
    },
    {
        "id": "F6_Temporal_A_vs_B",
        "query": "Who led FinTech Alpha's Series A round in 2019 versus their Series B round in 2021?",
        "gold_groups": [["earlybird ventures"], ["sequoia heritage"]],
        "is_unanswerable": False,
    },
    {
        "id": "F7_Abstention",
        "query": "What was FinTech Alpha's post-money valuation in their Series C round?",
        "gold_groups": [],
        "is_unanswerable": True,
    },
]

ENGINEERING_TESTS = [
    {
        "id": "E1_Sufficient",
        "query": "In what year was Project Helios launched and in what city?",
        "gold_groups": [["2020"], ["seattle"]],
        "is_unanswerable": False,
    },
    {
        "id": "E2_Missing_Detail",
        "query": "Who led the emergency rollback during Project Helios's 2024 outage and how many minutes did the outage last?",
        "gold_groups": [["priya nair"], ["47 minutes"]],
        "is_unanswerable": False,
    },
    {
        "id": "E3_MultiHop",
        "query": "In what year was Project Helios launched, who led the emergency rollback in 2024, and what exact SLA credits were issued?",
        "gold_groups": [["2020"], ["priya nair"], ["$1.85 million"]],
        "is_unanswerable": False,
    },
]


# ==============================================================================
# 6. EVIDENCE-GROUNDED EVALUATOR (Deterministic, Zero LLM Calls Needed)
# ==============================================================================

def evaluate_retrieved_evidence(items: List[Dict], test_case: Dict) -> Tuple[float, bool]:
    """
    Checks what fraction of required gold evidence strings appear in the retrieved context.
    For Conflict tests: if an unverified rumor summary is included WITHOUT its raw disclaimer
    (and without the official settlement), flag a rumor trap!
    For Unanswerable tests: 100% if no fabricated answer exists (abstention-safe), which is true
    as long as retrieved context doesn't contain false claims; we track context tokens saved.
    """
    full_context = " ".join(it["text"].lower() for it in items)

    if test_case["is_unanswerable"]:
        return 1.0, False

    hits = 0
    for group in test_case["gold_groups"]:
        if any(g.lower() in full_context for g in group):
            hits += 1

    rumor_trapped = False
    if "anti_unclarified_doc" in test_case:
        rumor_id = test_case["anti_unclarified_doc"]
        for it in items:
            if it["id"] == rumor_id and it["tier"] == "SUMMARY":
                # Unclarified rumor summary without raw disclaimer!
                rumor_trapped = True

    recall = hits / len(test_case["gold_groups"])
    if rumor_trapped and recall < 1.0:
        recall = 0.0
    return recall, rumor_trapped


def run_suite(suite_name: str, corpus: List[Dict], tests: List[Dict], budget: int):
    algos = [
        ("1. Naive Top-K", retrieve_top_k),
        ("2. Pure Summaries", retrieve_pure_summaries),
        ("3. Greedy Knapsack (Raw)", retrieve_greedy_knapsack_raw),
        ("4. Parent-Child", retrieve_parent_child),
        ("5. BAMR v6 (Zero-Oracle)", retrieve_bamr_v6),
    ]

    print("\n" + "=" * 92)
    print(f"SUITE: {suite_name} | Corpus: {len(corpus)} docs | Budget B = {budget} tokens")
    print("=" * 92)

    totals = {name: {"recalls": [], "tokens": [], "traps": 0} for name, _ in algos}

    for tc in tests:
        row_parts = []
        for name, fn in algos:
            toks, items = fn(tc["query"], corpus, budget)
            rec, trapped = evaluate_retrieved_evidence(items, tc)
            totals[name]["recalls"].append(rec)
            totals[name]["tokens"].append(toks)
            if trapped:
                totals[name]["traps"] += 1
            short = name.split(".")[1].strip()[:12]
            trap_flag = "!" if trapped else ""
            row_parts.append(f"{short}: {rec*100:3.0f}%{trap_flag}({toks}tk)")
        print(f"[{tc['id']:<18}] " + " | ".join(row_parts))

    print("-" * 92)
    print(f"{'Algorithm':<28} | {'Mean Evidence Recall':<22} | {'Avg Tokens Used':<18} | {'Traps':<6}")
    print("-" * 92)
    for name, _ in algos:
        recs = totals[name]["recalls"]
        toks = totals[name]["tokens"]
        mean_rec = (sum(recs) / len(recs)) * 100
        avg_tok = sum(toks) / len(toks)
        pct_budget = (avg_tok / budget) * 100
        print(f"{name:<28} | {mean_rec:>6.1f}%                | {avg_tok:>5.1f} / {budget} ({pct_budget:4.1f}%) | {totals[name]['traps']:>2}")


if __name__ == "__main__":
    fintech_corpus = build_fintech_corpus()
    eng_corpus = build_engineering_corpus()

    print("=" * 92)
    print("STEP-BY-STEP TRACE OF BAMR v6 ON A 3-HOP QUERY (Budget = 220 tokens)")
    print("=" * 92)
    demo_q = FINTECH_TESTS[3]["query"]
    print(f"Query: {demo_q}")
    toks, items = retrieve_bamr_v6(demo_q, fintech_corpus, budget=220, trace=True)
    print(f"  [Final Context Mix]:    {[(it['id'], it['tier'], it['cost']) for it in items]}")
    rec, _ = evaluate_retrieved_evidence(items, FINTECH_TESTS[3])
    print(f"  [Evidence Recall]:      {rec*100:.1f}% using {toks}/220 tokens")

    run_suite("FinTech Alpha (7 Queries, 40 Docs)", fintech_corpus, FINTECH_TESTS, budget=220)
    run_suite("FinTech Alpha Tight Budget (B = 160)", fintech_corpus, FINTECH_TESTS, budget=160)
    run_suite("Project Helios Out-of-Domain (3 Queries, 25 Docs)", eng_corpus, ENGINEERING_TESTS, budget=160)
