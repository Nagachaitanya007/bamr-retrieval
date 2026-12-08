"""
BAMR: Budget-Aware Multi-Resolution Retrieval (Frozen v1.0 / v9 Architecture)
=============================================================================
Zero-oracle, zero-LLM, pure-Python evidence retriever under strict token budgets.

Public API:
    prepare_corpus(docs) -> List[Dict]
    retrieve_bamr(query, corpus, budget, trace=False) -> Tuple[int, List[Dict]]

Reference Baselines (sharing the exact same SoftBM25Searcher):
    retrieve_top_k(query, corpus, budget)
    retrieve_pure_summaries(query, corpus, budget)
    retrieve_greedy_knapsack_raw(query, corpus, budget)
    retrieve_parent_child(query, corpus, budget)
"""

import math
import re
from typing import List, Dict, Any, Tuple, Set


# ==============================================================================
# 1. TOKENIZER, CONCEPT BRIDGE & OKAPI SOFT-BM25
# ==============================================================================

STOPWORDS = {
    "a", "an", "the", "in", "on", "at", "of", "for", "to", "by", "with", "from",
    "and", "or", "is", "was", "were", "are", "be", "been", "what", "which", "who",
    "when", "where", "how", "their", "them", "they", "its", "it", "this", "that",
    "against", "versus", "exact", "official", "final", "did", "do", "does", "as",
    "why", "same", "both", "held", "can", "seat", "many", "people"
}

CONCEPT_GROUPS = [
    {"penalty", "fine", "sanction", "forfeiture"},
    {"founded", "incorporate", "incorporated", "establish", "established", "launched", "launch"},
    {"led", "lead", "headed", "spearheaded", "backed"},
    {"outage", "downtime", "failure", "disruption", "incident"},
    {"settlement", "settled", "agreement", "consent"},
    {"fee", "charge", "levy", "penalty"},
]

SYNONYM_MAP: Dict[str, List[str]] = {}
for _grp in CONCEPT_GROUPS:
    for _term in _grp:
        SYNONYM_MAP[_term] = [t for t in _grp if t != _term]


def count_tokens(text: str) -> int:
    """Deterministic subword-like token count approximation (~1.3 tokens/word)."""
    words = re.findall(r"\S+", text)
    return max(1, int(math.ceil(len(words) * 1.3)))


def tokenize_words(text: str) -> List[str]:
    return re.findall(r"\b[a-zA-Z0-9_]+\b", text.lower())


def light_stem(word: str) -> str:
    if len(word) <= 3:
        return word
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith("ment") and len(word) > 6:
        return word[:-4]
    if word.endswith("ing") and len(word) > 5:
        return word[:-3]
    if word.endswith("ed") and len(word) > 4:
        return word[:-2]
    if word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def content_tokens(text: str) -> List[str]:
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


class SoftBM25Searcher:
    """Okapi BM25 with light morphological stemming and symmetric concept bridging."""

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

    def _term_score(self, term: str, tf: Dict[str, int], dl: int) -> float:
        if term not in tf:
            return 0.0
        c = tf[term]
        denom = c + self.k1 * (1.0 - self.b + self.b * (dl / self.avg_dl))
        return self.idf.get(term, 0.0) * (c * (self.k1 + 1.0)) / denom

    def score(self, query: str, doc_idx: int) -> float:
        q_tokens = content_tokens(query)
        doc = self.tokenized[doc_idx]
        dl = self.doc_lens[doc_idx]
        if dl == 0:
            return 0.0

        tf: Dict[str, int] = {}
        for w in doc:
            tf[w] = tf.get(w, 0) + 1

        total = 0.0
        for w in q_tokens:
            direct = self._term_score(w, tf, dl)
            if direct > 0:
                total += direct
            else:
                syn_best = 0.0
                for syn in SYNONYM_MAP.get(w, []):
                    s_stem = light_stem(syn)
                    syn_best = max(syn_best, 0.65 * self._term_score(s_stem, tf, dl))
                total += syn_best
        return total


def _sent_similarity(toks_a: List[str], toks_b: List[str]) -> float:
    if not toks_a or not toks_b:
        return 0.0
    set_a, set_b = set(toks_a), set(toks_b)
    inter = len(set_a & set_b)
    if inter == 0:
        return 0.0
    return inter / (math.log(1.0 + len(set_a)) + math.log(1.0 + len(set_b)) + 1e-6)


def synthesize_digest(
    raw_text: str,
    max_ratio: float = 0.32,
    damping: float = 0.85,
    mmr_lambda: float = 0.75,
) -> str:
    """
    Zero-LLM extractive digest fallback using Position-Weighted TextRank + MMR:
    Used automatically by `prepare_corpus` when a document omits `summary`.
    """
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", raw_text.strip()) if s.strip()]
    if len(sentences) <= 1:
        return raw_text.strip()

    raw_tok = count_tokens(raw_text)
    budget_cap = max(32, int(raw_tok * max_ratio))
    sent_toks = [content_tokens(s) for s in sentences]
    m = len(sentences)

    W = [[0.0] * m for _ in range(m)]
    for i in range(m):
        row_sum = 0.0
        for j in range(m):
            if i != j:
                sim = _sent_similarity(sent_toks[i], sent_toks[j])
                W[i][j] = sim
                row_sum += sim
        if row_sum > 0:
            for j in range(m):
                W[i][j] /= row_sum

    pi = [1.0 / m] * m
    for _ in range(12):
        new_pi = [(1.0 - damping) / m] * m
        for j in range(m):
            acc = 0.0
            for i in range(m):
                acc += pi[i] * W[i][j]
            new_pi[j] += damping * acc
        pi = new_pi

    max_pi = max(pi) or 1.0
    # Positional prior preserves entity-defining lead sentences (i=0)
    pi = [(p / max_pi) * (1.0 + 0.65 / (1.0 + i)) for i, p in enumerate(pi)]
    max_pos_pi = max(pi) or 1.0
    pi = [p / max_pos_pi for p in pi]

    selected_indices: List[int] = []
    used_tokens = 0
    while len(selected_indices) < m:
        best_idx = -1
        best_mmr = -1e9
        for i in range(m):
            if i in selected_indices:
                continue
            s_cost = count_tokens(sentences[i])
            if selected_indices and used_tokens + s_cost > budget_cap:
                continue
            max_sim = max(
                (_sent_similarity(sent_toks[i], sent_toks[j]) for j in selected_indices),
                default=0.0,
            )
            mmr_score = mmr_lambda * pi[i] - (1.0 - mmr_lambda) * max_sim
            if mmr_score > best_mmr:
                best_mmr = mmr_score
                best_idx = i
        if best_idx == -1:
            break
        selected_indices.append(best_idx)
        used_tokens += count_tokens(sentences[best_idx])
        if used_tokens >= budget_cap:
            break

    selected_indices.sort()
    return " ".join(sentences[i] for i in selected_indices)


def prepare_corpus(docs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Normalizes an input list of dicts containing `id` and `raw_text` (and optional `summary`).
    If `summary` is omitted or empty, synthesizes a Tier-1 extractive digest via
    Position-Weighted TextRank + MMR, then populates `summary_tokens` and `raw_tokens`.
    """
    prepared = []
    for i, doc in enumerate(docs):
        item = dict(doc)
        item.setdefault("id", f"doc_{i}")
        if not item.get("summary"):
            item["summary"] = synthesize_digest(item["raw_text"])
        item.setdefault("summary_tokens", count_tokens(item["summary"]))
        item.setdefault("raw_tokens", count_tokens(item["raw_text"]))
        prepared.append(item)
    return prepared


# ==============================================================================
# 2. MULTI-ENTITY QUERY PARSING & BRIDGE ENTITY EXTRACTION
# ==============================================================================

TYPE_PATTERNS = {
    "YEAR": r"\b(?:19|20)\d{2}\b",
    "MONEY": r"(?:\$|USD\s?|EUR\s?)\d+(?:,\d{3})*(?:\.\d+)?(?:\s*(?:million|billion|thousand|m|b|k))?\b",
    "DURATION_OR_NUM": r"\b\d+(?:\.\d+)?\s*(?:%|percent|ms|seconds|minutes|hours|days|months|years|users|nodes|seat|seated)\b",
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

ENTITY_IGNORE = {
    "Series A", "Series B", "Series C", "Chief Compliance Officer",
    "New York", "South Korean", "United States", "OFFICIAL FILING",
    "OFFICIAL PRESS", "PRESS RELEASE", "REGULATORY CONSENT", "CONSENT ORDER",
    "UNVERIFIED BLOG", "BLOG LEAK", "INTERNAL MEMO", "ARCHITECTURE SPEC",
    "POSTMORTEM REPORT", "FINANCE BRIEFING", "MIGRATION LOG", "ROOT CAUSE",
    "APPEAL RULING", "WEEKLY ENGINEERING"
}

MONTHS_AND_GENERIC = {
    "January", "February", "March", "April", "May", "June", "July",
    "August", "September", "October", "November", "December",
    "American", "British", "European", "Swiss", "French", "German",
    "Although", "However", "Following", "Under", "During", "After",
    "Meanwhile", "Between", "Since", "While"
}


def extract_query_entities(query: str) -> List[str]:
    entities: List[str] = []
    for qm in re.findall(r'"([^"]{2,50})"', query):
        low = qm.strip().lower()
        if low and low not in entities:
            entities.append(low)

    cleaned = re.sub(
        r"^(?:In|What|Which|Who|When|Where|How|Why|Are|Were|Is|Was|Did|Do|Does)\s+(?:what\s+|the\s+)?",
        "",
        query.strip(),
        flags=re.IGNORECASE
    )
    for cand in re.findall(r"\b([A-Z][a-zA-Z0-9\'\-]*(?:\s+(?:of\s+)?[A-Z][a-zA-Z0-9\'\-]*)+)\b", cleaned):
        if cand in ENTITY_IGNORE:
            continue
        cand_clean = re.sub(r"^(?:The|In|On|At|For|And|Of)\s+", "", cand).strip()
        low = cand_clean.lower()
        if len(low) >= 4 and low not in entities:
            entities.append(low)

    for code in re.findall(r"\b(\d{4}\s+[A-Z]/[A-Z])\b", query):
        low = code.lower()
        if low not in entities:
            entities.append(low)

    return entities


def extract_bridge_entities(text: str, existing_entities: Set[str]) -> List[str]:
    bridges: List[str] = []
    body = re.sub(r"^[A-Z0-9\s#]+:\s*", "", text.strip())
    for cand in re.findall(r"\b([A-Z][a-zA-Z0-9\'\-]*(?:\s+[A-Z][a-zA-Z0-9\'\-]*){1,3})\b", body):
        if cand in ENTITY_IGNORE:
            continue
        words = cand.split()
        if words[0] in MONTHS_AND_GENERIC or words[0] in {"The", "In", "On", "At", "By", "An", "As"}:
            if len(words) > 2:
                cand = " ".join(words[1:])
            else:
                continue
        low = cand.lower()
        if len(low) < 5:
            continue
        if any(low == ex or low in ex or ex in low for ex in existing_entities):
            continue
        if low not in bridges:
            bridges.append(low)
    return bridges[:4]


def infer_answer_type(clause: str) -> str:
    cl = clause.lower()
    if any(w in cl for w in ["year", "when", "date"]):
        return "YEAR"
    if any(w in cl for w in ["penalty", "fine", "monetary", "cost", "budget", "valuation", "amount", "price", "revenue", "raised", "fee", "credit", "credits"]):
        return "MONEY"
    if any(w in cl for w in ["how many", "latency", "downtime", "percent", "rate", "duration", "capacity", "minutes", "seat"]):
        return "DURATION_OR_NUM"
    if any(w in cl for w in ["city", "where", "headquarters", "located", "location", "neighborhood"]):
        return "LOCATION"
    if any(w in cl for w in ["who", "which firm", "which company", "led", "founder", "appointed", "ceo", "officer", "lead", "vendor", "director", "woman", "formed by"]):
        return "ORG_OR_PERSON"
    return "GENERAL"


def is_comparison_or_bridge_query(query: str, query_entities: List[str]) -> bool:
    ql = query.lower()
    if len(query_entities) >= 2 and any(w in ql for w in ["same", "both", "compare", "difference", "common", "earlier", "older"]):
        return True
    if any(p in ql for p in ["who portrayed", "directed by", "debut album of", "arena where", "woman who", "man who"]):
        return True
    return False


def parse_query_requirements(query: str) -> Tuple[List[str], List[Dict[str, Any]]]:
    query_entities = extract_query_entities(query)
    raw_clauses = re.split(
        r"\s*(?:,\s*(?:and\s+)?(?=who|what|which|when|where|how|why|in what)|;\s*|\bversus\b|\band\s+(?=who|what|which|when|where|how|why|in what))\s*",
        query.strip().rstrip("?"),
        flags=re.IGNORECASE
    )
    clauses = [c.strip() for c in raw_clauses if len(c.strip()) >= 6]
    if not clauses:
        clauses = [query]

    reqs = []
    entity_words = set()
    for ent in query_entities:
        entity_words.update(content_tokens(ent))
    frame_words = {"year", "city", "exact", "monetary", "company", "firm", "name", "official", "final", "round"}

    for idx, cl in enumerate(clauses):
        ans_type = infer_answer_type(cl)
        kws = [w for w in content_tokens(cl) if w not in entity_words]
        focus_kws = [w for w in kws if w not in frame_words] or kws
        reqs.append({
            "name": f"req_{idx+1}_{ans_type.lower()}",
            "clause": cl,
            "keywords": focus_kws,
            "answer_type": ans_type,
        })
    return query_entities, reqs


# ==============================================================================
# 3. MULTI-ENTITY CONSISTENCY & ZERO-RESIDUAL CLAUSE EVALUATION
# ==============================================================================

def find_rival_entities(text: str, query_entities: List[str]) -> List[str]:
    if not query_entities:
        return []
    found = re.findall(r"\b([A-Z][a-zA-Z0-9]*(?:\s+[A-Z][a-zA-Z0-9]*)+)\b", text)
    rivals = []
    prefixes = {e.split()[0] for e in query_entities if e}
    for ent in found:
        low = ent.lower()
        if any(low == qe or qe in low or low in qe for qe in query_entities):
            continue
        if ent in ENTITY_IGNORE:
            continue
        if low.split()[0] in prefixes:
            rivals.append(low)
    return list(set(rivals))


def compute_entity_consistency(text: str, query_entities: List[str]) -> float:
    if not query_entities:
        return 1.0
    low = text.lower()
    matched = sum(1 for qe in query_entities if qe in low)
    rivals = find_rival_entities(text, query_entities)
    if matched > 0 and not rivals:
        return 1.0
    if matched > 0 and rivals:
        return 0.85
    if matched == 0 and rivals:
        return 0.12
    return 0.65


def expand_kw_with_synonyms(kw: str) -> List[str]:
    out = [kw]
    for syn in SYNONYM_MAP.get(kw, []):
        out.append(light_stem(syn))
    return list(dict.fromkeys(out))


def evaluate_clause_in_text(
    text: str,
    query_entities: List[str],
    req: Dict[str, Any],
    is_raw: bool = False
) -> Dict[str, Any]:
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    kws = req["keywords"]
    ans_type = req["answer_type"]
    pattern = TYPE_PATTERNS.get(ans_type)

    best_topic = 0.0
    best_focus_ratio = 0.0
    best_suff = 0.0
    extracted_vals: List[str] = []

    rivals = find_rival_entities(text, query_entities)
    doc_has_target = (not query_entities) or any(qe in text.lower() for qe in query_entities)
    if (not doc_has_target) and rivals:
        return {"topical_match": 0.0, "focus_ratio": 0.0, "sufficiency": 0.0, "extracted_vals": []}

    req_series = [kw for kw in kws if kw.startswith("series_")]

    for sent in sentences:
        sent_low = sent.lower()
        sent_tokens = set(content_tokens(sent))

        sent_has_rival = any(rv in sent_low for rv in rivals)
        sent_has_target = (not query_entities) or any(qe in sent_low for qe in query_entities)
        if sent_has_rival and not sent_has_target:
            continue
        if req_series and any(rs not in sent_tokens for rs in req_series):
            continue

        kw_hits = 0.0
        for kw in kws:
            if kw in sent_tokens:
                kw_hits += 1.0
            else:
                syns = expand_kw_with_synonyms(kw)
                if any(s in sent_tokens for s in syns):
                    kw_hits += 0.85

        if kw_hits <= 0.0:
            continue

        focus_ratio = kw_hits / max(1, len(kws))
        best_topic = max(best_topic, min(1.0, focus_ratio))
        best_focus_ratio = max(best_focus_ratio, focus_ratio)

        has_vague = any(vp in sent_low for vp in VAGUE_PHRASES)
        has_hedge = any(hp in sent_low for hp in HEDGED_OR_RUMOR_PHRASES)
        concrete_matches: List[str] = []

        if ans_type == "ORG_OR_PERSON" and pattern:
            for m in re.findall(pattern, sent):
                m_low = m.lower()
                if any(m_low in qe or qe in m_low for qe in query_entities):
                    continue
                if m in MONTHS_AND_GENERIC or m in {
                    "OFFICIAL", "FILING", "PRESS", "RELEASE", "REGULATORY", "CONSENT", "ORDER",
                    "INTERNAL", "MEMO", "Series", "Series A", "Series B", "Series C",
                    "Chief Compliance Officer", "In", "The", "By", "Under", "Following"
                }:
                    continue
                concrete_matches.append(m)
        elif ans_type == "LOCATION" and pattern:
            concrete_matches = [
                m for m in re.findall(pattern, sent)
                if m.lower() not in {"late", "early", "october", "november", "july", "august", "march", "june"}
            ]
        elif pattern:
            concrete_matches = re.findall(pattern, sent, flags=re.IGNORECASE)
        else:
            if not has_vague and not has_hedge and focus_ratio >= 0.45:
                concrete_matches = [sent[:40]]

        if concrete_matches and not has_vague and not has_hedge:
            if ans_type == "GENERAL" and not is_raw:
                suff = 0.45
            elif focus_ratio >= 0.50:
                suff = 0.95 if focus_ratio >= 0.65 else 0.80
            else:
                suff = 0.25

            if sent_has_rival and sent_has_target:
                suff *= 0.4
            best_suff = max(best_suff, suff)
            extracted_vals.extend(v.lower() for v in concrete_matches)
        elif concrete_matches and (has_vague or has_hedge):
            best_suff = max(best_suff, 0.30)
            extracted_vals.extend(v.lower() for v in concrete_matches)
        else:
            best_suff = max(best_suff, 0.05)

    return {
        "topical_match": best_topic,
        "focus_ratio": best_focus_ratio,
        "sufficiency": best_suff,
        "extracted_vals": extracted_vals,
    }


# ==============================================================================
# 4. RETRIEVAL ALGORITHMS (BAMR & Baselines)
# ==============================================================================

def retrieve_top_k(query: str, corpus: List[Dict], budget: int) -> Tuple[int, List[Dict]]:
    """Baseline 1: Top-K raw chunks ranked by SoftBM25 within token budget."""
    corpus = prepare_corpus(corpus)
    bm25 = SoftBM25Searcher([d["raw_text"] for d in corpus])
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
    """Baseline 2: Compact digests only ranked by SoftBM25 within token budget."""
    corpus = prepare_corpus(corpus)
    bm25 = SoftBM25Searcher([d["summary"] for d in corpus])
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
    """Baseline 3: Greedy 0-1 Knapsack packing raw chunks by SoftBM25 / raw_tokens."""
    corpus = prepare_corpus(corpus)
    bm25 = SoftBM25Searcher([d["raw_text"] for d in corpus])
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
    """Baseline 4: Parent-Child retrieval (rank on digests, blindly expand to raw)."""
    corpus = prepare_corpus(corpus)
    bm25 = SoftBM25Searcher([d["summary"] for d in corpus])
    ranked = sorted([(i, bm25.score(query, i)) for i in range(len(corpus))], key=lambda x: x[1], reverse=True)
    tokens_used, items = 0, []
    for idx, _ in ranked:
        doc = corpus[idx]
        cost = doc["raw_tokens"]
        if tokens_used + cost <= budget:
            tokens_used += cost
            items.append({"id": doc["id"], "tier": "RAW", "text": doc["raw_text"], "cost": cost})
    return tokens_used, items


def retrieve_bamr(
    query: str,
    corpus: List[Dict],
    budget: int,
    trace: bool = False
) -> Tuple[int, List[Dict]]:
    """
    BAMR (Budget-Aware Multi-Resolution Retrieval):
    1. Multi-Entity Submodular Survey: Scouts wide using ~40% of budget on cheap digests.
    2. Dual-Index HiddenClue Detection: Scores full raw index at 0 context cost to detect
       important details omitted by lossy digests.
    3. Iterative Bridge-Entity Discovery: Extracts salient bridge entities from top hits
       to pull unseen 2nd-hop records.
    4. Marginal-ROI Expansion & Certified Zero-Residual Halting: Upgrades high-gap digests
       to RAW, halting early ONLY when closed-slot requirements, entities, and raw-index
       residuals are all verified zero.
    """
    corpus = prepare_corpus(corpus)
    query_entities, requirements = parse_query_requirements(query)
    is_complex_hop = is_comparison_or_bridge_query(query, query_entities)

    bm25_sum = SoftBM25Searcher([d["summary"] for d in corpus])
    bm25_raw = SoftBM25Searcher([d["raw_text"] for d in corpus])

    doc_meta: List[Dict[str, Any]] = []
    for idx, doc in enumerate(corpus):
        s_sum = bm25_sum.score(query, idx)
        s_raw = bm25_raw.score(query, idx)
        disc_score = max(s_sum, 0.90 * s_raw)
        alpha = compute_entity_consistency(doc["raw_text"], query_entities)
        raw_low = doc["raw_text"].lower()
        sum_low = doc["summary"].lower()

        ent_matches = [qe for qe in query_entities if qe in raw_low]
        req_raw_match = {}
        req_sum_match = {}
        for req in requirements:
            r_res = evaluate_clause_in_text(doc["raw_text"], query_entities, req, is_raw=True)
            s_res = evaluate_clause_in_text(doc["summary"], query_entities, req, is_raw=False)
            req_raw_match[req["name"]] = r_res["focus_ratio"]
            req_sum_match[req["name"]] = s_res["focus_ratio"]

        doc_meta.append({
            "idx": idx,
            "disc_score": disc_score,
            "alpha": alpha,
            "effective_rel": disc_score * alpha,
            "ent_matches": ent_matches,
            "raw_low": raw_low,
            "sum_low": sum_low,
            "req_raw_match": req_raw_match,
            "req_sum_match": req_sum_match,
        })

    # Phase 1: Multi-Entity Submodular Survey (~40% of budget)
    survey_cap = min(budget, max(45, int(budget * 0.40)))
    working_set: Dict[int, Dict] = {}
    tokens_used = 0
    survey_cov = {r["name"]: 0.0 for r in requirements}
    ent_cov = {qe: 0.0 for qe in query_entities}

    while tokens_used < survey_cap:
        best_meta = None
        best_gain = 0.0
        for m in doc_meta:
            idx = m["idx"]
            if idx in working_set or m["effective_rel"] <= 0.0:
                continue
            doc = corpus[idx]
            if tokens_used + doc["summary_tokens"] > survey_cap:
                continue

            submod_req = sum(
                (1.0 - survey_cov[r["name"]]) * max(m["req_sum_match"][r["name"]], 0.90 * m["req_raw_match"][r["name"]])
                for r in requirements
            )
            submod_ent = sum(1.0 - ent_cov[qe] for qe in m["ent_matches"])
            gain = m["alpha"] * (submod_ent * 2.5 + submod_req * 1.8 + 0.35 * m["disc_score"]) / max(1, doc["summary_tokens"])
            if gain > best_gain:
                best_gain = gain
                best_meta = m

        if best_meta is None:
            break
        idx = best_meta["idx"]
        doc = corpus[idx]
        working_set[idx] = {
            "doc_idx": idx,
            "id": doc["id"],
            "doc": doc,
            "tier": "SUMMARY",
            "rel": best_meta["effective_rel"],
            "meta": best_meta,
            "text": doc["summary"],
            "cost": doc["summary_tokens"],
        }
        tokens_used += doc["summary_tokens"]
        for r in requirements:
            ms = max(best_meta["req_sum_match"][r["name"]], 0.90 * best_meta["req_raw_match"][r["name"]])
            if ms > 0.25:
                survey_cov[r["name"]] = 1.0 - (1.0 - survey_cov[r["name"]]) * (1.0 - 0.6 * ms)
        for qe in best_meta["ent_matches"]:
            ent_cov[qe] = 1.0

    discovered_bridges: Dict[str, float] = {}
    inspected_for_bridges: Set[int] = set()

    def harvest_bridges_from_ws():
        existing = set(query_entities) | set(discovered_bridges.keys())
        sorted_ws = sorted(working_set.values(), key=lambda x: (x["tier"] == "RAW", x["rel"]), reverse=True)
        for it in sorted_ws[:3]:
            if it["doc_idx"] in inspected_for_bridges and it["tier"] == "SUMMARY":
                continue
            bridges = extract_bridge_entities(it["text"], existing)
            for rank, b in enumerate(bridges):
                if b not in discovered_bridges:
                    discovered_bridges[b] = max(0.5, it["rel"] * (0.85 ** rank))
                    existing.add(b)
            if it["tier"] == "RAW":
                inspected_for_bridges.add(it["doc_idx"])

    def bridge_bonus_for_doc(m: Dict[str, Any]) -> float:
        if not discovered_bridges:
            return 0.0
        best_b = 0.0
        for b, w in discovered_bridges.items():
            if b in m["sum_low"]:
                best_b = max(best_b, w * 2.0)
            elif b in m["raw_low"]:
                best_b = max(best_b, w * 1.6)
        return best_b

    harvest_bridges_from_ws()

    if trace:
        print(f"  [Entities E_Q]: {query_entities} | [Bridges]: {list(discovered_bridges.keys())}")
        print(f"  [Survey]:       {[it['id'] for it in working_set.values()]} ({tokens_used} tk)")

    # Phase 2 & 3: Zero-Residual + Bridge-Aware Upgrade & Safe Backfill
    while tokens_used < budget:
        harvest_bridges_from_ws()

        req_status = []
        conflicted_docs = set()

        for req in requirements:
            rname = req["name"]
            best_suff = 0.0
            best_ws_focus = 0.0
            summary_has_residual = False
            val_to_docs: Dict[str, List[int]] = {}

            for idx, it in working_set.items():
                is_raw = (it["tier"] == "RAW")
                res = evaluate_clause_in_text(it["text"], query_entities, req, is_raw=is_raw)
                best_suff = max(best_suff, res["sufficiency"])
                best_ws_focus = max(best_ws_focus, res["focus_ratio"])

                if (not is_raw) and res["sufficiency"] >= 0.70:
                    if it["meta"]["req_raw_match"][rname] - it["meta"]["req_sum_match"][rname] > 0.12:
                        summary_has_residual = True

                if res["sufficiency"] >= 0.70 and res["extracted_vals"]:
                    val_to_docs.setdefault(res["extracted_vals"][0], []).append(idx)

            has_conflict = len(val_to_docs) > 1
            if has_conflict:
                for dlist in val_to_docs.values():
                    for d_idx in dlist:
                        if working_set[d_idx]["tier"] == "SUMMARY":
                            conflicted_docs.add(d_idx)

            corpus_has_better_raw = False
            for m in doc_meta:
                m_idx = m["idx"]
                is_already_raw = (m_idx in working_set and working_set[m_idx]["tier"] == "RAW")
                if not is_already_raw and m["alpha"] >= 0.80:
                    if m["req_raw_match"][rname] > best_ws_focus + 0.15 and m["req_raw_match"][rname] >= 0.45:
                        corpus_has_better_raw = True
                        break

            is_covered = (
                (best_suff >= 0.70)
                and (not has_conflict)
                and (not summary_has_residual)
                and (not corpus_has_better_raw)
            )
            req_status.append((req, is_covered))

        uncovered_reqs = [req for req, cov in req_status if not cov]
        covered_entities = set()
        for it in working_set.values():
            for qe in it["meta"]["ent_matches"]:
                covered_entities.add(qe)
        uncovered_entities = [qe for qe in query_entities if qe not in covered_entities]

        need_bridge_chase = bool(uncovered_reqs) or is_complex_hop
        unverified_bridge = False
        if need_bridge_chase:
            for b in discovered_bridges:
                b_in_raw = any(it["tier"] == "RAW" and b in it["meta"]["raw_low"] for it in working_set.values())
                if not b_in_raw:
                    if any(b in m["raw_low"] and (m["idx"] not in working_set or working_set[m["idx"]]["tier"] == "SUMMARY") for m in doc_meta):
                        unverified_bridge = True
                        break

        can_certify_halt = (
            (not uncovered_reqs)
            and (not uncovered_entities)
            and (not unverified_bridge)
        )

        if can_certify_halt:
            if trace:
                print(f"  [Certified Halt]: At {tokens_used}/{budget} tk")
            break

        if uncovered_entities or unverified_bridge:
            best_new = None
            best_new_score = 0.0
            for m in doc_meta:
                idx = m["idx"]
                if idx in working_set:
                    continue
                doc = corpus[idx]
                if tokens_used + doc["summary_tokens"] > budget:
                    continue
                ent_hit = sum(1.0 for qe in uncovered_entities if qe in m["raw_low"])
                br_bonus = bridge_bonus_for_doc(m)
                if ent_hit == 0 and br_bonus == 0:
                    continue
                score = (ent_hit * 4.0 + br_bonus * 2.5 + m["effective_rel"]) / max(1, doc["summary_tokens"])
                if score > best_new_score:
                    best_new_score = score
                    best_new = m

            if best_new is not None:
                idx = best_new["idx"]
                doc = corpus[idx]
                working_set[idx] = {
                    "doc_idx": idx,
                    "id": doc["id"],
                    "doc": doc,
                    "tier": "SUMMARY",
                    "rel": best_new["effective_rel"] + bridge_bonus_for_doc(best_new),
                    "meta": best_new,
                    "text": doc["summary"],
                    "cost": doc["summary_tokens"],
                }
                tokens_used += doc["summary_tokens"]
                if trace:
                    print(f"  [Pull Entity/Bridge]: +{doc['id']} SUMMARY (+{doc['summary_tokens']} tk)")
                continue

        best_item = None
        best_roi = 0.0
        for idx, it in working_set.items():
            if it["tier"] == "RAW":
                continue
            doc = it["doc"]
            meta = it["meta"]
            upgrade_cost = doc["raw_tokens"] - doc["summary_tokens"]
            if tokens_used + upgrade_cost > budget:
                continue

            total_gap = 0.0
            for req in (uncovered_reqs or requirements):
                rname = req["name"]
                s_res = evaluate_clause_in_text(doc["summary"], query_entities, req, is_raw=False)
                vis_gap = s_res["topical_match"] * (1.0 - s_res["sufficiency"])
                hidden_clue = max(0.0, meta["req_raw_match"][rname] - meta["req_sum_match"][rname])
                raw_sig = 0.8 * meta["req_raw_match"][rname] if meta["req_raw_match"][rname] >= 0.45 else 0.0
                gap = vis_gap + 1.5 * hidden_clue + (0.6 * raw_sig if hidden_clue > 0.12 else 0.0)
                if idx in conflicted_docs and s_res["topical_match"] > 0:
                    gap += 1.5
                if gap > 0.12:
                    total_gap += gap

            br_b = bridge_bonus_for_doc(meta) if need_bridge_chase else 0.0
            ent_b = 1.5 if any(qe in meta["raw_low"] for qe in uncovered_entities) else 0.0
            effective_rel = max(it["rel"], meta["effective_rel"] + br_b)

            upgrade_weight = total_gap + (1.2 if br_b > 0 else 0.0) + ent_b
            if upgrade_weight == 0.0 and not can_certify_halt:
                upgrade_weight = 0.25

            roi = (effective_rel * upgrade_weight) / max(1, upgrade_cost)
            if roi > best_roi:
                best_roi = roi
                best_item = it

        if best_item is not None and best_roi > 0.0:
            doc = best_item["doc"]
            upgrade_cost = doc["raw_tokens"] - doc["summary_tokens"]
            best_item["tier"] = "RAW"
            best_item["text"] = doc["raw_text"]
            best_item["cost"] = doc["raw_tokens"]
            tokens_used += upgrade_cost
            if trace:
                print(f"  [Upgrade RAW]: {doc['id']} (+{upgrade_cost} tk, ROI={best_roi:.3f})")
            continue

        best_new = None
        best_new_score = 0.0
        for m in doc_meta:
            idx = m["idx"]
            if idx in working_set:
                continue
            doc = corpus[idx]
            if tokens_used + doc["summary_tokens"] > budget:
                continue
            rel = m["effective_rel"] + bridge_bonus_for_doc(m)
            if rel <= 0.0:
                continue
            score = rel / max(1, doc["summary_tokens"])
            if score > best_new_score:
                best_new_score = score
                best_new = m

        if best_new is not None:
            idx = best_new["idx"]
            doc = corpus[idx]
            working_set[idx] = {
                "doc_idx": idx,
                "id": doc["id"],
                "doc": doc,
                "tier": "SUMMARY",
                "rel": best_new["effective_rel"] + bridge_bonus_for_doc(best_new),
                "meta": best_new,
                "text": doc["summary"],
                "cost": doc["summary_tokens"],
            }
            tokens_used += doc["summary_tokens"]
            if trace:
                print(f"  [Backfill]:    +{doc['id']} SUMMARY (+{doc['summary_tokens']} tk)")
        else:
            break

    return tokens_used, list(working_set.values())
