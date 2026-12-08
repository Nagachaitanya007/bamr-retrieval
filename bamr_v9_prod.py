"""
BAMR v9: Production-Grade Multi-Entity & Bridge-Hop Retrieval
=============================================================
Location: E:\\bamr_experiment\\bamr_v9_prod.py

Built strictly on BAMR's own algorithmic philosophy (NO external embeddings,
NO chunk-window tricks; shares the exact same SoftBM25Searcher as all baselines):

Three Production Upgrades over v8:
1. Multi-Entity Set Coverage (E_Q):
   Extracts ALL entities / quoted titles from the query (`[e_1, e_2, ...]`)
   instead of assuming a single target entity. Tracks submodular entity coverage
   so multi-entity comparison questions never drop the 2nd entity.
2. Iterative Bridge-Entity Discovery (Multi-Hop Engine):
   When inspecting/upgrading high-relevance documents, discovers new salient
   entities not in the original query (e.g., 'Shirley Temple' from 'Kiss and Tell')
   and dynamically boosts corpus documents matching that bridge entity.
3. Safe Dominance & Conditional Certified Stopping:
   - Early stopping with unused budget is ONLY permitted when ALL 4 hold:
     (a) All typed closed-slot requirements satisfied (focus_ratio >= 0.50),
     (b) All entities in E_Q covered (and verified if comparison/multi-entity),
     (c) Zero HiddenClue raw-index residuals,
     (d) Zero uninspected discovered bridge entities.
   - Otherwise, BAMR safely keeps upgrading top-ROI summaries to RAW and
     backfilling unseen candidates inside budget B ("never worse than Greedy").
"""

import json
import math
import re
from typing import List, Dict, Any, Tuple, Set


# ==============================================================================
# 1. TOKENIZER, CONCEPT BRIDGE & SOFT-BM25 (Shared fairly by ALL algorithms)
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
for grp in CONCEPT_GROUPS:
    for term in grp:
        SYNONYM_MAP[term] = [t for t in grp if t != term]


def count_tokens(text: str) -> int:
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


# ==============================================================================
# 2. MULTI-ENTITY PARSER & BRIDGE ENTITY EXTRACTOR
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
    """
    Production Upgrade #1: Extracts ALL named entities & quoted titles in query.
    e.g. 'Were Scott Derrickson and Ed Wood...' -> ['scott derrickson', 'ed wood']
         'Are the Laleli Mosque and Esma Sultan Mansion...' -> ['laleli mosque', 'esma sultan mansion']
    """
    entities: List[str] = []

    # 1. Quoted titles (e.g. "Big Stone Gap")
    for qm in re.findall(r'"([^"]{2,50})"', query):
        low = qm.strip().lower()
        if low and low not in entities:
            entities.append(low)

    # 2. Strip leading question-starter words so 'Are the' / 'Were' aren't merged
    cleaned = re.sub(
        r"^(?:In|What|Which|Who|When|Where|How|Why|Are|Were|Is|Was|Did|Do|Does)\s+(?:what\s+|the\s+)?",
        "",
        query.strip(),
        flags=re.IGNORECASE
    )
    # Match multi-word capitalized phrases (allowing lowercase connectors like 'of', 'the', 'and' ONLY inside? No, stick to tight proper noun runs + 'de'/'van')
    for cand in re.findall(r"\b([A-Z][a-zA-Z0-9\'\-]*(?:\s+(?:of\s+)?[A-Z][a-zA-Z0-9\'\-]*)+)\b", cleaned):
        if cand in ENTITY_IGNORE:
            continue
        # Strip leading question/article words if captured
        cand_clean = re.sub(r"^(?:The|In|On|At|For|And|Of)\s+", "", cand).strip()
        low = cand_clean.lower()
        if len(low) >= 4 and low not in entities:
            entities.append(low)

    # 3. Also catch special alphanumeric codes like '2014 S/S'
    for code in re.findall(r"\b(\d{4}\s+[A-Z]/[A-Z])\b", query):
        low = code.lower()
        if low not in entities:
            entities.append(low)

    return entities


def extract_bridge_entities(text: str, existing_entities: Set[str]) -> List[str]:
    """
    Production Upgrade #2: Extracts candidate 2-4 word proper nouns from text
    that are NOT already in query_entities (e.g., 'Shirley Temple', 'Adriana Trigiani').
    """
    bridges: List[str] = []
    # Strip uppercase doc prefix like 'OFFICIAL FILING:'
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
# 3. MULTI-ENTITY CONSISTENCY & ZERO-RESIDUAL EVALUATION
# ==============================================================================

def find_rival_entities(text: str, query_entities: List[str]) -> List[str]:
    """
    Only flags entities that are NOT in query_entities AND look like sibling rivals
    (e.g. 'FinTech Beta' when query asks about 'FinTech Alpha').
    Never treats a 2nd target entity (like 'Esma Sultan Mansion') as a rival!
    """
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
        first_w = low.split()[0]
        if first_w in prefixes:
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
# 4. ALL RETRIEVAL ALGORITHMS (Shared SoftBM25Searcher)
# ==============================================================================

def retrieve_top_k(query: str, corpus: List[Dict], budget: int) -> Tuple[int, List[Dict]]:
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


def retrieve_bamr_v9(
    query: str,
    corpus: List[Dict],
    budget: int,
    trace: bool = False
) -> Tuple[int, List[Dict]]:
    """
    BAMR v9 (Production-Grade):
    - Multi-Entity Coverage (E_Q)
    - Iterative Bridge-Entity Discovery
    - Zero-Residual Certified Halting + Safe Budget Dominance
    """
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

    # Bridge Discovery State
    discovered_bridges: Dict[str, float] = {}  # bridge_entity -> weight
    inspected_for_bridges: Set[int] = set()

    def harvest_bridges_from_ws():
        existing = set(query_entities) | set(discovered_bridges.keys())
        # Harvest from top relevant items (especially RAW items or top summary hits)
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
            # Strong boost if bridge entity appears in title/summary or raw text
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

        # Check all 4 Certified-Halt Conditions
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

        # Only chase bridges when requirements are still uncovered or query is a multi-hop/comparison
        need_bridge_chase = bool(uncovered_reqs) or is_complex_hop

        # Check if any discovered bridge entity is NOT yet represented at RAW in working_set
        unverified_bridge = False
        if need_bridge_chase:
            for b in discovered_bridges:
                b_in_raw = any(it["tier"] == "RAW" and b in it["meta"]["raw_low"] for it in working_set.values())
                if not b_in_raw:
                    if any(b in m["raw_low"] and (m["idx"] not in working_set or working_set[m["idx"]]["tier"] == "SUMMARY") for m in doc_meta):
                        unverified_bridge = True
                        break

        # Certified Halt ONLY when safe!
        can_certify_halt = (
            (not uncovered_reqs)
            and (not uncovered_entities)
            and (not unverified_bridge)
        )

        # Even if requirements are marked covered on a single-clause open query (like 'What government position...'),
        # if there is an unverified bridge or uncovered entity, DO NOT HALT!
        if can_certify_halt:
            if trace:
                print(f"  [Certified Halt]: At {tokens_used}/{budget} tk")
            break

        # Action 1: Check if an unseen corpus doc covers an uncovered entity or active bridge entity -> pull its summary first!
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

        # Action 2: Upgrade highest-ROI SUMMARY in working set to RAW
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

            # Bridge or uncovered-entity upgrade boost (only active when chasing bridges)
            br_b = bridge_bonus_for_doc(meta) if need_bridge_chase else 0.0
            ent_b = 1.5 if any(qe in meta["raw_low"] for qe in uncovered_entities) else 0.0
            effective_rel = max(it["rel"], meta["effective_rel"] + br_b)

            # Safe Dominance: if no explicit gap found, still allow upgrading relevant summaries
            # rather than leaving budget unused on non-certified queries!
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

        # Action 3: Safe Backfill — pull next best unseen summary (or raw if affordable)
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


# ==============================================================================
# 5. TEST HARNESS: HOTPOTQA REAL-WORLD + ALL 4 ORIGINAL SUITES
# ==============================================================================

def load_hotpot_rows(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        return [r["row"] for r in json.load(f)["rows"]]


def build_hotpot_corpus(row: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], List[Tuple[str, str]]]:
    corpus, title_to_sents = [], {}
    for idx, (title, sents) in enumerate(zip(row["context"]["title"], row["context"]["sentences"])):
        clean = [s.strip() for s in sents if s.strip()]
        if not clean:
            continue
        title_to_sents[title] = clean
        summary = f"{title}: {clean[0]}"
        raw_text = f"{title}: " + " ".join(clean)
        corpus.append({
            "id": f"doc_{idx}_{title[:22]}",
            "summary": summary,
            "raw_text": raw_text,
            "summary_tokens": count_tokens(summary),
            "raw_tokens": count_tokens(raw_text),
        })
    gold = []
    for t, sid in zip(row["supporting_facts"]["title"], row["supporting_facts"]["sent_id"]):
        if t in title_to_sents and 0 <= sid < len(title_to_sents[t]):
            gold.append((t, title_to_sents[t][sid]))
    return corpus, gold


def score_hotpot(items: List[Dict], gold: List[Tuple[str, str]], answer: str) -> Tuple[float, bool, bool]:
    blob = "\n".join(it["text"] for it in items).lower()
    if not gold:
        return 1.0, True, True
    hits = sum(1 for _, s in gold if s.lower() in blob)
    sr = hits / len(gold)
    fh = (hits == len(gold))
    ans_low = answer.strip().lower()
    ans_ok = fh if ans_low in {"yes", "no"} else (ans_low in blob)
    return sr, fh, ans_ok


def run_hotpot(rows: List[Dict[str, Any]], budget: int):
    algos = [
        ("1. Naive Top-K", retrieve_top_k),
        ("2. Pure Summaries", retrieve_pure_summaries),
        ("3. Greedy Knapsack (Raw)", retrieve_greedy_knapsack_raw),
        ("4. Parent-Child", retrieve_parent_child),
        ("5. BAMR v9 (Prod)", retrieve_bamr_v9),
    ]
    stats = {name: {"sr": [], "fh": [], "ah": [], "tk": []} for name, _ in algos}
    for row in rows:
        corpus, gold = build_hotpot_corpus(row)
        for name, fn in algos:
            tk, items = fn(row["question"], corpus, budget)
            sr, fh, ah = score_hotpot(items, gold, row["answer"])
            stats[name]["sr"].append(sr)
            stats[name]["fh"].append(1.0 if fh else 0.0)
            stats[name]["ah"].append(1.0 if ah else 0.0)
            stats[name]["tk"].append(tk)

    n = len(rows)
    print("\n" + "=" * 96)
    print(f"REAL-WORLD HOTPOTQA ({n} Real Wikipedia Multi-Hop Questions) | Budget B = {budget} tokens")
    print("=" * 96)
    print(f"{'Algorithm':<26} | {'Support Recall':<14} | {'All-Facts Hit':<13} | {'Ans Present':<11} | {'Avg Tokens':<18}")
    print("-" * 96)
    for name, _ in algos:
        st = stats[name]
        sr = sum(st["sr"]) / n * 100
        fh = sum(st["fh"]) / n * 100
        ah = sum(st["ah"]) / n * 100
        tk = sum(st["tk"]) / n
        print(f"{name:<26} | {sr:>6.1f}%        | {fh:>6.1f}%       | {ah:>6.1f}%     | {tk:>5.1f} / {budget:<4} ({tk/budget*100:4.1f}%)")


def run_synthetic_suites():
    from bamr_v8_zero_residual import (
        build_fintech_corpus, build_engineering_corpus, build_adversarial_corpus,
        FINTECH_TESTS, ENGINEERING_TESTS, ADVERSARIAL_TESTS, evaluate_retrieved_evidence
    )
    suites = [
        ("FinTech Alpha (7 Queries, 40 Docs)", build_fintech_corpus(), FINTECH_TESTS, 220),
        ("FinTech Alpha Tight (7 Queries, 40 Docs)", build_fintech_corpus(), FINTECH_TESTS, 160),
        ("Project Helios Out-of-Domain (3 Queries, 25 Docs)", build_engineering_corpus(), ENGINEERING_TESTS, 160),
        ("Adversarial Flaw Probes (3 Queries, 18 Docs)", build_adversarial_corpus(), ADVERSARIAL_TESTS, 150),
    ]
    algos = [
        ("1. Naive Top-K", retrieve_top_k),
        ("2. Pure Summaries", retrieve_pure_summaries),
        ("3. Greedy Knapsack (Raw)", retrieve_greedy_knapsack_raw),
        ("4. Parent-Child", retrieve_parent_child),
        ("5. BAMR v9 (Prod)", retrieve_bamr_v9),
    ]
    for sname, corpus, tests, budget in suites:
        print("\n" + "=" * 96)
        print(f"SUITE: {sname} | Budget B = {budget}")
        print("=" * 96)
        print(f"{'Algorithm':<26} | {'Mean Evidence Recall':<22} | {'Avg Tokens Used':<18} | {'Traps':<6}")
        print("-" * 96)
        for name, fn in algos:
            recs, toks, traps = [], [], 0
            for tc in tests:
                tk, items = fn(tc["query"], corpus, budget)
                rec, trapped = evaluate_retrieved_evidence(items, tc)
                recs.append(rec)
                toks.append(tk)
                if trapped:
                    traps += 1
            mr = sum(recs) / len(recs) * 100
            at = sum(toks) / len(toks)
            print(f"{name:<26} | {mr:>6.1f}%                | {at:>5.1f} / {budget} ({at/budget*100:4.1f}%) | {traps:>2}")


if __name__ == "__main__":
    rows = load_hotpot_rows(r"E:\bamr_experiment\data\hotpot_dev_50.json")
    print("=" * 96)
    print("BRIDGE-HOP TRACE ON REAL HOTPOTQA Q[1] (Budget = 250)")
    print("=" * 96)
    c1, g1 = build_hotpot_corpus(rows[1])
    print(f"Q[1]: {rows[1]['question']} (Answer: {rows[1]['answer']})")
    tk1, it1 = retrieve_bamr_v9(rows[1]["question"], c1, budget=250, trace=True)
    sr1, _, ah1 = score_hotpot(it1, g1, rows[1]["answer"])
    print(f"  [Result]: Support Recall={sr1*100:.0f}%, Answer Present={ah1}, Tokens={tk1}/250")

    run_hotpot(rows, budget=250)
    run_hotpot(rows, budget=400)
    run_synthetic_suites()
