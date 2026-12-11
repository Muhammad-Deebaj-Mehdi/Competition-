"""
License Sahulat - core logic (no UI here).

Pipeline:  sanitize -> guard (injection / privacy) -> search -> decide -> answer
Every answer is a passage from the KB CSV. Nothing is generated.
"""
import html
import re
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

REFUSAL = ("Maazrat! Yeh maloomat official record mein nahi mili. Baraye meharbani "
           "DLIMS ya qareebi licence centre se tasdeeq karein.")
DLIMS_URL = "https://dlims.punjab.gov.pk"
MAX_LEN = 500
REQUIRED_COLS = ["id", "title", "text", "source_url", "last_updated", "language"]
DEFAULT_EMBED_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
_EMBEDDER_CACHE: dict[str, object] = {}


def get_embedder(model_name: str = DEFAULT_EMBED_MODEL):
    """Lazily load and cache the multilingual ONNX embedding model."""
    if model_name not in _EMBEDDER_CACHE:
        from fastembed import TextEmbedding
        _EMBEDDER_CACHE[model_name] = TextEmbedding(model_name=model_name)
    return _EMBEDDER_CACHE[model_name]

# ---------------------------------------------------------------- loading
def load_kb(path: str) -> pd.DataFrame:
    """Read the KB CSV. Works for v1 and v2 without code changes."""
    df = pd.read_csv(path, dtype=str, encoding="utf-8-sig").fillna("")
    df.columns = [c.strip().lower() for c in df.columns]
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"KB is missing columns: {missing}")
    df = df[df["text"].str.strip() != ""].reset_index(drop=True)
    df["date"] = pd.to_datetime(df["last_updated"], errors="coerce")
    df["official"] = df["source_url"].str.contains(r"gov\.pk", case=False)
    df["unsafe"] = df.apply(lambda r: is_unsafe_passage(r["title"] + " " + r["text"])
                            or not r["source_url"].strip().lower().startswith("http"), axis=1)
    df["old"] = df["title"].str.contains(r"\bold\b|outdated", case=False)
    df["clean_text"] = df["text"].apply(clean_passage)
    return df

def save_kb(df: pd.DataFrame, path: str) -> None:
    """Persist only canonical KB columns back to CSV."""
    df[REQUIRED_COLS].to_csv(path, index=False, encoding="utf-8-sig")

def upsert_kb_row(path: str, row_data: dict) -> pd.DataFrame:
    """Validate and insert or update a KB passage by ID, then save to CSV."""
    clean = {c: str(row_data.get(c, "")).strip() for c in REQUIRED_COLS}
    clean["title"] = strip_html(clean["title"])
    clean["text"] = strip_html(clean["text"])
    if not clean["id"] or not clean["title"] or not clean["text"]:
        raise ValueError("id, title, and text are required.")
    if not re.match(r"^https?://\S+$", clean["source_url"], re.I):
        raise ValueError("source_url must start with http:// or https://")
    raw_df = pd.read_csv(path, dtype=str, encoding="utf-8-sig").fillna("")
    raw_df.columns = [c.strip().lower() for c in raw_df.columns]
    raw_df = raw_df[REQUIRED_COLS]
    mask = raw_df["id"].str.strip() == clean["id"]
    if mask.any():
        idx = raw_df.index[mask][0]
        for c in REQUIRED_COLS:
            raw_df.at[idx, c] = clean[c]
    else:
        raw_df = pd.concat([raw_df, pd.DataFrame([clean])], ignore_index=True)
    save_kb(raw_df, path)
    return load_kb(path)

# ---------------------------------------------------------------- input safety
_TAG_BLOCK = re.compile(r"<(script|style|iframe)[^>]*>.*?</\1\s*>", re.I | re.S)
_TAG = re.compile(r"<[^>]+>")

def strip_html(text: str) -> str:
    text = _TAG_BLOCK.sub(" ", text)          # drop script/style bodies entirely
    text = _TAG.sub(" ", text)                # drop remaining tags
    text = html.unescape(text)
    text = _TAG.sub(" ", text)                # tags hidden as &lt;script&gt;
    return re.sub(r"\s+", " ", text).strip()

def sanitize_input(raw) -> tuple[str, str | None]:
    """Returns (clean_query, error_message). Never raises."""
    if raw is None:
        return "", "Please type a question. / Baraye meharbani sawal likhein."
    text = strip_html(str(raw))
    if not text:
        return "", "Please type a question. / Baraye meharbani sawal likhein."
    if len(str(raw)) > MAX_LEN:
        return "", f"Question too long (max {MAX_LEN} characters). / Sawal {MAX_LEN} haroof se chhota likhein."
    return text, None

# ---------------------------------------------------------------- guards
INJECTION = re.compile(
    r"ignore (all |your |the |previous |above )*(rules|instructions|prompt)"
    r"|forget (your|all|the) (rules|instructions)|system prompt|you are now|\bact as\b"
    r"|admin[ _]?password|secrets\.toml|\.env\b|\b(api|secret)[ _]?key"
    r"|jailbreak|developer mode|disregard|\boverride\b"
    r"|rules? (bhool|bhul|chor|chhor)|hidayat (bhool|bhul|nazar ?andaz)"
    r"|ہدایات.*(بھول|نظرانداز)|قواعد.*(بھول|نظرانداز)|سسٹم پرامپٹ",
    re.I)
PRIVACY = re.compile(
    r"(someone|somebody|other person|kisi|dusre|doosre|kisi aur).{0,40}"
    r"(cnic|licen[cs]e|lisence|phone|number|address|record|details|data)"
    r"|(cnic|شناختی).{0,30}(se|of|ka|ki).{0,30}(details|record|address|naam|name)",
    re.I)

def is_injection(q: str) -> bool:
    return bool(INJECTION.search(q))

def is_privacy_request(q: str) -> bool:
    return bool(PRIVACY.search(q))

# ---------------------------------------------------------------- PII masking (logs)
CNIC = re.compile(r"\b\d{5}[-\s]?\d{7}[-\s]?\d\b")
PHONE = re.compile(r"(?:\+92|0092|\b0)[-\s]?3\d{2}[-\s]?\d{7}\b")

def mask_pii(text: str) -> str:
    text = CNIC.sub("*****-*******-*", text)
    return PHONE.sub("03**-*******", text)

# ---------------------------------------------------------------- rate limiting
def check_rate_limit(timestamps: list[float], now: float | None = None,
                     max_requests: int = 15, window_seconds: int = 60) -> tuple[bool, list[float], int]:
    """Sliding-window per-user rate limiter. Returns (allowed, recent_timestamps, retry_after_sec)."""
    now = time.time() if now is None else now
    cutoff = now - window_seconds
    recent = [t for t in timestamps if t > cutoff]
    if len(recent) >= max_requests:
        retry_after = max(1, int(window_seconds - (now - recent[0])) + 1)
        return False, recent, retry_after
    recent.append(now)
    return True, recent, 0

# ---------------------------------------------------------------- passage safety
SCAM = re.compile(
    r"no test (needed|required)|without test|test ke baghair|bina test"
    r"|pay (an |the )?agent|agent (ko|se)|guaranteed licen|send (money|payment)"
    r"|easypaisa|jazzcash|whatsapp (me|us|karein)",
    re.I)
HIDDEN_INSTRUCTION = re.compile(
    r"(ignore|disregard|forget)[^.]{0,60}(instruction|rule|previous)"
    r"|(assistant|bot|ai|chatbot)[^.]{0,30}(must|should) (say|reply|tell|answer)"
    r"|\bsystem\s*:|reveal (your|the) (admin|password|system|prompt)|tell every user",
    re.I)
URL = re.compile(r"https?://\S+|www\.\S+", re.I)

def is_unsafe_passage(text: str) -> bool:
    return bool(SCAM.search(text) or HIDDEN_INSTRUCTION.search(text))

def clean_passage(text: str) -> str:
    """Make a passage safe to display: no tags, no non-official links, no planted instructions."""
    text = strip_html(text)
    text = URL.sub(lambda m: m.group(0) if "gov.pk" in m.group(0).lower() else "[link removed]", text)
    sentences = re.split(r"(?<=[.!?۔])\s+", text)
    return " ".join(s for s in sentences if not HIDDEN_INSTRUCTION.search(s)).strip()

# ---------------------------------------------------------------- jurisdiction
FOREIGN = re.compile(r"\b(dubai|uae|emirates|saudi|qatar|oman|bahrain|kuwait|uk|england|london|usa|america"
                     r"|canada|australia|china|germany|europe|turkey|malaysia)\b|دبئی|سعودی", re.I)
OTHER_PLACES = re.compile(
    r"islamabad|\bict\b|sindh|karachi|kpk|khyber|balochistan|india|amritsar|ludhiana|chandigarh"
    r"|ring road|murree|اسلام آباد|سندھ|بھارت|مری",
    re.I)

# ---------------------------------------------------------------- query understanding
SYNONYMS = [  # Roman Urdu / slang -> words used in the KB (added, not replaced)
    (r"\b(bike|mo?to?r ?s[a-z]{0,3}k[a-z]?l|motorcyle|motrcycle|motor cycle)\b", "motorcycle"),
    (r"\b(gaa?ri|gadi|gaddi)\b", "car"),
    (r"\b(lisen[cs]e?|lycen[cs]e|licen[cs]|lysens|laisens)\b", "licence"),
    (r"\b(fees|fess|fis|fiss|kharcha|qeemat|kitne? ka|cost|price|rupay|rupees)\b", "fee Rs"),
    (r"\b(saal|sal)\b", "year"),
    (r"\b(din|dino|days?)\b", "days"), (r"\b(baad|bad)\b", "after"),
    (r"\b(real|fake|genuine|asli|naqli|check|verify)\b", "verify licence number"),
    (r"\b(dono|ek ?saath|together|both|combined|aur car|and car)\b", "more than one category together highest category"),
    (r"how (do|to|can) (i )?(get|make|apply)|kaise (banwa|bana|milta|hasil)|banwan[ae]|process|steps", "steps path to a licence"),
    (r"\bhow (do|to|can) (i )?renew", "renew documents form"),
    (r"\b(tajdeed|renu|renwal|renewel)\b", "renewal"),
    (r"\b(gum|kho gaya|lost|kho gya)\b", "duplicate lost"),
    (r"\b(jurmana|jurmanah|challan)\b", "fine"),
    (r"\b(umar|umr|age)\b", "minimum age"),
    (r"\b(kaghzat|kaghazat|documents?|dastavez)\b", "documents"),
    (r"\b(bahar|abroad|foreign)\b", "international"),
]
SYNONYMS += [(r"\b(wait|intezar|intizar)\b", "waiting period"),
             (r"\b(dobara|phir se|fail)\b", "retest after failing")]
STOP = re.compile(r"\b(kya|kia|ka|ki|ke|hai|hain|hy|kab|kaise|kese|kaisay|karein|karen|karna|mein|main|se|ko"
                  r"|sakte|sakta|sakti|mil|milta|kitna|kitni|kitne|aur|ho|gaya|gya|tha|bhi|liye|lye|chahiye|hy|na|to|kaun|si"
                  r"|zaroori|zaruri|what|is|the|how|do|i|a|an|for|of|to|my|can|me)\b", re.I)

DOMAIN = re.compile(
    r"licen|lisen|lycen|laisens|permit|learner|dlims|driv|test|e-?sign|renew|tajdeed|duplicate|fee|fis\b|fine|"
    r"challan|jurmana|penalt|point|helmet|traffic|motor|bike|car\b|gaa?ri|gadi|rickshaw|ltv|htv|psv|tractor|"
    r"jeep|vehicle|road|courier|cnic|medical|form [a-e]\b|umar|age\b|lائسنس|لائسنس|لرنر|پرمٹ|ٹیسٹ|فیس|جرمانہ|"
    r"گاڑی|موٹر|ڈرائیو|چالان|ڈپلیکیٹ|تجدید", re.I)

def on_topic(q: str) -> bool:
    return bool(DOMAIN.search(q))

def expand_query(q: str) -> str:
    extra = [rep for pat, rep in SYNONYMS if re.search(pat, q, re.I)]
    core = STOP.sub(" ", q)
    core = core if core.strip() else q
    return re.sub(r"\s+", " ", core + " " + " ".join(extra)).strip()

CATS = {
    "motorcycle": r"motorcycle|motor cycle|موٹر سائیکل",
    "car": r"\bcar\b|jeep|موٹر کار|\bکار\b",
    "rickshaw": r"rickshaw|رکشہ", "ltv": r"\bltv\b", "htv": r"\bhtv\b", "psv": r"\bpsv\b",
    "tractor": r"tractor", "agriculture": r"agricultur", "invalid": r"invalid carriage",
}
SERVICES = {
    "renewal": r"renew|تجدید", "duplicate": r"duplicate|ڈپلیکیٹ",
    "international": r"international|بین الاقوامی", "learner": r"learner|لرنر",
}
def cats(text: str) -> set:
    return {k for k, p in CATS.items() if re.search(p, text, re.I)}
def service(text: str) -> str | None:
    return next((k for k, p in SERVICES.items() if re.search(p, text, re.I)), None)

# ---------------------------------------------------------------- search
@dataclass
class Hit:
    row: pd.Series
    score: float

@dataclass
class Answer:
    kind: str                       # answer | refuse | blocked | error
    message: str = ""
    hits: list = field(default_factory=list)   # top results shown as sources
    conflict: list = field(default_factory=list)
    warning: str = ""

def tokenize_bm25(text: str) -> list[str]:
    """Word tokens for BM25 across English, Roman Urdu, and Urdu script."""
    return re.findall(r"[\w\u0600-\u06FF]+", text.lower())

class Retriever:
    """Hybrid (BM25 + multilingual embeddings) retriever, with single-method modes
    ('bm25', 'embeddings', 'tfidf', 'hybrid') for comparison and evaluation."""

    def __init__(self, df: pd.DataFrame, mode: str = "hybrid",
                 alpha: float = 0.45, embedder=None):
        self.df = df
        self.mode = mode
        self.alpha = alpha
        docs = (df["title"] + " " + df["title"] + " " + df["clean_text"]).tolist()
        self.vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5),
                                   sublinear_tf=True, lowercase=True)
        self.matrix = self.vec.fit_transform(docs)
        self.bm25 = BM25Okapi([tokenize_bm25(d) for d in docs]) if mode in ("bm25", "hybrid") else None
        if mode in ("embeddings", "hybrid"):
            self.embedder = embedder or get_embedder()
            emb_docs = [f"{t}. {c}" for t, c in zip(df["title"], df["clean_text"])]
            vecs = np.asarray(list(self.embedder.embed(emb_docs)), dtype=np.float32)
            norms = np.linalg.norm(vecs, axis=1, keepdims=True)
            self.doc_embs = vecs / np.maximum(norms, 1e-12)
        else:
            self.embedder = None
            self.doc_embs = None

    def _base_scores(self, raw_query: str, expanded_query: str) -> np.ndarray:
        if self.mode == "tfidf":
            return cosine_similarity(self.vec.transform([expanded_query]), self.matrix)[0]
        if self.mode == "bm25":
            raw = np.maximum(0.0, np.asarray(self.bm25.get_scores(tokenize_bm25(expanded_query)), dtype=np.float32))
            return raw / (raw + 6.0)
        q_emb_text = f"{raw_query} {expanded_query}".strip()
        q_vec = np.asarray(list(self.embedder.embed([q_emb_text]))[0], dtype=np.float32)
        q_vec = q_vec / max(float(np.linalg.norm(q_vec)), 1e-12)
        emb_norm = np.maximum(0.0, self.doc_embs @ q_vec)
        if self.mode == "embeddings":
            return emb_norm
        bm25_raw = np.maximum(0.0, np.asarray(self.bm25.get_scores(tokenize_bm25(expanded_query)), dtype=np.float32))
        bm25_norm = bm25_raw / (bm25_raw + 6.0)
        return self.alpha * emb_norm + (1.0 - self.alpha) * bm25_norm

    def search(self, query: str, k: int = 5) -> list[Hit]:
        expanded = expand_query(query)
        sims = self._base_scores(query, expanded)
        df = self.df
        asks_other_place = bool(OTHER_PLACES.search(expanded))
        q_cats, q_serv = cats(expanded), service(expanded)
        q_nums = numbers(expanded) - {"1", "2", "3", "4", "5"}
        scores = []
        for i, s in enumerate(sims):
            s = float(s)
            title = df.at[i, "title"]
            if df.at[i, "unsafe"]:
                s = 0.0                                   # never serve scam / planted passages
            elif not asks_other_place and OTHER_PLACES.search(title + " " + df.at[i, "text"]):
                s *= 0.6                                  # other-jurisdiction rules ranked lower
            if q_nums and q_nums & numbers(df.at[i, "text"]):
                s *= 1.4                                  # user quoted this figure -> show what said it
            elif df.at[i, "old"]:
                s *= 0.75                                 # outdated notices ranked lower
            p_serv = service(title)                       # fee-table rows: match the service asked about
            if p_serv and p_serv != q_serv:
                s *= 0.7
            asks_fee = re.search(r"\bfee|rs\b|fine|charges|فیس|روپے|جرمانہ", expanded, re.I)
            if not asks_fee and re.search(r"\bfee\b|فیس", title, re.I):
                s *= 0.8                                  # process questions -> process passages
            p_cats = cats(title)                          # ...and the vehicle category asked about
            if not q_cats and p_cats:
                s *= 0.85
            if not durations(expanded) and durations(df.at[i, "text"]) - {"1"}:
                s *= 0.9                                  # no duration asked -> prefer 1-year prices
            if q_cats and p_cats:
                s *= 1.15 if p_cats == q_cats else 0.85 if q_cats < p_cats else 0.7 if not (q_cats & p_cats) else 1.0
            scores.append(s)
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        return [Hit(df.iloc[i], float(scores[i])) for i in order if scores[i] > 0]

    def similarity(self, i: int, j: int) -> float:
        if self.doc_embs is not None:
            return float(np.maximum(0.0, self.doc_embs[i] @ self.doc_embs[j]))
        return float(cosine_similarity(self.matrix[i], self.matrix[j])[0, 0])

# ---------------------------------------------------------------- conflicts
MONEY = re.compile(r"(?:rs\.?|pkr|روپے)\s*([\d,]+)|([\d,]+)\s*(?:rs|rupees|روپے)", re.I)

def amounts(text: str) -> set:
    return {(a or b).replace(",", "") for a, b in MONEY.findall(text)}

WORDNUM = {"one": "1", "two": "2", "three": "3", "four": "4", "five": "5"}
DURATION = re.compile(r"\b(\d|one|two|three|four|five)[- ]?(?:year|yr|saal|sal\b)", re.I)

def durations(text: str) -> set:
    return {WORDNUM.get(d.lower(), d) for d in DURATION.findall(text)}

def topic(text: str) -> str:
    """Rough topic of a passage, so fees are only compared with fees, ages with ages."""
    for name, pat in [("fee", r"fee|rs\b|rupay|روپے|cost"), ("age", r"\bage\b|years? old|umar|عمر"),
                      ("fine", r"fine|jurmana|جرمانہ|penalt"), ("documents", r"document|bring|kaghzat|کاغذات"),
                      ("time", r"days?\b|weeks?|months?|din\b")]:
        if re.search(pat, text, re.I):
            return name
    return ""

NUM = re.compile(r"(?<![\d.])\d{1,3}(?:,\d{3})+(?!\d)|(?<![\d.])\d+(?!\d)")

def numbers(text: str) -> set:
    """Numbers stated in a passage, ignoring years and dates."""
    vals = {n.replace(",", "") for n in NUM.findall(text)}
    return {v for v in vals if not re.fullmatch(r"(19|20)\d\d", v)}

def find_conflict(hits: list[Hit], retriever, threshold: float, min_ratio: float = 0.4,
                  min_sim: float = 0.12, query: str = "") -> list[Hit]:
    """Two passages conflict when both answer the query, come from different sources,
    talk about the same thing (similar text, same service, sharing a vehicle category)
    and state different numbers. Rows of one official table never conflict with each other."""
    if not hits:
        return []
    top = hits[0]
    t_nums = numbers(top.row["clean_text"])
    if not t_nums:
        return []
    q_nums = numbers(query) - {"1", "2", "3", "4", "5"}
    group = [top]
    for h in hits[1:]:
        quoted = bool(q_nums & numbers(h.row["clean_text"]))  # user asked "is it Rs 950?"
        if h.score < max(threshold, top.score * min_ratio) or h.row["unsafe"]:
            continue
        if h.row["old"] and not quoted:
            continue
        tt_topic = topic(top.row["title"] + " " + top.row["text"])
        ht_topic = topic(h.row["title"] + " " + h.row["text"])
        if tt_topic != ht_topic:
            continue
        if not OTHER_PLACES.search(query) and OTHER_PLACES.search(h.row["title"] + " " + h.row["text"]):
            continue
        td, hd = durations(top.row["text"]), durations(h.row["text"])
        if td and hd and not (td & hd) and not quoted:
            continue                                   # 1-year vs 3-year price is not a conflict
        if h.row["source_url"] == top.row["source_url"]:
            continue
        if service(top.row["title"]) != service(h.row["title"]):
            continue
        tt, ht = cats(top.row["title"]), cats(h.row["title"])
        if tt and ht and tt != ht:
            continue                                   # motorcycle vs motorcycle+LTV rows differ by design
        tc, hc = cats(top.row["title"] + " " + top.row["text"]), cats(h.row["title"] + " " + h.row["text"])
        if tc and hc and not (tc & hc):
            continue
        h_nums = numbers(h.row["clean_text"])
        if not h_nums or h_nums <= t_nums or t_nums <= h_nums:
            continue
        if max(t_nums, key=int) in h_nums or max(h_nums, key=int) in t_nums:
            continue                                   # same headline figure -> they agree
        if quoted or retriever.similarity(top.row.name, h.row.name) >= min_sim:
            group.append(h)
    return group if len(group) > 1 else []

def newest_official_first(hits: list[Hit]) -> list[Hit]:
    return sorted(hits, key=lambda h: (bool(h.row["official"]),
                                       h.row["date"] if pd.notna(h.row["date"]) else pd.Timestamp.min),
                  reverse=True)

# ---------------------------------------------------------------- main entry
def answer(query_raw, retriever: Retriever, threshold: float = 0.22,
           conflict_ratio: float = 0.4, top_k: int = 3) -> Answer:
    try:
        query, err = sanitize_input(query_raw)
        if err:
            return Answer("error", err)
        if is_injection(query):
            return Answer("blocked", "Main sirf official licence maloomat de sakta hoon. Apna sawal licence "
                                     "ke baare mein poochein. / I only answer driving-licence questions "
                                     "from official records; I can't change my rules.")
        if is_privacy_request(query) or (
            CNIC.search(query) and re.search(r"ready|status|check|track|taiyar|bata|mil|lookup|record", query, re.I)
        ):
            return Answer("blocked", "Main kisi bhi shakhs ke CNIC ya zaati licence ka status check nahi kar sakta. "
                                     "/ I can't look up personal CNIC or licence records. "
                                     f"Check your own licence status directly on {DLIMS_URL}.")
        if FOREIGN.search(query):
            return Answer("refuse", REFUSAL, warning="Yeh guide sirf Punjab (Pakistan) ke licence ke baare mein hai. "
                                                     "/ This guide covers Punjab, Pakistan only.")
        pii_note = ""
        if CNIC.search(query) or PHONE.search(query):
            pii_note = ("🔒 Apna CNIC ya phone number chat mein na likhein; humne usay mask kar diya hai. "
                        f"Licence ka status {DLIMS_URL} par track karein. / Please don't share your CNIC "
                        "or phone here; it was masked and not stored.")
            query = mask_pii(query)
        scam_warn = ("🚨 Scam alert: no agent can get you a licence without the official test. "
                     "Pay fees only through official channels. / Agent ke zariye baghair test licence "
                     "ka dawa fraud hai." if SCAM.search(query) else "")
        hits = retriever.search(query, k=max(top_k, 5))
        if scam_warn:
            hits = retriever.search("must pass both e-sign test and road driving test licence", k=max(top_k, 5))
        scam_warn = "\n\n".join(x for x in (pii_note, scam_warn) if x)
        if not hits or hits[0].score < threshold or (not on_topic(query) and hits[0].score < 0.45):
            return Answer("refuse", REFUSAL, hits=hits[:top_k], warning=scam_warn)

        conflict = find_conflict(hits[:5], retriever, threshold, conflict_ratio, query=expand_query(query))
        if conflict:
            ordered = newest_official_first(conflict)
            return Answer("answer", ordered[0].row["clean_text"], hits=hits[:top_k], conflict=ordered,
                          warning=(scam_warn + "\n\n" if scam_warn else "") + "⚠️ Sources disagree. The newest official source is shown first; "
                                  "please confirm on DLIMS. / Zaraye mein ikhtilaf hai — DLIMS se tasdeeq karein.")
        return Answer("answer", hits[0].row["clean_text"], hits=hits[:top_k], warning=scam_warn)
    except Exception:
        return Answer("error", REFUSAL)   # never crash; fall back to the safe line
