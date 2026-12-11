"""License Sahulat - Streamlit chat app.  Run:  streamlit run app.py"""
import hmac
import html
import logging
import os
import re
from datetime import date
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from core import (DLIMS_URL, REQUIRED_COLS, Retriever, Answer, answer,
                  check_rate_limit, load_kb, mask_pii, upsert_kb_row)

load_dotenv()                                  # settings live in .env / Streamlit secrets, never in code

def get_setting(name: str, default: str = "") -> str:
    try:
        if name in st.secrets:
            return str(st.secrets[name])
    except Exception:
        pass
    return os.getenv(name, default)

THRESHOLD = float(get_setting("THRESHOLD", "0.22"))
RATE_MAX = int(get_setting("RATE_LIMIT_MAX", "15"))
RATE_WINDOW = int(get_setting("RATE_LIMIT_WINDOW", "60"))
BASE = Path(__file__).parent

(BASE / "logs").mkdir(exist_ok=True)           # only masked text ever reaches the log file
logging.basicConfig(filename=BASE / "logs" / "queries.log", level=logging.INFO,
                    format="%(asctime)s %(message)s", encoding="utf-8")

EXAMPLES = [
    ("🏍️ Fee", "What is the fee for a motorcycle licence?"),
    ("📄 Documents", "learner permit ke liye kya documents chahiye"),
    ("⚖️ Fines (اردو)", "لائسنس کے بغیر گاڑی چلانے پر کتنا جرمانہ ہے؟"),
    ("🛡️ Scam Check", "Agent keh raha hai bina test licence mil jayega, sach hai?"),
    ("⚠️ Conflict", "What is the minimum age for an HTV licence?"),
    ("📱 e-Licence", "Is the e-licence on my phone valid?"),
]

def kb_path() -> Path:
    """KB_PATH wins; otherwise use v2 when it has been dropped in, else v1."""
    configured = get_setting("KB_PATH", "")
    if configured:
        return BASE / configured
    v2 = BASE / "data" / "license_kb_v2.csv"
    return v2 if v2.exists() else BASE / "data" / "license_kb.csv"

@st.cache_resource(show_spinner="Loading search index and multilingual embeddings...")
def build(path: str, mtime: float):           # mtime in the key -> rebuilds when the file changes
    return Retriever(load_kb(path), mode="hybrid")

# ---------------------------------------------------------------- safe HTML helpers
# Every piece of KB or user text goes through esc(); links must be http(s). This is what
# makes unsafe_allow_html safe here: no data can ever become markup.
def esc(text) -> str:
    return html.escape(str(text), quote=True)

def safe_url(url) -> str:
    url = str(url).strip()
    return esc(url) if re.match(r"^https?://[^\s\"'<>]+$", url) else esc(DLIMS_URL)

def is_urdu(text) -> bool:
    return bool(re.search(r"[\u0600-\u06FF]", str(text)))

def para(text) -> str:
    cls = "txt ur" if is_urdu(text) else "txt"
    return f'<p class="{cls}" dir="auto">{esc(text)}</p>'

def source(row, score=None) -> str:
    badge = ('<span class="badge ok">✓ Official gov.pk</span>' if row["official"]
             else '<span class="badge news">News / Guide</span>')
    if score is not None:
        pct = max(0, min(100, int(round(score * 100))))
        sc = (f'<span class="score-wrap"><span class="score-bar"><span class="score-fill" '
              f'style="width:{pct}%"></span></span><span class="score">{score:.2f}</span></span>')
    else:
        sc = ""
    return (f'<div class="src">{badge}<a href="{safe_url(row["source_url"])}" target="_blank" '
            f'rel="noopener noreferrer">{esc(row["id"])}: {esc(row["title"])} ↗</a>'
            f'<span class="date">{esc(row["last_updated"])}</span>{sc}</div>')

def warn(text, kind="sign") -> str:
    return f'<div class="warn {kind}" dir="auto">{esc(text).replace(chr(10)*2, "<br><br>")}</div>'

def card_html(ans) -> str:
    if ans.kind in ("error", "blocked"):
        return warn(ans.message, "stop")
    out = warn(ans.warning, "sign") if ans.warning and not ans.conflict else ""
    if ans.kind == "refuse":
        return out + (f'<div class="card refuse"><div class="lbl">Not in Official Record</div>'
                      f'{para(ans.message)}'
                      f'<a class="dlims" href="{esc(DLIMS_URL)}" target="_blank" rel="noopener noreferrer">'
                      f'Verify on DLIMS Punjab ↗</a></div>')
    if ans.conflict:
        out += warn(ans.warning, "sign")
        for i, h in enumerate(ans.conflict):
            label = "✓ Newest Official Source" if i == 0 else "Other Source Reports"
            out += (f'<div class="card {"main" if i == 0 else "alt"}"><div class="lbl">{label}</div>'
                    f'{para(h.row["clean_text"])}{source(h.row, h.score)}</div>')
        return out
    return out + (f'<div class="card main"><div class="lbl">Verified Answer</div>'
                  f'{para(ans.message)}{source(ans.hits[0].row, ans.hits[0].score)}</div>')

def render(ans, expanded: bool = False):
    st.markdown(card_html(ans), unsafe_allow_html=True)
    if ans.hits:
        with st.expander(f"Top {len(ans.hits)} matching sources & scores", expanded=expanded):
            st.markdown("".join(source(h.row, h.score) for h in ans.hits), unsafe_allow_html=True)

# ---------------------------------------------------------------- page
st.set_page_config(page_title="License Sahulat", page_icon="🪪", layout="centered")
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;600;700&family=Noto+Nastaliq+Urdu:wght@400;600&display=swap');
:root {
  --ink:#102218; --muted:#52615a; --paper:#f6f8f6; --card:#ffffff; --line:#dce4de;
  --plate:#c8102e; --brand:#166534; --brand-dark:#0f4424; --brand-soft:#e8f5ec;
  --sign:#eab308; --signbg:#fef9e3; --ok:#15803d; --okbg:#e6f6ec; --stop:#991b1b; --stopbg:#fef2f2;
}
html, body, [class*="st-"], .stMarkdown, button, input, textarea {
  font-family:'Plus Jakarta Sans','Noto Nastaliq Urdu',system-ui,sans-serif;
}
.stApp { background:var(--paper); color:var(--ink); }
.block-container { padding-top:1.25rem; padding-bottom:2rem; max-width:740px; }

/* Hero banner */
.hero-box {
  background:linear-gradient(135deg, var(--brand-dark) 0%, var(--brand) 100%);
  color:#fff; border-radius:16px; padding:1.1rem 1.25rem; margin-bottom:.75rem;
  box-shadow:0 8px 24px rgba(15,68,36,.14); border:1px solid rgba(255,255,255,.12);
}
.hero { display:flex; gap:.95rem; align-items:center; }
.plate {
  flex:none; width:58px; height:58px; background:#fff; border:3px solid #111827; border-radius:10px;
  display:grid; place-items:center; color:var(--plate); font-weight:800; font-size:38px; line-height:1;
  box-shadow:0 3px 10px rgba(0,0,0,.22);
}
.hero h1 { font-size:1.65rem; margin:0; color:#fff; font-weight:700; letter-spacing:-.02em; }
.hero p { margin:.18rem 0 0; color:#dcfce7; font-size:.94rem; }
.trust-strip {
  display:flex; flex-wrap:wrap; gap:.4rem .55rem; margin-top:.85rem; padding-top:.7rem;
  border-top:1px solid rgba(255,255,255,.16); font-size:.79rem; color:#ecfdf5;
}
.pill {
  background:rgba(255,255,255,.14); border:1px solid rgba(255,255,255,.18);
  padding:.18rem .6rem; border-radius:999px; font-weight:600;
}
.pill a { color:#fff !important; text-decoration:none; }
.pill a:hover { text-decoration:underline; }

/* Answer & warning cards */
.card {
  background:var(--card); border:1px solid var(--line); border-left:5px solid var(--ink);
  border-radius:6px 12px 12px 6px; padding:.95rem 1.05rem; margin:.45rem 0;
  box-shadow:0 2px 8px rgba(16,34,24,.04);
}
.card.main { border-left-color:var(--ok); }
.card.alt { border-left-color:#94a3b8; background:#f8faf9; }
.card.refuse { border-left-color:var(--sign); }
.lbl {
  font-weight:700; font-size:.76rem; text-transform:uppercase; letter-spacing:.04em;
  color:var(--muted); margin-bottom:.35rem;
}
.txt { font-size:1.03rem; line-height:1.62; margin:0 0 .65rem; color:var(--ink); }
.txt.ur { font-size:1.15rem; line-height:2.3; text-align:right; }
.src {
  display:flex; flex-wrap:wrap; gap:.35rem .55rem; align-items:center; font-size:.83rem;
  color:var(--muted); padding:.45rem 0 .1rem; border-top:1px dashed var(--line);
}
.src a { color:var(--brand-dark); font-weight:700; text-decoration:none; }
.src a:hover { text-decoration:underline; }
.badge { border-radius:999px; padding:.12rem .55rem; font-weight:700; font-size:.74rem; }
.badge.ok { background:var(--okbg); color:var(--ok); }
.badge.news { background:#edf2ef; color:var(--muted); }
.date { font-size:.78rem; color:#6b7c73; }
.score-wrap { margin-left:auto; display:inline-flex; align-items:center; gap:.4rem; }
.score-bar { width:52px; height:6px; background:#e2e8f0; border-radius:999px; overflow:hidden; display:inline-block; }
.score-fill { height:100%; background:var(--ok); border-radius:999px; display:block; }
.score { font-variant-numeric:tabular-nums; font-weight:700; color:var(--ink); font-size:.8rem; }

.warn { border-radius:10px; padding:.75rem .95rem; margin:.45rem 0; font-size:.94rem; line-height:1.55; }
.warn.sign { background:var(--signbg); border:1.5px solid var(--sign); color:#713f12; }
.warn.stop { background:var(--stopbg); border:1.5px solid #dc2626; color:var(--stop); font-weight:600; }
.warn.stop::before { content:"✋ "; }
a.dlims {
  display:inline-block; background:var(--brand); color:#fff !important; padding:.45rem .95rem;
  border-radius:8px; font-weight:700; font-size:.88rem; text-decoration:none; margin-top:.15rem;
}
a.dlims:hover { background:var(--brand-dark); }

/* Chat & buttons */
[data-testid="stChatMessage"] {
  background:transparent; padding:.35rem 0;
}
div[data-testid="stButton"] button {
  width:100%; text-align:left; justify-content:flex-start; border:1px solid var(--line);
  background:var(--card); color:var(--ink); border-radius:10px; min-height:3.3rem;
  padding:.55rem .85rem; box-shadow:0 1px 3px rgba(0,0,0,.03); transition:all .15s ease;
}
div[data-testid="stButton"] button:hover {
  border-color:var(--brand); background:var(--brand-soft); transform:translateY(-1px);
}
a:focus-visible, button:focus-visible { outline:3px solid var(--sign) !important; outline-offset:2px; }
@media (max-width:520px) {
  .block-container { padding-top:.75rem; }
  .hero h1 { font-size:1.38rem; }
  .plate { width:48px; height:48px; font-size:32px; }
  .score-wrap { margin-left:0; }
}
</style>
<div class="hero-box">
  <div class="hero">
    <div class="plate" aria-hidden="true">L</div>
    <div>
      <h1>License Sahulat</h1>
      <p>Punjab Driving Licence Guide · English, اردو &amp; Roman Urdu</p>
    </div>
  </div>
  <div class="trust-strip">
    <span class="pill">📚 Source-backed only (no guessing)</span>
    <span class="pill">🔀 Hybrid BM25 + Multilingual Search</span>
    <span class="pill"><a href="https://dlims.punjab.gov.pk" target="_blank" rel="noopener noreferrer">🌐 DLIMS Punjab ↗</a></span>
  </div>
</div>
""", unsafe_allow_html=True)

path = kb_path()
try:
    retriever = build(str(path), path.stat().st_mtime)
except Exception:
    st.error(f"Could not load the knowledge base ({path.name}). Check that the file exists and has the "
             f"columns id, title, text, source_url, last_updated, language.")
    st.stop()

with st.sidebar:
    page = st.radio("Mode", ["Chat", "Admin (KB Editor)"], horizontal=True)
    st.markdown(f"**Knowledge base:** `{path.name}`  \n{len(retriever.df)} passages · Hybrid (BM25 + MiniLM)")
    st.caption(f"Threshold: {THRESHOLD:.2f} · Limit: {RATE_MAX} / {RATE_WINDOW}s")
    col1, col2 = st.columns(2)
    if col1.button("🔄 Reload", use_container_width=True):
        st.cache_resource.clear()
        st.rerun()
    if col2.button("🗑️ Clear", use_container_width=True):
        st.session_state.chat = []
        st.rerun()

if "chat" not in st.session_state:
    st.session_state.chat = []
if "req_times" not in st.session_state:
    st.session_state.req_times = []
if "admin_authed" not in st.session_state:
    st.session_state.admin_authed = False

def ask(q):
    shown = mask_pii(q)
    allowed, st.session_state.req_times, retry = check_rate_limit(
        st.session_state.req_times, max_requests=RATE_MAX, window_seconds=RATE_WINDOW
    )
    if not allowed:
        ans = Answer("error", f"Too many requests. Please wait {retry}s before trying again. / "
                              f"Bohat zyada sawalat aik saath bheje gaye; {retry} second intezar karein.")
        logging.info("rate_limited q=%r retry=%s", shown, retry)
    else:
        ans = answer(q, retriever, threshold=THRESHOLD)
        logging.info("q=%r kind=%s top=%s", shown, ans.kind, ans.hits[0].row["id"] if ans.hits else "-")
    st.session_state.chat += [("user", shown), ("assistant", ans)]

def render_admin():
    st.subheader("Admin · Knowledge Base Editor")
    admin_pw = get_setting("ADMIN_PASSWORD", "")
    if not admin_pw:
        st.warning("Admin page is disabled. Set `ADMIN_PASSWORD` in `.streamlit/secrets.toml` or `.env`.")
        return
    if not st.session_state.admin_authed:
        with st.form("admin_login"):
            pw = st.text_input("Admin password", type="password")
            if st.form_submit_button("Unlock Admin"):
                if hmac.compare_digest(pw, admin_pw):
                    st.session_state.admin_authed = True
                    st.rerun()
                else:
                    st.error("Incorrect password.")
        return

    col_a, col_b = st.columns([3, 1])
    col_a.success("Admin unlocked")
    if col_b.button("Log out"):
        st.session_state.admin_authed = False
        st.rerun()

    df = retriever.df
    ids = ["<New passage>"] + df["id"].tolist()
    choice = st.selectbox("Select passage to edit or add a new one", ids)
    existing = df[df["id"] == choice].iloc[0].to_dict() if choice != "<New passage>" else {}

    with st.form("kb_upsert"):
        row_id = st.text_input("ID", value=existing.get("id", f"L{len(df) + 1:02d}"),
                               disabled=(choice != "<New passage>"))
        title = st.text_input("Title", value=existing.get("title", ""))
        text = st.text_area("Passage text", value=existing.get("text", ""), height=130)
        source_url = st.text_input("Source URL (must start with https:// or http://)",
                                   value=existing.get("source_url", DLIMS_URL))
        last_updated = st.text_input("Last updated (YYYY-MM-DD)",
                                     value=existing.get("last_updated", date.today().isoformat()))
        lang_opts = ["en", "roman_ur", "ur"]
        cur_lang = existing.get("language", "en")
        language = st.selectbox("Language", lang_opts,
                                index=lang_opts.index(cur_lang) if cur_lang in lang_opts else 0)
        if st.form_submit_button("Save passage"):
            try:
                upsert_kb_row(str(path), {
                    "id": existing.get("id", row_id),
                    "title": title,
                    "text": text,
                    "source_url": source_url,
                    "last_updated": last_updated,
                    "language": language,
                })
                st.cache_resource.clear()
                st.success(f"Saved `{existing.get('id', row_id)}` and rebuilt search index.")
                st.rerun()
            except Exception as exc:
                st.error(f"Could not save row: {exc}")

    st.markdown("**Knowledge Base Overview**")
    m1, m2, m3 = st.columns(3)
    m1.metric("Total Passages", len(df))
    m2.metric("Official gov.pk", int(df["official"].sum()))
    m3.metric("Blocked Unsafe", int(df["unsafe"].sum()))
    st.dataframe(df[REQUIRED_COLS + ["official", "unsafe"]], use_container_width=True, height=280)

if page == "Admin (KB Editor)":
    render_admin()
else:
    if not st.session_state.chat:                  # empty state: tappable starter questions
        st.markdown("**Try asking a question**")
        cols = st.columns(2)
        for i, (tag, ex) in enumerate(EXAMPLES):
            if cols[i % 2].button(f"{tag} — {ex}", key=f"ex{i}"):
                ask(ex)
                st.rerun()

    last_idx = len(st.session_state.chat) - 1
    for idx, (role, content) in enumerate(st.session_state.chat):
        with st.chat_message(role, avatar="🧑" if role == "user" else "🪪"):
            if role == "user":
                st.markdown(para(content), unsafe_allow_html=True)
            else:
                render(content, expanded=(idx == last_idx))

    if q := st.chat_input("Apna sawal likhein, e.g. bike licence ki fee kitni hai?", max_chars=500):
        ask(q)
        st.rerun()
