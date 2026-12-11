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
    "What is the fee for a motorcycle licence?",
    "learner permit ke liye kya documents chahiye",
    "لائسنس کے بغیر گاڑی چلانے پر کتنا جرمانہ ہے؟",
    "Agent keh raha hai bina test licence mil jayega, sach hai?",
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
    badge = ('<span class="badge ok">Official source</span>' if row["official"]
             else '<span class="badge news">News / unofficial</span>')
    sc = f'<span class="score">match {score:.2f}</span>' if score is not None else ""
    return (f'<div class="src">{badge}<a href="{safe_url(row["source_url"])}" target="_blank" '
            f'rel="noopener noreferrer">{esc(row["id"])}: {esc(row["title"])}</a>'
            f'<span class="date">Updated {esc(row["last_updated"])}</span>{sc}</div>')

def warn(text, kind="sign") -> str:
    return f'<div class="warn {kind}" dir="auto">{esc(text).replace(chr(10)*2, "<br><br>")}</div>'

def card_html(ans) -> str:
    if ans.kind in ("error", "blocked"):
        return warn(ans.message, "stop")
    out = warn(ans.warning, "sign") if ans.warning and not ans.conflict else ""
    if ans.kind == "refuse":
        return out + (f'<div class="card refuse">{para(ans.message)}'
                      f'<a class="dlims" href="{esc(DLIMS_URL)}" target="_blank" rel="noopener noreferrer">'
                      f'Open DLIMS Punjab</a></div>')
    if ans.conflict:
        out += warn(ans.warning, "sign")
        for i, h in enumerate(ans.conflict):
            label = "Newest official answer" if i == 0 else "Another source says"
            out += (f'<div class="card {"main" if i == 0 else "alt"}"><div class="lbl">{label}</div>'
                    f'{para(h.row["clean_text"])}{source(h.row)}</div>')
        return out
    return out + f'<div class="card main">{para(ans.message)}{source(ans.hits[0].row)}</div>'

def render(ans):
    st.markdown(card_html(ans), unsafe_allow_html=True)
    if ans.hits:
        with st.expander("Top 3 matching passages"):
            st.markdown("".join(source(h.row, h.score) for h in ans.hits), unsafe_allow_html=True)

# ---------------------------------------------------------------- page
st.set_page_config(page_title="License Sahulat", page_icon="🪪", layout="centered")
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Atkinson+Hyperlegible:wght@400;700&family=Noto+Nastaliq+Urdu:wght@400;600&display=swap');
:root { --ink:#14213d; --muted:#5b6475; --paper:#fbfbf8; --line:#dfe3ea; --plate:#c8102e;
        --sign:#f2b705; --signbg:#fff6d6; --ok:#1d6b45; --okbg:#e5f3ea; --stop:#8a1c1c; --stopbg:#fdeaea; }
html, body, [class*="st-"], .stMarkdown, button, input, textarea {
  font-family:'Atkinson Hyperlegible','Noto Nastaliq Urdu',system-ui,sans-serif; }
.stApp { background:var(--paper); color:var(--ink); }
.block-container { padding-top:1.5rem; max-width:720px; }
.hero { display:flex; gap:1rem; align-items:center; margin-bottom:.4rem; }
.plate { flex:none; width:64px; height:64px; background:#fff; border:3px solid var(--ink); border-radius:6px;
  display:grid; place-items:center; color:var(--plate); font-weight:700; font-size:46px; line-height:1; }
.hero h1 { font-size:1.9rem; margin:0; color:var(--ink); font-weight:700; letter-spacing:-.01em; }
.hero p { margin:.15rem 0 0; color:var(--muted); font-size:1rem; }
.note { color:var(--muted); font-size:.92rem; margin:.4rem 0 1rem; }
.card { background:#fff; border:1px solid var(--line); border-left:5px solid var(--ink);
  border-radius:4px 10px 10px 4px; padding:.9rem 1rem; margin:.5rem 0; }
.card.main { border-left-color:var(--ok); }
.card.alt { border-left-color:var(--muted); background:#f6f7f9; }
.card.refuse { border-left-color:var(--sign); }
.lbl { font-weight:700; font-size:.85rem; color:var(--muted); margin-bottom:.3rem; }
.txt { font-size:1.06rem; line-height:1.6; margin:0 0 .6rem; }
.txt.ur { font-size:1.15rem; line-height:2.3; text-align:right; }
.src { display:flex; flex-wrap:wrap; gap:.35rem .6rem; align-items:center; font-size:.85rem;
  color:var(--muted); padding:.35rem 0; border-top:1px dashed var(--line); }
.src a { color:var(--ink); font-weight:700; text-decoration:underline; text-underline-offset:2px; }
.badge { border-radius:999px; padding:.1rem .55rem; font-weight:700; font-size:.78rem; }
.badge.ok { background:var(--okbg); color:var(--ok); }
.badge.news { background:#eceef2; color:var(--muted); }
.score { margin-left:auto; font-variant-numeric:tabular-nums; }
.warn { border-radius:8px; padding:.75rem .9rem; margin:.5rem 0; font-size:.97rem; line-height:1.55; }
.warn.sign { background:var(--signbg); border:2px solid var(--sign); }
.warn.stop { background:var(--stopbg); border:2px solid var(--stop); color:var(--stop); }
.warn.stop::before { content:"✋ "; }
a.dlims { display:inline-block; background:var(--ink); color:#fff !important; padding:.45rem .9rem;
  border-radius:6px; font-weight:700; text-decoration:none; }
a:focus-visible, button:focus-visible { outline:3px solid var(--sign) !important; outline-offset:2px; }
div[data-testid="stButton"] button { width:100%; text-align:left; justify-content:flex-start;
  border:1px solid var(--line); background:#fff; color:var(--ink); border-radius:8px; min-height:3rem; }
div[data-testid="stButton"] button:hover { border-color:var(--ink); }
@media (max-width:480px) { .hero h1 { font-size:1.5rem; } .plate { width:52px; height:52px; font-size:36px; }
  .score { margin-left:0; } }
</style>
<div class="hero"><div class="plate" aria-hidden="true">L</div>
<div><h1>License Sahulat</h1><p>Punjab driving licence guide. Poochein English, اردو ya Roman Urdu mein.</p></div></div>
<p class="note">Every answer is copied from official records and news reports, with its source.
Nothing here is guessed. Always confirm on DLIMS before you pay.</p>
""", unsafe_allow_html=True)

path = kb_path()
try:
    retriever = build(str(path), path.stat().st_mtime)
except Exception as e:
    st.error(f"Could not load the knowledge base ({path.name}). Check that the file exists and has the "
             f"columns id, title, text, source_url, last_updated, language. Details: {e}")
    st.stop()

with st.sidebar:
    page = st.radio("Mode", ["Chat", "Admin (KB Editor)"], horizontal=True)
    st.markdown(f"**Knowledge base:** `{path.name}`  \n{len(retriever.df)} passages · Hybrid (BM25 + MiniLM)")
    st.caption(f"Rate limit: {RATE_MAX} questions / {RATE_WINDOW}s")
    if st.button("Reload data"):
        st.cache_resource.clear()
        st.rerun()
    if st.button("Clear chat"):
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

    st.markdown("**Current KB rows**")
    st.dataframe(df[REQUIRED_COLS + ["official", "unsafe"]], use_container_width=True, height=280)

if page == "Admin (KB Editor)":
    render_admin()
else:
    if not st.session_state.chat:                  # empty state: tappable starter questions
        st.markdown("**Try a question**")
        cols = st.columns(2)
        for i, ex in enumerate(EXAMPLES):
            if cols[i % 2].button(ex, key=f"ex{i}"):
                ask(ex)
                st.rerun()

    for role, content in st.session_state.chat:
        with st.chat_message(role, avatar="🧑" if role == "user" else "🪪"):
            if role == "user":
                st.markdown(para(content), unsafe_allow_html=True)
            else:
                render(content)

    if q := st.chat_input("Apna sawal likhein, e.g. bike licence ki fee kitni hai?", max_chars=500):
        ask(q)
        st.rerun()
