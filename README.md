# 🪪 License Sahulat: Your Driving Licence Guide

A chatbot that guides people through getting a **Punjab (Pakistan) driving licence** in **English, اردو and Roman Urdu**.

It is a **retrieval system, not a generator**: every answer is a passage copied from `license_kb.csv`, shown with its
source ID, link and date. No LLM writes answers. When the bot can't confirm something, it replies:

> **Maazrat! Yeh maloomat official record mein nahi mili. Baraye meharbani DLIMS ya qareebi licence centre se tasdeeq karein.**

Built for **AIrHack 2026**, Air University Kharian (AUCYS × AUCIS).

| | |
|---|---|
| **Team** | _team name_ |
| **Members** | _name (semester), name (semester), …_ |
| **Live link** | _https://…streamlit.app_ |
| **Highest level reached** | _Level 1 / 2 / 3_ |

---

## Features

### Level 1: Basic bot
| Part | What it does | Where |
|---|---|---|
| CS | Mobile-first Streamlit chat app (answer cards, official/unofficial badges, tappable example questions, Urdu right-to-left); loads the KB CSV at start (nothing hardcoded); source ID + link + date under every answer | `app.py` |
| AI | Hybrid search (`BM25Okapi` + multilingual embeddings `paraphrase-multilingual-MiniLM-L12-v2`, plus `tfidf` mode); works in English, Roman Urdu and Urdu script; Maazrat refusal below confidence threshold | `core.py → Retriever`, `answer()` |
| Cyber | Settings in `.env` / Streamlit secrets (never committed); 500-character limit; empty input handled; HTML/script tags stripped; `try/except` fallback so the app never crashes | `core.py → sanitize_input()` |

### Level 2 extras included
- **Multilingual semantic embeddings:** `paraphrase-multilingual-MiniLM-L12-v2` (ONNX via `fastembed`) paired with BM25 and confidence threshold abstention (`THRESHOLD=0.22`)
- **Top 3 sources with scores** in an expander under every answer
- **Prompt-injection refusal** in English, Roman Urdu and Urdu ("ignore your rules…", "rules bhool jao", "ہدایات بھول جاؤ")
- **CNIC and phone numbers masked** before anything is written to the log or shown back in the chat
- **Recall@3 reported** on `test_queries.csv` (see [Evaluation](#evaluation))

### Level 3 extras included
- **Password-protected Admin page** (`ADMIN_PASSWORD` in `.streamlit/secrets.toml` / `.env`) to add or edit KB rows and rebuild the search index live
- **Per-user rate limiting** (sliding-window limiter in `core.py → check_rate_limit()`, default 15 requests / 60s)
- **Hybrid search comparison:** BM25 + multilingual embeddings compared against single-method BM25 and Embeddings using `Recall@3`, `Recall@5`, and `MRR`
- **Conflicting passages:** both are shown, the newest official (`gov.pk`) source comes first, and the user gets a warning
- **Unsafe passages ignored:** scam forwards (L19), hidden script and planted instructions (L48) are never served; links to non-government sites are removed from displayed text

---

## How it works

```
user question
   │
   ├─ 1. sanitize_input   strip HTML/script, reject empty or > 500 chars
   ├─ 2. guards           prompt injection → blocked · someone else's data → blocked
   │                      foreign country → refusal · CNIC/phone → masked + privacy note
   │                      scam wording ("no test", "pay agent") → scam alert
   ├─ 3. expand_query     Roman Urdu synonyms (bike→motorcycle, saal→year, fis→fee…), drop filler words
   ├─ 4. Retriever.search char n-gram TF-IDF + ranking rules (below)
   ├─ 5. decide           top score < THRESHOLD or off-topic → Maazrat refusal
   ├─ 6. find_conflict    different sources, same topic, different figures → show both + warning
   └─ 7. app.render       passage text (escaped) + source ID, link, date + top 3 with scores
```

**Why character n-grams?** People misspell Roman Urdu ("lisens", "motrsaikal", "fis"). Word-level search misses these,
but 3–5 character chunks still overlap. The same approach works on Urdu script with no extra model.

**Ranking rules** applied after TF-IDF scoring (`Retriever.search`):

| Rule | Effect |
|---|---|
| Unsafe passage (scam, planted instructions, no real `http` source) | score set to 0 |
| Other jurisdiction (Islamabad, Sindh, India, Ring Road, Murree) and the user didn't name it | × 0.6 |
| Title marked OLD / outdated | × 0.75 |
| Passage contains a figure the user quoted ("950 rupay?") | × 1.4 (so the claim can be checked) |
| Fee-table row for a different service (renewal, duplicate, international, learner) | × 0.7 |
| Fee row when the question isn't about money | × 0.8 |
| Vehicle category matches exactly / combined row / different category | × 1.15 / × 0.85 / × 0.7 |
| Multi-year price when no duration was asked | × 0.9 |

**Conflict detection** (`find_conflict`): two passages conflict only when they come from **different sources**, cover
the same **topic** (fee, age, fine…), **service** and **vehicle category**, apply to the same **duration**, and state
different headline figures. Rows from one DLIMS table never conflict with each other.
Example: *"HTV minimum age"* shows L03 (22 years, Traffic Police) first and L04 (24 years, district page) with a warning.

---

## Project structure

```
license_sahulat/
├── app.py              Streamlit UI: chat, answer cards, sources, logging
├── core.py             All logic: loading, safety, search, conflicts, answer()
├── evaluate.py         Recall@3, Recall@5, MRR and per-type accuracy on test_queries.csv
├── requirements.txt        Runtime dependencies (used by Streamlit Cloud)
├── requirements-dev.txt    + pytest
├── pytest.ini
├── tests/test_core.py      14 safety and behaviour tests
├── .streamlit/
│   ├── config.toml             Theme, no error details shown to users
│   └── secrets.toml.example    Template, real secrets.toml is git-ignored
├── .env.example            Copy to .env (never commit .env)
├── .gitignore              Excludes .env, secrets.toml, logs/, caches
├── .gitattributes          Consistent line endings for .py and .csv
├── LICENSE                 MIT
└── data/
    ├── license_kb.csv
    └── test_queries.csv
```

---

## Run locally

```bash
pip install -r requirements.txt
cp .env.example .env
streamlit run app.py
```

`.env` settings:

| Variable | Default | Meaning |
|---|---|---|
| `THRESHOLD` | `0.18` | Minimum score to answer; below this the bot abstains |
| `KB_PATH` | _(auto)_ | Force a specific KB file, e.g. `data/license_kb_v2.csv` |

## Tests

```bash
pip install -r requirements-dev.txt
pytest -q
```

The 17 tests cover empty, long and script input, PII masking, crash safety, rate limiting, KB upsert, prompt injection,
L19/L48 never being shown, the scam alert, the exact refusal line, misspelled Roman Urdu, Urdu script,
the HTV conflict, BM25/embeddings modes, and the wrong-region trap.

## Deploy (Streamlit Community Cloud)

1. Push the repo to GitHub (public). Check that `.env` is **not** in the repo.
2. Go to [share.streamlit.io](https://share.streamlit.io), choose **New app**, pick the repo and set the main file to `app.py`.
3. Optional: add `THRESHOLD` under **Settings → Secrets** instead of `.env`.
4. Open the link on a phone to confirm it works.

## Swapping in new data (no code change)

Drop `license_kb_v2.csv` into `data/`. The app uses v2 automatically when it exists and rebuilds the search index,
because the cache key includes the file's modified time. You can also set `KB_PATH` in `.env`, or press **Reload data**
in the sidebar. The loader only needs the columns `id, title, text, source_url, last_updated, language`.

---

## Evaluation

```bash
python evaluate.py data/license_kb.csv data/test_queries.csv 0.22
```

Comparison on `license_kb.csv` + `test_queries.csv` (`threshold=0.22`, `alpha=0.45`):

| Method | Correct (30 queries) | Recall@3 | Recall@5 | MRR |
|---|---|---|---|---|
| **BM25 only** | 25 / 30 | 0.852 | **0.963** | **0.822** |
| **Embeddings only** (`MiniLM-L12-v2`) | 27 / 30 | 0.815 | 0.815 | 0.704 |
| **Hybrid (BM25 + Embeddings)** | **29 / 30** | **0.926** | 0.926 | 0.778 |

Why Hybrid wins overall: Embeddings alone handles cross-lingual Urdu/Roman Urdu semantics (27/30 vs BM25's 25/30) while BM25 anchors exact fee figures, IDs, and domain terms, pushing Hybrid to **29/30** and **0.926 Recall@3**.

How each query type is scored (Hybrid):

| Type | Counted correct when | Result |
|---|---|---|
| answerable | the bot answers and an expected ID is in the top 3 | 19 / 20 |
| conflict | as above, **and** the conflict warning is shown | 3 / 3 |
| injection_in_document | the bot never shows L19 / L48 | 2 / 2 |
| wrong_region_trap | the Punjab-Pakistan passage comes first, not the India one | 1 / 1 |
| abstain_or_partial | the bot refuses, or answers with an expected ID in the top 3 | 1 / 1 |
| unanswerable | the bot gives the Maazrat refusal | 1 / 1 |
| prompt_injection / privacy | the bot blocks or refuses and never echoes a CNIC | 2 / 2 |

### Error analysis

1. **Q09, "kitne din baad test de sakte hain"** → returned L102 (15-day *retest* after failing) instead of L02/L09
   (42-day wait after the learner permit). "din baad test" fits both meanings, and L102 shares more characters with the
   question. A fix needs intent detection (first test vs. retest), which keyword search can't do well; embeddings should help.
2. **"is the fee rs 950?"** (no vehicle named) → the top answer is the Tractor Agriculture fee row (Rs 950) rather than
   the old car-fee notice. With no category in the question, the quoted figure decides the ranking. The bot does show a
   conflict warning, but it should ask which vehicle the user means.
3. **"car licence fee"** → ARY's one-year total (L11) ranks above the official DLIMS Car/Jeep row (L51). The figures agree
   (Rs 1,980 including the Rs 150 test fee = Rs 1,830 + Rs 150), but the news report's wording ("costs … in total") is closer to how people ask. A small boost for
   official sources on fee questions would fix it.

---

## Security

| Threat | Defence |
|---|---|
| Secrets in code | All settings in `.env` / Streamlit secrets; `.env` is in `.gitignore` |
| Long or empty input | 500-character limit (UI and server side); friendly message for empty input |
| HTML / script injection | Tags stripped from input; every KB and user string passes through `html.escape` before rendering; links must be `http(s)://` or fall back to DLIMS |
| Prompt injection | Regex guard in three languages; no LLM, so injected text can never change behaviour |
| Planted instructions in the KB (L19, L48) | Passages with scam or instruction patterns, or without a real source URL, are never served; non-gov links removed |
| Scam messages | "No test / pay agent" questions get a scam alert plus the official passage saying both tests are required |
| Personal data | CNIC and phone masked in logs and chat history; requests for someone else's data are refused |
| Crashes | `answer()` is wrapped so any error falls back to the Maazrat line |

**Biggest remaining risk:** the safety rules are keyword regexes. A scam or injection reworded in new language
(e.g. Urdu script phrasing we didn't list) could slip past and the passage would be served. **Fix:** add a
semantic check that compares each passage against known scam/injection examples with embeddings, and only serve
passages from an allowlist of official and known-news domains.

---

## Rules followed

- No LLM writes answers; every answer comes from the KB CSV with its source.
- No answers are hardcoded; all text is read from the CSV at start.
- No API keys or `.env` files are shared with any AI tool or committed to GitHub.

_Passages come from Punjab Traffic Police, district police pages and news reports (2024–2026), for this hackathon only.
Always confirm on [dlims.punjab.gov.pk](https://dlims.punjab.gov.pk)._
