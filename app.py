import hashlib
import re
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sentence_transformers import SentenceTransformer

st.set_page_config(
    page_title="NNN Variable Finder",
    page_icon="🔎",
    layout="wide"
)

LOGO_FILE = Path(__file__).parent / "assets" / "nnn_logo.webp"
if LOGO_FILE.exists():
    logo_col, _ = st.columns([1, 3])
    with logo_col:
        st.image(str(LOGO_FILE), width=300)

st.title("NNN Variable Finder")
st.caption(
    "Search the NNN research codebook for relevant variables. This tool searches codebook metadata only. "
    "It is not connected to the NNN database."
)

DATA_DIR = Path(__file__).parent / "data"
DATA_FILE = DATA_DIR / "Research_Variable_Finder_Master_Catalog.xlsx"
INDEX_FILE = DATA_DIR / "semantic_search_index.npz"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

SEARCHABLE_COLS = ["DESCRIPTION", "DATABASE_VARIABLE_NAME"]

DISPLAY_COLS = [
    "DATABASE_VARIABLE_NAME", "DESCRIPTION", "FORM_NAME",
    "SCORE_TYPE", "TYPE", "CODE_RANGE", "NOTES", "UID",
]


SCORE_TYPE_OPTIONS = [
    "Raw score",
    "Scaled score",
    "Standard score",
    "T score",
    "Z score",
    "Percentile",
    "Not specified",
]



@st.cache_data(show_spinner=False)
def load_catalog(path, catalog_fingerprint):
    """Load the master catalog and use its SCORE_TYPE column as the source of truth."""
    frame = pd.read_excel(path, sheet_name="MASTER_CATALOG", dtype=str).fillna("")

    required_columns = ["DESCRIPTION", "DATABASE_VARIABLE_NAME", "FORM_NAME", "SCORE_TYPE"]
    missing = [column for column in required_columns if column not in frame.columns]
    if missing:
        raise ValueError(
            "The master catalog is missing required column(s): "
            + ", ".join(missing)
            + ". Please use the updated master catalog workbook."
        )

    frame["SCORE_TYPE"] = frame["SCORE_TYPE"].where(
        frame["SCORE_TYPE"].isin(SCORE_TYPE_OPTIONS),
        "Not specified"
    )
    return frame


@st.cache_resource
def load_embedding_model():
    return SentenceTransformer(MODEL_NAME)


def make_search_text(frame):
    # AI semantic search uses only DESCRIPTION and DATABASE_VARIABLE_NAME.
    return (
        frame[["DESCRIPTION", "DATABASE_VARIABLE_NAME"]]
        .fillna("")
        .astype(str)
        .agg(" | ".join, axis=1)
        .tolist()
    )


def corpus_fingerprint(corpus):
    digest = hashlib.sha256()
    digest.update(MODEL_NAME.encode("utf-8"))
    for item in corpus:
        digest.update(item.encode("utf-8", errors="ignore"))
        digest.update(b"\n")
    return digest.hexdigest()


@st.cache_data(show_spinner=False)
def get_embeddings(corpus, index_path):
    fingerprint = corpus_fingerprint(corpus)
    index_path = Path(index_path)

    if index_path.exists():
        try:
            saved = np.load(index_path, allow_pickle=False)
            if str(saved["fingerprint"].item()) == fingerprint:
                embeddings = saved["embeddings"]
                if len(embeddings) == len(corpus):
                    return embeddings
        except Exception:
            pass

    model = load_embedding_model()
    embeddings = model.encode(
        list(corpus),
        batch_size=64,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=True,
    ).astype("float32")

    index_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        index_path,
        fingerprint=np.array(fingerprint),
        embeddings=embeddings,
    )
    return embeddings


if not DATA_FILE.exists():
    st.error(
        "I couldn't find the Excel catalog. Please place "
        "'Research_Variable_Finder_Master_Catalog.xlsx' inside the 'data' folder "
        "next to this app.py file."
    )
    st.stop()

catalog_fingerprint = hashlib.sha256(DATA_FILE.read_bytes()).hexdigest()
df = load_catalog(str(DATA_FILE), catalog_fingerprint)

with st.sidebar:
    st.header("Filters")
    form_values = sorted(v for v in df["FORM_NAME"].unique() if v)
    selected_forms = st.multiselect("Form / assessment", form_values)


    selected_score_types = st.multiselect(
        "Score type",
        SCORE_TYPE_OPTIONS,
        help=(
            "Select one or more score types from the SCORE_TYPE column in the master catalog."
        ),
    )



st.subheader("Search the codebook")
query = st.text_input(
    "Enter a variable name, phrase, assessment, or concept",
    placeholder="Example: delayed memory, Spanish language, depression, BDI..."
)

search_mode = st.radio(
    "Search method",
    ["Keyword search", "AI semantic search", "AI semantic + keyword search"],
    horizontal=False,
)

filtered = df.copy()
if selected_forms:
    filtered = filtered[filtered["FORM_NAME"].isin(selected_forms)]
if selected_score_types:
    filtered = filtered[filtered["SCORE_TYPE"].isin(selected_score_types)]

results = filtered.copy()

if query.strip():
    q = query.strip().lower()
    # Keyword search uses only DESCRIPTION and DATABASE_VARIABLE_NAME.
    search_text = (
        filtered[["DESCRIPTION", "DATABASE_VARIABLE_NAME"]]
        .fillna("")
        .astype(str)
        .agg(" ".join, axis=1)
        .str.lower()
    )
    words = [word for word in q.split() if word]

    if words:
        word_hits = pd.DataFrame(
            {word: search_text.str.contains(word, regex=False) for word in words},
            index=filtered.index,
        )
        keyword_score = word_hits.sum(axis=1).astype(float) / len(words)
        all_words_match = word_hits.all(axis=1)
        exact_phrase_match = search_text.str.contains(q, regex=False)
    else:
        keyword_score = pd.Series(0.0, index=filtered.index)
        all_words_match = pd.Series(False, index=filtered.index)
        exact_phrase_match = pd.Series(False, index=filtered.index)

    if search_mode == "Keyword search":
        results = filtered[all_words_match].copy()
        results["_keyword_score"] = keyword_score.loc[results.index]
        results = results.sort_values("_keyword_score", ascending=False)
    else:
        try:
            with st.spinner("Searching with the local AI model..."):
                corpus = make_search_text(filtered)
                embeddings = get_embeddings(tuple(corpus), str(INDEX_FILE))
                model = load_embedding_model()
                query_embedding = model.encode(
                    [query.strip()],
                    convert_to_numpy=True,
                    normalize_embeddings=True,
                )[0].astype("float32")
                semantic_values = embeddings @ query_embedding

            ranked = filtered.copy()
            ranked["_semantic_score"] = semantic_values
            ranked["_keyword_score"] = keyword_score

            if search_mode == "AI semantic + keyword search":
                ranked["_combined_score"] = (
                    0.75 * ranked["_semantic_score"]
                    + 0.25 * ranked["_keyword_score"]
                    + 0.08 * exact_phrase_match.astype(float)
                )
                score_col = "_combined_score"
                score_label = "Combined relevance"
            else:
                ranked["_combined_score"] = ranked["_semantic_score"]
                score_col = "_combined_score"
                score_label = "AI similarity"

            results = ranked.sort_values(score_col, ascending=False).head(200).copy()
            results.insert(0, score_label, results[score_col].round(3))
        except Exception as exc:
            st.error(
                "The AI search could not run. Keyword search is still available. "
                "Error details: " + str(exc)
            )
            results = filtered[all_words_match].copy()

else:
    results = filtered.copy()

col1, col2, col3 = st.columns(3)
col1.metric("Records in catalog", f"{len(df):,}")
col2.metric("Matching records shown", f"{len(results):,}")
col3.metric(
    "Unique variable names in results",
    f"{results['DATABASE_VARIABLE_NAME'].replace('', pd.NA).nunique():,}"
)

st.caption(
    "Results show codebook records, not necessarily unique variables. "
    "A variable name may appear more than once if it occurs on multiple forms or worksheets."
)

if query.strip() and search_mode != "Keyword search":
    st.caption(
        "AI results are ranked using variable descriptions and database variable names only. AI similarity is a relevance aid, "
        "not confirmation that a variable measures a construct."
    )

st.caption(
    "Score type is read directly from the SCORE_TYPE column in the master catalog. "
    "Review each variable's description before using it."
)

display_cols = [col for col in DISPLAY_COLS if col in results.columns]
score_cols = [col for col in ["AI similarity", "Combined relevance"] if col in results.columns]
display_cols = score_cols + display_cols

st.dataframe(
    results[display_cols],
    use_container_width=True,
    hide_index=True,
    column_config={
        "DATABASE_VARIABLE_NAME": st.column_config.TextColumn("Database variable"),
        "EXPORT_VARIABLE_NAME": st.column_config.TextColumn("Export variable"),
        "DESCRIPTION": st.column_config.TextColumn("Description", width="large"),
        "FORM_NAME": st.column_config.TextColumn("Form / assessment"),
        "SCORE_TYPE": st.column_config.TextColumn("Score type"),
        "CODE_RANGE": st.column_config.TextColumn("Code range"),
        "AI similarity": st.column_config.NumberColumn("AI similarity", format="%.3f"),
        "Combined relevance": st.column_config.NumberColumn("Combined relevance", format="%.3f"),
    },
)

csv = results[display_cols].to_csv(index=False).encode("utf-8-sig")
st.download_button(
    "⬇️ Download results as CSV (opens in Excel)",
    data=csv,
    file_name="research_variable_search_results.csv",
    mime="text/csv",
    disabled=results.empty,
)

with st.expander("About this prototype"):
    st.write(
        "This version supports keyword search, local AI semantic search, and combined "
        "semantic + keyword search. Both keyword and AI searches use only the DESCRIPTION and DATABASE_VARIABLE_NAME columns. "
        "The AI model runs on the server hosting this application after its initial download. The application "
        "searches codebook metadata only and does not connect to the research database."
    )
    st.write(
        "Score-type labels are read directly from the SCORE_TYPE column in the master catalog. "
        "They are not official codebook fields and may occasionally be wrong."
    )
    st.write(
        "The application uses the updated master catalog supplied for this version."
    )
