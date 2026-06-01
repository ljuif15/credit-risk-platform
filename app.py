"""
Credit Risk Intelligence Platform — Streamlit UI (application entry point).

A polished, multi-section interface covering the full platform end to end, as
required by the assignment:
  1. Overview & EDA        — dataset summary, data quality, feature groups, insights
  2. Risk Prediction       — applicant input -> probability, score (0-1000), band, decision
  3. Explainability (SHAP) — per-applicant feature contributions
  4. Decision Rules        — business-readable IF/THEN rules derived from the model
  5. Talk to Data          — natural-language questions -> validated SQL -> answers

Run:  streamlit run app.py

On first launch the app self-bootstraps: if no model artifacts exist it trains
the model (generating synthetic data if no real Kaggle CSV is present), builds
the SQLite DB and derives the rules — so one command yields a working UI.
"""
from __future__ import annotations

import sys
from pathlib import Path

# Make the `src` package importable no matter where streamlit is launched from.
sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd
import streamlit as st

from src.utils.config import config
from src.utils.docker_utils import artifacts_ready, database_ready
from src.utils.helpers import load_json

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Credit Risk Intelligence Platform",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Theme — custom CSS for a refined fintech look
# ---------------------------------------------------------------------------
THEME_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,500;9..144,600;9..144,700&family=Outfit:wght@300;400;500;600;700&display=swap');

:root {
    --navy:    #0B1F3A;
    --navy-2:  #12305A;
    --ink:     #0E1726;
    --blue:    #1F6FEB;
    --teal:    #17B2A3;
    --amber:   #F5A623;
    --red:     #E5484D;
    --green:   #2FB344;
    --paper:   #F6F8FC;
    --line:    #E3E9F2;
    --muted:   #64748B;
}

/* Base typography */
html, body, [class*="css"], .stMarkdown, .stText, p, span, div, label, input, select {
    font-family: 'Outfit', -apple-system, sans-serif;
}
h1, h2, h3, h4 { font-family: 'Fraunces', Georgia, serif !important; letter-spacing: -0.01em; }

/* App background */
.stApp {
    background:
      radial-gradient(1200px 500px at 100% -10%, rgba(31,111,235,0.06), transparent 60%),
      radial-gradient(900px 500px at -10% 0%, rgba(23,178,163,0.06), transparent 55%),
      var(--paper);
}

/* Main content width */
.block-container { padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1280px; }

/* Sidebar */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, var(--navy) 0%, var(--ink) 100%);
    border-right: 1px solid rgba(255,255,255,0.06);
}
section[data-testid="stSidebar"] * { color: #DCE6F5 !important; }
section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2 { color: #FFFFFF !important; }

/* Radio nav in sidebar -> pill style */
section[data-testid="stSidebar"] div[role="radiogroup"] label {
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 10px;
    padding: 10px 14px;
    margin-bottom: 8px;
    transition: all .15s ease;
}
section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
    background: rgba(31,111,235,0.18);
    border-color: rgba(31,111,235,0.5);
}

/* Metric cards */
div[data-testid="stMetric"] {
    background: #FFFFFF;
    border: 1px solid var(--line);
    border-radius: 14px;
    padding: 18px 18px 14px 18px;
    box-shadow: 0 1px 2px rgba(11,31,58,0.04), 0 8px 24px rgba(11,31,58,0.05);
}
div[data-testid="stMetric"] label { color: var(--muted) !important; font-weight: 500; }
div[data-testid="stMetricValue"] { color: var(--navy) !important; font-weight: 700; }

/* Buttons */
.stButton > button {
    background: linear-gradient(180deg, var(--blue), #1A5FD0);
    color: #fff; border: 0; border-radius: 10px;
    padding: 0.55rem 1.1rem; font-weight: 600; letter-spacing: .01em;
    box-shadow: 0 6px 16px rgba(31,111,235,0.28);
    transition: transform .08s ease, box-shadow .15s ease;
}
.stButton > button:hover { transform: translateY(-1px); box-shadow: 0 10px 22px rgba(31,111,235,0.34); }
.stButton > button:active { transform: translateY(0); }

/* Inputs */
.stNumberInput input, .stSelectbox div[data-baseweb="select"] > div, .stTextInput input {
    border-radius: 10px !important;
}
div[data-testid="stChatInput"] textarea { border-radius: 12px !important; }

/* Tables / dataframes */
div[data-testid="stDataFrame"] { border: 1px solid var(--line); border-radius: 12px; overflow: hidden; }

/* Expander */
div[data-testid="stExpander"] {
    border: 1px solid var(--line); border-radius: 12px; background: #fff;
}

/* Hide default chrome */
#MainMenu, footer, header[data-testid="stHeader"] { visibility: hidden; }

/* Custom hero header */
.hero {
    background: linear-gradient(120deg, var(--navy) 0%, var(--navy-2) 60%, #163b6e 100%);
    border-radius: 18px;
    padding: 26px 30px;
    color: #fff;
    position: relative;
    overflow: hidden;
    box-shadow: 0 18px 40px rgba(11,31,58,0.22);
}
.hero::after {
    content: ""; position: absolute; right: -60px; top: -60px;
    width: 260px; height: 260px; border-radius: 50%;
    background: radial-gradient(circle, rgba(23,178,163,0.45), transparent 70%);
}
.hero .eyebrow {
    font-family: 'Outfit'; font-size: 12px; letter-spacing: .22em; text-transform: uppercase;
    color: #7FE9D8; font-weight: 600; margin-bottom: 6px;
}
.hero h1 { font-size: 34px; margin: 0 0 6px 0; color: #fff !important; }
.hero p { color: #C7D3E6; margin: 0; font-size: 15px; max-width: 720px; }

/* Section label */
.section-tag {
    display:inline-block; font-family:'Outfit'; font-size:11px; letter-spacing:.18em;
    text-transform:uppercase; color:var(--blue); font-weight:700;
    background: rgba(31,111,235,0.08); padding:5px 12px; border-radius:20px; margin-bottom:6px;
}

/* Decision banner */
.decision {
    border-radius: 14px; padding: 18px 22px; color:#fff; font-weight:600;
    display:flex; align-items:center; justify-content:space-between;
    box-shadow: 0 10px 28px rgba(0,0,0,0.12);
}
.decision .big { font-size: 22px; font-family:'Fraunces'; }
.decision .sub { opacity:.9; font-weight:500; font-size:13px; }

/* Rule card */
.rule-card {
    background:#fff; border:1px solid var(--line); border-left-width:5px;
    border-radius:12px; padding:14px 16px; margin-bottom:10px;
    box-shadow: 0 2px 10px rgba(11,31,58,0.04);
}
.rule-card .meta { color:var(--muted); font-size:13px; margin-top:4px; }
.rule-card .cond { color:var(--navy); font-weight:500; }

/* Chips */
.chip { display:inline-block; padding:3px 10px; border-radius:20px; font-size:12px; font-weight:600; }
.chip-low    { background:rgba(47,179,68,0.12);  color:#1E7A2E; }
.chip-medium { background:rgba(245,166,35,0.14); color:#9A6212; }
.chip-high   { background:rgba(229,72,77,0.12);  color:#B02428; }
</style>
"""
st.markdown(THEME_CSS, unsafe_allow_html=True)

BAND_COLOR = {"Low": "#2FB344", "Medium": "#F5A623", "High": "#E5484D"}
BAND_CHIP = {"Low": "chip-low", "Medium": "chip-medium", "High": "chip-high"}


# ---------------------------------------------------------------------------
# First-run bootstrap + cached resources
# ---------------------------------------------------------------------------
def _bootstrap() -> None:
    if artifacts_ready():
        return
    with st.status("First run: preparing data and training the model…", expanded=True) as s:
        st.write("Generating data + building database…")
        from src.ml.train import train
        train()
        s.update(label="Model ready ✓", state="complete", expanded=False)


@st.cache_data(show_spinner=False)
def _load_data() -> pd.DataFrame:
    from src.data.loader import load_joined
    return load_joined()


@st.cache_resource(show_spinner=False)
def _get_predictor():
    from src.ml.predict import get_predictor
    return get_predictor()


@st.cache_data(show_spinner=False)
def _metadata() -> dict:
    return load_json(config.METADATA_PATH) if config.METADATA_PATH.exists() else {}


@st.cache_data(show_spinner=False)
def _rules() -> dict:
    return load_json(config.RULES_PATH) if config.RULES_PATH.exists() else {"rules": []}


def hero(title: str, subtitle: str, eyebrow: str = "Credit Risk Intelligence") -> None:
    st.markdown(
        f"""<div class="hero"><div class="eyebrow">{eyebrow}</div>
        <h1>{title}</h1><p>{subtitle}</p></div>""",
        unsafe_allow_html=True,
    )
    st.write("")


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🏦 Credit Risk")
    st.caption("AI-Powered Intelligence Platform")
    st.markdown("---")
    section = st.radio(
        "Navigate",
        ["Overview & EDA", "Risk Prediction", "Explainability",
         "Decision Rules", "Talk to Data"],
        label_visibility="collapsed",
    )
    st.markdown("---")
    meta = _metadata()
    if meta.get("metrics"):
        st.markdown("**Model**")
        st.caption(f"{meta.get('model_kind', 'model')} · "
                   f"ROC-AUC {meta['metrics']['roc_auc']:.3f}")
    st.markdown("**Status**")
    st.caption(f"{'🟢' if artifacts_ready() else '🔴'} Model artifacts")
    st.caption(f"{'🟢' if database_ready() else '🔴'} SQLite database")
    st.caption(f"{'🟢 LLM connected' if config.llm_enabled() else '🟡 Offline (SQL fallback)'}")

_bootstrap()


# ===========================================================================
# 1. OVERVIEW & EDA
# ===========================================================================
if section == "Overview & EDA":
    hero("Overview & Exploratory Analysis",
         "Understand the portfolio before modelling — data quality, feature groups, "
         "and the signals that drive default.")
    from notebooks.eda import (
        business_insights, categorize_features, dataset_summary,
        default_rate_by, missingness,
    )

    df = _load_data()
    summary = dataset_summary(df)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Applicants", f"{summary['n_rows']:,}")
    c2.metric("Features", summary["n_cols"])
    c3.metric("Default rate", f"{summary['default_rate_pct']}%")
    c4.metric("Numeric / Categorical", f"{summary['n_numeric']} / {summary['n_categorical']}")

    st.write("")
    left, right = st.columns([1.1, 1], gap="large")

    with left:
        st.markdown('<span class="section-tag">Data Quality</span>', unsafe_allow_html=True)
        st.subheader("Top columns by missingness")
        miss = missingness(df)
        if not miss.empty:
            st.bar_chart(miss.set_index("column"), color="#1F6FEB", height=280)
        else:
            st.info("No missing values detected.")

    with right:
        st.markdown('<span class="section-tag">Risk Signal</span>', unsafe_allow_html=True)
        st.subheader("Default rate by category")
        cat_cols = [c for c in ["NAME_EDUCATION_TYPE", "NAME_FAMILY_STATUS",
                                "CODE_GENDER", "OCCUPATION_TYPE", "NAME_INCOME_TYPE",
                                "NAME_HOUSING_TYPE"] if c in df.columns]
        if cat_cols:
            chosen = st.selectbox("Group by", cat_cols, label_visibility="collapsed")
            rate = default_rate_by(df, chosen)
            if not rate.empty:
                st.bar_chart(rate.set_index(chosen)["default_rate_pct"],
                             color="#17B2A3", height=280)

    st.write("")
    st.markdown('<span class="section-tag">Insights</span>', unsafe_allow_html=True)
    st.subheader("Key business insights")
    insights = business_insights(df)
    cols = st.columns(2)
    for i, ins in enumerate(insights):
        with cols[i % 2]:
            st.markdown(
                f"""<div class="rule-card" style="border-left-color:var(--blue)">
                <span class="cond">{i+1}.</span> {ins}</div>""",
                unsafe_allow_html=True,
            )

    st.markdown('<span class="section-tag">Feature Map</span>', unsafe_allow_html=True)
    st.subheader("Feature categorization")
    fcols = st.columns(len(categorize_features(df)))
    for col, (group, items) in zip(fcols, categorize_features(df).items()):
        with col:
            st.markdown(f"**{group}**  \n<span style='color:var(--muted)'>{len(items)} features</span>",
                        unsafe_allow_html=True)
            with st.expander("view"):
                st.write(", ".join(items) if items else "—")


# ===========================================================================
# 2. RISK PREDICTION
# ===========================================================================
elif section == "Risk Prediction":
    hero("Risk Prediction",
         "Enter an applicant's profile to get a calibrated default probability, a "
         "0–1000 risk score, a risk band, and a recommended decision.")

    st.markdown('<span class="section-tag">Applicant Profile</span>', unsafe_allow_html=True)
    col1, col2, col3 = st.columns(3, gap="large")
    with col1:
        st.markdown("**Financials**")
        income = st.number_input("Annual income", 20000, 5_000_000, 180000, step=5000)
        credit = st.number_input("Loan amount", 40000, 5_000_000, 600000, step=10000)
        annuity = st.number_input("Annuity", 5000, 500_000, 27000, step=1000)
        goods = st.number_input("Goods price", 40000, 5_000_000, 540000, step=10000)
    with col2:
        st.markdown("**Demographics**")
        age = st.slider("Age", 21, 70, 35)
        employed = st.slider("Years employed", 0, 45, 5)
        children = st.slider("Children", 0, 10, 0)
        fam = st.slider("Family members", 1, 12, 2)
    with col3:
        st.markdown("**External scores & profile**")
        ext1 = st.slider("External score 1", 0.0, 1.0, 0.4)
        ext2 = st.slider("External score 2", 0.0, 1.0, 0.5)
        ext3 = st.slider("External score 3", 0.0, 1.0, 0.3)
        gender = st.selectbox("Gender", ["F", "M"])

    cc1, cc2, cc3, cc4 = st.columns(4)
    edu = cc1.selectbox("Education", ["Higher education", "Secondary / secondary special",
                                      "Incomplete higher", "Lower secondary", "Academic degree"])
    fam_status = cc2.selectbox("Family status", ["Married", "Single / not married",
                                                 "Civil marriage", "Separated", "Widow"])
    own_car = cc3.selectbox("Owns car", ["N", "Y"])
    own_realty = cc4.selectbox("Owns realty", ["Y", "N"])

    applicant = {
        "AMT_INCOME_TOTAL": income, "AMT_CREDIT": credit, "AMT_ANNUITY": annuity,
        "AMT_GOODS_PRICE": goods, "DAYS_BIRTH": -age * 365,
        "DAYS_EMPLOYED": -employed * 365, "CNT_CHILDREN": children,
        "CNT_FAM_MEMBERS": fam, "EXT_SOURCE_1": ext1, "EXT_SOURCE_2": ext2,
        "EXT_SOURCE_3": ext3, "CODE_GENDER": gender, "NAME_EDUCATION_TYPE": edu,
        "NAME_FAMILY_STATUS": fam_status, "FLAG_OWN_CAR": own_car,
        "FLAG_OWN_REALTY": own_realty,
    }

    st.write("")
    if st.button("⚡ Assess risk", type="primary", use_container_width=True):
        res = _get_predictor().predict_one(applicant)
        st.session_state["last_applicant"] = applicant
        band = res["risk_band"]
        color = BAND_COLOR[band]

        st.write("")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Default probability", f"{res['default_probability']*100:.1f}%")
        m2.metric("Risk score", f"{res['risk_score']} / 1000")
        m3.metric("Risk band", band)
        m4.metric("Decision", res["decision"])

        st.markdown(
            f"""<div class="decision" style="background:linear-gradient(120deg,{color},{color}cc)">
            <div><div class="big">{res['decision']}</div>
            <div class="sub">Classified as {band} risk · {res['default_probability']*100:.1f}% probability of default</div></div>
            <div style="font-size:40px;font-family:'Fraunces';font-weight:700">{res['risk_score']}</div>
            </div>""",
            unsafe_allow_html=True,
        )
        st.info("→ Open the **Explainability** section to see which features drove this score.")


# ===========================================================================
# 3. EXPLAINABILITY (SHAP)
# ===========================================================================
elif section == "Explainability":
    hero("Explainable AI · SHAP",
         "Every score is accountable. See exactly which features pushed this "
         "applicant's risk up or down.")

    applicant = st.session_state.get("last_applicant")
    if applicant is None:
        st.markdown('<span class="section-tag">No applicant yet</span>', unsafe_allow_html=True)
        st.info("Run an assessment in **Risk Prediction** first, or explain a sample high-risk applicant below.")
        applicant = {
            "AMT_INCOME_TOTAL": 90000, "AMT_CREDIT": 800000, "AMT_ANNUITY": 40000,
            "AMT_GOODS_PRICE": 750000, "DAYS_BIRTH": -9500, "DAYS_EMPLOYED": -600,
            "EXT_SOURCE_1": 0.18, "EXT_SOURCE_2": 0.22, "EXT_SOURCE_3": 0.15,
            "CODE_GENDER": "M", "NAME_EDUCATION_TYPE": "Lower secondary",
            "NAME_FAMILY_STATUS": "Single / not married", "CNT_CHILDREN": 2,
        }

    if st.button("🔍 Explain prediction", type="primary", use_container_width=True):
        try:
            with st.spinner("Computing SHAP contributions…"):
                exp = _get_predictor().explain(applicant, top_n=10)
        except ModuleNotFoundError:
            st.error("SHAP is not installed in this environment. It is included in "
                     "`requirements.txt` and available in the Docker image — run there, "
                     "or `pip install shap`, to enable explanations.")
            st.stop()
        band = exp["risk_band"]

        m1, m2, m3 = st.columns(3)
        m1.metric("Default probability", f"{exp['default_probability']*100:.1f}%")
        m2.metric("Risk band", band)
        m3.metric("Decision", exp["decision"])

        st.write("")
        contribs = pd.DataFrame(exp["top_contributions"])
        left, right = st.columns([1, 1], gap="large")
        with left:
            st.markdown('<span class="section-tag">Attribution</span>', unsafe_allow_html=True)
            st.subheader("Feature contributions")
            chart = contribs.set_index("feature")["shap"].sort_values()
            st.bar_chart(chart, height=360, color="#1F6FEB")
            st.caption("Bars right of zero raise default risk; bars left lower it.")
        with right:
            st.markdown('<span class="section-tag">Detail</span>', unsafe_allow_html=True)
            st.subheader("Top drivers")
            for _, row in contribs.head(6).iterrows():
                up = row["shap"] > 0
                c = "#E5484D" if up else "#2FB344"
                arrow = "▲" if up else "▼"
                st.markdown(
                    f"""<div class="rule-card" style="border-left-color:{c}">
                    <span class="cond">{row['feature']}</span>
                    <span style="float:right;color:{c};font-weight:700">{arrow} {row['shap']:+.3f}</span>
                    <div class="meta">value: {row['value']} · {row['direction']}</div></div>""",
                    unsafe_allow_html=True,
                )


# ===========================================================================
# 4. DECISION RULES
# ===========================================================================
elif section == "Decision Rules":
    hero("Business Decision Rules",
         "Plain-English IF/THEN policy distilled from the ML model via a surrogate "
         "tree — auditable, quantified, and consistent with the model.")

    rules_payload = _rules()
    rules = rules_payload.get("rules", [])
    if not rules:
        st.info("No rules found yet — they are generated during training.")
    else:
        fidelity = rules_payload.get("surrogate_fidelity", 0)
        c1, c2, c3 = st.columns(3)
        c1.metric("Rules derived", len(rules))
        c2.metric("Surrogate fidelity", f"{fidelity*100:.1f}%" if isinstance(fidelity, (int, float)) else "n/a")
        c3.metric("Highest-risk segment", f"{max(r['default_rate'] for r in rules)*100:.0f}% default")

        st.write("")
        from src.ml.evaluate import format_rule
        band_filter = st.multiselect("Filter by risk band", ["High", "Medium", "Low"],
                                     default=["High", "Medium", "Low"])
        shown = [r for r in rules if r["risk_band"] in band_filter]

        for r in shown:
            band = r["risk_band"]
            color = BAND_COLOR[band]
            chip = BAND_CHIP[band]
            cond = " AND ".join(r["conditions"]) if r["conditions"] else "all applicants"
            st.markdown(
                f"""<div class="rule-card" style="border-left-color:{color}">
                <span class="chip {chip}">{band} risk</span>
                <span style="float:right;color:var(--muted);font-size:13px">
                covers {r['coverage_pct']}% · {r['n_applicants']:,} applicants</span>
                <div class="cond" style="margin-top:8px">IF {cond}</div>
                <div class="meta">→ {r['default_rate']*100:.1f}% historical default rate</div></div>""",
                unsafe_allow_html=True,
            )

        with st.expander("View as table"):
            st.dataframe(pd.DataFrame(shown), use_container_width=True)


# ===========================================================================
# 5. TALK TO DATA
# ===========================================================================
elif section == "Talk to Data":
    hero("Talk to Data",
         "Ask questions in plain English. They become validated, read-only SQL over "
         "the applications table — with a safety gate against unsafe or hallucinated queries.")

    if not config.llm_enabled():
        st.markdown(
            """<div class="rule-card" style="border-left-color:var(--amber)">
            <b>Offline mode</b> — no <code>LLM_API_KEY</code> set. A deterministic query
            router answers the core questions below. Set a key for open-ended natural language.
            </div>""",
            unsafe_allow_html=True,
        )

    examples = [
        "What is the overall default rate?",
        "Show default rate by education level",
        "Average income of applicants who defaulted vs repaid",
        "Top 5 occupations by default rate",
        "Default rate by gender",
        "Default rate by family status",
    ]

    st.markdown('<span class="section-tag">Try an example</span>', unsafe_allow_html=True)
    bcols = st.columns(3)
    clicked = None
    for i, ex in enumerate(examples):
        if bcols[i % 3].button(ex, key=f"ex{i}", use_container_width=True):
            clicked = ex

    if "chat" not in st.session_state:
        st.session_state["chat"] = []

    typed = st.chat_input("Ask about the credit data…")
    question = clicked or typed

    if question:
        from src.talk_to_data.nl_to_sql import ask
        with st.spinner("Translating to SQL and running…"):
            st.session_state["chat"].append(ask(question))

    st.write("")
    for res in reversed(st.session_state["chat"]):
        with st.chat_message("user", avatar="🧑‍💼"):
            st.write(res["question"])
        with st.chat_message("assistant", avatar="🏦"):
            if res["error"]:
                st.error(res["error"])
            else:
                st.write(res["answer"] or "Here are the results:")
                if res["sql"]:
                    with st.expander(f"SQL · {res['source']} · prompt {res.get('prompt_version','')}"):
                        st.code(res["sql"], language="sql")
                if res["dataframe"] is not None and not res["dataframe"].empty:
                    st.dataframe(res["dataframe"], use_container_width=True)
