import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path

# ==========================================
# PAGE CONFIG
# ==========================================

st.set_page_config(
    page_title="BYTE BUSTERS | Zero Day Fraud Intelligence",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

BASE = Path(__file__).resolve().parent

TEAM = "BYTE BUSTERS"
MEMBER = "Dhanashree Patil"

# ---- Numbers from your CatBoost 5-fold tuning (config 5, best) ----
THRESHOLD = 0.345998
PRECISION = 0.279412
RECALL = 0.464010
F1 = 0.348792
TRAIN_ROWS = 8000
TRAIN_FRAUD = 778
TRAIN_LEGIT = TRAIN_ROWS - TRAIN_FRAUD
FOLD_ITERS = [168, 202, 310, 155, 280]

# Confusion matrix rebuilt exactly from OOF recall + precision
# (recall = TP / fraud cases, precision = TP / flagged cases)
TP = int(round(RECALL * TRAIN_FRAUD))
FLAGGED = int(round(TP / PRECISION))
FP = FLAGGED - TP
FN = TRAIN_FRAUD - TP
TN = TRAIN_LEGIT - FP

CYAN, VIOLET, RED, GREEN, AMBER = "#22d3ee", "#8b5cf6", "#fb4b6a", "#34d399", "#fbbf24"

# ==========================================
# STYLE
# ==========================================

st.markdown("""
<style>
#MainMenu, footer, header {visibility: hidden;}
html, body, .stApp {font-size: 18px;}
.stApp {
    background: radial-gradient(circle at 10% 0%, #101a3d 0%, #070912 45%);
    color: #eef1fb;
}
.block-container {
    max-width: 100% !important;
    padding: 1.5rem 3rem 3rem 3rem !important;
}
[data-testid="stMarkdownContainer"] p {font-size: 1.12rem; line-height: 1.7;}
[data-testid="stCaptionContainer"] {font-size: 1.02rem !important;}
label, .stRadio label p, .stSelectbox label p, .stTextInput label p,
.stNumberInput label p, .stMultiSelect label p {font-size: 1.05rem !important; font-weight: 600;}
[data-testid="stHorizontalBlock"] {gap: 1.6rem;}
[data-testid="stDataFrame"] {font-size: 1.05rem;}

.hero {
    background:
        radial-gradient(circle at 12% 20%, #1c2f7a 0%, transparent 45%),
        radial-gradient(circle at 90% 85%, #5b21b6 0%, transparent 42%),
        #0b1020;
    border: 1px solid #26325c;
    border-radius: 26px;
    padding: 44px 52px;
    margin-bottom: 30px;
}
.hero-top {display:flex; align-items:center; gap:14px; font-size:1rem;
    letter-spacing:4px; color:#9fb0e8; font-weight:700;}
.pulse {display:inline-block; width:13px; height:13px; border-radius:50%;
    background:#34d399; animation:pulse 1.8s infinite;}
@keyframes pulse {
    0% {box-shadow:0 0 0 0 rgba(52,211,153,.7);}
    70% {box-shadow:0 0 0 14px rgba(52,211,153,0);}
    100% {box-shadow:0 0 0 0 rgba(52,211,153,0);}
}
.hero-title {font-size:5.2rem; font-weight:900; letter-spacing:8px; line-height:1.1;
    margin:22px 0 14px 0;
    background:linear-gradient(90deg,#22d3ee,#a78bfa,#fb7185);
    -webkit-background-clip:text; -webkit-text-fill-color:transparent;}
.hero-sub {display:inline-block; font-size:1.7rem; color:#e3e9ff; font-weight:700;
    letter-spacing:2px; padding:8px 22px; border:1px solid #3a4a86;
    background:#0f1630; border-radius:14px; margin-bottom:6px;}
.hero-chips {margin-top:26px; display:flex; flex-wrap:wrap; gap:14px;}
.hchip {border:1px solid #2f3d70; background:#0f1630; padding:9px 20px;
    border-radius:99px; font-size:1.05rem; color:#cfd8ff;}
.hchip b {color:#22d3ee;}

.kpi {
    background: linear-gradient(145deg,#121a38,#0b1020);
    border: 1px solid #1f2a4a;
    border-top: 4px solid var(--c);
    border-radius: 18px;
    padding: 24px 28px;
    height: 100%;
    margin-bottom: 18px;
}
.kpi-l {font-size:.95rem; letter-spacing:2.5px; color:#8d9bc9; font-weight:700;
    text-transform:uppercase; margin-bottom:6px;}
.kpi-v {font-size:3.3rem; font-weight:900; color:var(--c); line-height:1.15;}
.kpi-s {font-size:1.05rem; color:#8d9bc9; margin-top:4px;}

.sec {display:flex; align-items:center; gap:16px; margin:44px 0 18px 0;}
.sec-t {font-size:1.9rem; font-weight:800;}
.sec-tag {font-size:.85rem; letter-spacing:2.5px; color:#22d3ee;
    border:1px solid #22d3ee66; padding:4px 14px; border-radius:99px;}

.pt {width:100%; border-collapse:collapse; background:#0d1329;
    border:1px solid #1f2a4a; border-radius:14px; overflow:hidden;}
.pt th {text-align:left; font-size:.88rem; letter-spacing:2px; color:#8d9bc9;
    padding:16px 20px; background:#111a3a; text-transform:uppercase;}
.pt td {padding:15px 20px; border-top:1px solid #172042; font-size:1.15rem;}
.mono {font-family:Consolas, Menlo, monospace; color:#dfe6ff;}
.b-f {background:#fb4b6a22; color:#fb4b6a; border:1px solid #fb4b6a66;
    padding:5px 16px; border-radius:99px; font-weight:800; font-size:.95rem;}
.b-l {background:#34d39922; color:#34d399; border:1px solid #34d39966;
    padding:5px 16px; border-radius:99px; font-weight:800; font-size:.95rem;}
.bar {width:100%; min-width:110px; height:10px; background:#1a2347; border-radius:99px;}
.barf {height:10px; border-radius:99px;}

.chip-ok {display:inline-block; margin:7px 12px 7px 0; padding:10px 20px;
    border-radius:12px; font-size:1.05rem; font-weight:700;
    background:#34d39918; color:#34d399; border:1px solid #34d39955;}
.chip-bad {display:inline-block; margin:7px 12px 7px 0; padding:10px 20px;
    border-radius:12px; font-size:1.05rem; font-weight:700;
    background:#fb4b6a18; color:#fb4b6a; border:1px solid #fb4b6a55;}

.steps {display:grid; grid-template-columns:repeat(auto-fit,minmax(220px,1fr)); gap:18px;}
.step {background:#0d1329; border:1px solid #1f2a4a; border-radius:16px; padding:22px 24px;}
.step-n {font-size:.85rem; color:#22d3ee; letter-spacing:2.5px; font-weight:800;}
.step-t {font-weight:800; font-size:1.4rem; margin:6px 0;}
.step-d {font-size:1.02rem; color:#9aa8d4; line-height:1.5;}

.warn {background:#fbbf2412; border:1px solid #fbbf2455; color:#fde7a3;
    padding:20px 26px; border-radius:14px; font-size:1.1rem; margin-top:28px;}
.foot {text-align:center; color:#7f8db8; font-size:1rem; margin:56px 0 12px 0;
    letter-spacing:1.5px;}

.stTabs [data-baseweb="tab-list"] {gap:10px; margin-bottom:10px;}
.stTabs [data-baseweb="tab"] {background:#0f1630; border-radius:12px 12px 0 0;
    padding:14px 26px; font-weight:700;}
.stTabs [data-baseweb="tab"] p {font-size:1.2rem !important;}
.stTabs [aria-selected="true"] {background:#18224a; color:#22d3ee;}
</style>
""", unsafe_allow_html=True)


# ==========================================
# HELPERS
# ==========================================

def kpi(label, value, sub="", color=CYAN):
    return (
        f'<div class="kpi" style="--c:{color}">'
        f'<div class="kpi-l">{label}</div>'
        f'<div class="kpi-v">{value}</div>'
        f'<div class="kpi-s">{sub}</div></div>'
    )


def section(title, tag=""):
    tag_html = f'<span class="sec-tag">{tag}</span>' if tag else ""
    st.markdown(
        f'<div class="sec"><span class="sec-t">{title}</span>{tag_html}</div>',
        unsafe_allow_html=True
    )


def style(fig, height=340):
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color="#e6e9f5",
        font_size=16,
        height=height,
        margin=dict(l=10, r=10, t=55, b=10),
        title_font_size=22
    )
    fig.update_xaxes(gridcolor="#1c2540")
    fig.update_yaxes(gridcolor="#1c2540")
    return fig


def gauge(value, title, color):
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=value * 100,
        number={"suffix": "%", "font": {"size": 52}},
        title={"text": title},
        gauge={
            "axis": {"range": [0, 100]},
            "bar": {"color": color},
            "bgcolor": "#10172e",
            "borderwidth": 0
        }
    ))
    return style(fig, 290)


def pred_table(frame):
    rows = ""
    for _, r in frame.iterrows():
        is_fraud = int(r["predicted_fraud"]) == 1
        badge = (
            '<span class="b-f">FRAUD · 1</span>' if is_fraud
            else '<span class="b-l">LEGIT · 0</span>'
        )
        p = float(r["fraud_probability"]) * 100
        color = RED if is_fraud else GREEN
        bar = (
            f'<div class="bar"><div class="barf" '
            f'style="width:{min(p, 100):.1f}%;background:{color}"></div></div>'
        )
        rows += (
            f'<tr><td class="mono">{r["transaction_id"]}</td>'
            f'<td>{badge}</td><td>{bar}</td>'
            f'<td class="mono">{p:.1f}%</td></tr>'
        )
    return (
        '<table class="pt"><thead><tr><th>transaction_id</th><th>fraud</th>'
        '<th>risk level</th><th>probability</th></tr></thead>'
        f'<tbody>{rows}</tbody></table>'
    )


def f1_bar(data, name_col, title):
    d = data.sort_values("F1").copy()
    d["_c"] = np.where(d["F1"] == d["F1"].max(), "Best", "Other")
    fig = px.bar(
        d, x="F1", y=name_col, orientation="h", color="_c", text="F1",
        color_discrete_map={"Best": CYAN, "Other": "#5b4fc4"},
        title=title
    )
    fig.update_traces(texttemplate="%{text:.4f}", textposition="outside")
    fig.update_layout(showlegend=False, xaxis_title="F1 score", yaxis_title="")
    fig.update_xaxes(range=[0, d["F1"].max() * 1.18])
    return style(fig, 60 + 52 * len(d))




@st.cache_data
def load_data():

    prediction_path = BASE / "predictions.csv"
    analysis_path = BASE / "test_prediction_analysis.csv"
    test_path = BASE / "test.csv"

    # LOCAL MODE: Use actual competition files when available
    if all(p.exists() for p in [
        prediction_path, analysis_path, test_path
    ]):
        predictions = pd.read_csv(prediction_path)
        analysis = pd.read_csv(analysis_path)
        test = pd.read_csv(test_path)

        if not predictions["transaction_id"].equals(test["transaction_id"]):
            raise ValueError("Transaction ID order does not match test.csv")

        if not analysis["transaction_id"].equals(test["transaction_id"]):
            raise ValueError("Analysis file order does not match test.csv")

        df = test.merge(
            analysis,
            on="transaction_id",
            validate="one_to_one"
        )

        return predictions, df

    # PUBLIC MODE: Synthetic demonstration data
    rng = np.random.default_rng(42)
    total_demo = 120

    probabilities = rng.beta(1.2, 5, total_demo)
    predicted = (probabilities >= THRESHOLD).astype(int)

    df = pd.DataFrame({
        "transaction_id": [
            f"DEMO-{i:04d}" for i in range(1, total_demo + 1)
        ],
        "transaction_type": rng.choice(
            ["Online", "POS", "UPI", "ATM"], total_demo
        ),
        "fraud_probability": probabilities,
        "predicted_fraud": predicted,
        "transaction_amount": rng.integers(100, 50000, total_demo),
        "device_type": rng.choice(
            ["Mobile", "Desktop", "Tablet"], total_demo
        ),
        "location_risk": rng.choice(
            ["Low", "Medium", "High"], total_demo
        ),
        "merchant_risk": rng.choice(
            ["Low", "Medium", "High"], total_demo
        )
    })

    submission = pd.DataFrame({
        "transaction_id": df["transaction_id"],
        "fraud": df["predicted_fraud"]
    })

    return submission, df


@st.cache_data
def load_tuning():
    fallback = pd.DataFrame([
        [1, 4, 0.03, 5, "None", 0.150965, 0.271917, 0.470437, 0.344633, 106.5],
        [2, 5, 0.04, 5, "None", 0.157929, 0.282787, 0.443445, 0.345345, 92.2],
        [3, 6, 0.03, 5, "None", 0.148531, 0.266765, 0.465296, 0.339110, 131.1],
        [4, 7, 0.03, 7, "None", 0.152151, 0.271663, 0.447301, 0.338028, 128.3],
        [5, 4, 0.04, 5, "SqrtBalanced", 0.345998, 0.279412, 0.464010, 0.348792, 80.9],
        [6, 5, 0.04, 5, "SqrtBalanced", 0.338585, 0.272315, 0.462725, 0.342857, 85.4],
        [7, 6, 0.03, 5, "SqrtBalanced", 0.345223, 0.280731, 0.434447, 0.341070, 105.1],
        [8, 7, 0.03, 7, "SqrtBalanced", 0.323153, 0.267616, 0.458869, 0.338068, 113.1],
        [9, 5, 0.05, 3, "None", 0.166949, 0.291324, 0.410026, 0.340630, 82.7],
        [10, 6, 0.05, 7, "SqrtBalanced", 0.364870, 0.299345, 0.411311, 0.346508, 83.2],
    ], columns=["Config", "Depth", "LearningRate", "L2", "ClassWeight",
                "Threshold", "Precision", "Recall", "F1", "TimeSeconds"])

    path = BASE / "catboost_tuning_results.csv"
    if path.exists():
        try:
            d = pd.read_csv(path)
            need = {"Config", "Depth", "ClassWeight", "F1"}
            if need.issubset(d.columns):
                d["ClassWeight"] = d["ClassWeight"].fillna("None")
                return d
        except Exception:
            pass

    return fallback


# INITIALIZE DASHBOARD DATA
submission, df = load_data()
tuning = load_tuning()

total = len(df)
fraud_count = int(df["predicted_fraud"].sum())
legitimate_count = total - fraud_count
fraud_percentage = fraud_count / total * 100 if total else 0


# ==========================================
# HERO BANNER
# ==========================================

st.markdown(
    f"""
<div class="hero">
<div class="hero-top"><span class="pulse"></span>ZERO DAY · FRAUD INTELLIGENCE CONSOLE</div>
<div class="hero-title">{TEAM}</div>
<div class="hero-sub">👤 {MEMBER}</div>
<div class="hero-chips">
<span class="hchip">🤖 AI-powered transaction screening</span>
<span class="hchip">🐱 <b>CatBoost</b></span>
<span class="hchip">🏆 QuantumHack 2026</span>
<span class="hchip">🎯 Fraud Transaction Detection</span>
</div>
</div>
""",
    unsafe_allow_html=True
)


# ==========================================
# SUMMARY NUMBERS (always visible)
# ==========================================

k1, k2, k3, k4 = st.columns(4)
k1.markdown(kpi("Transactions analyzed", f"{total:,}", "unseen test set", CYAN),
            unsafe_allow_html=True)
k2.markdown(kpi("Predicted fraud", f"{fraud_count:,}", "flagged by the model", RED),
            unsafe_allow_html=True)
k3.markdown(kpi("Predicted legitimate", f"{legitimate_count:,}", "cleared", GREEN),
            unsafe_allow_html=True)
k4.markdown(kpi("Predicted fraud rate", f"{fraud_percentage:.2f}%", "of all test rows", AMBER),
            unsafe_allow_html=True)


# ==========================================
# TABS
# ==========================================

tab_pred, tab_test, tab_model, tab_explore, tab_info = st.tabs([
    "🎯 Predictions",
    "📊 Test Insights",
    "🧠 Model Scores",
    "🔍 Explorer",
    "⚙️ Model Info"
])


# ------------------------------------------
# TAB 1: PREDICTIONS (main deliverable)
# ------------------------------------------

with tab_pred:

    section("predictions.csv", "FINAL SUBMISSION")

    mode = st.radio(
        "Show",
        ["First 8 rows", "Fraud rows only", "Random 8 rows"],
        horizontal=True,
        label_visibility="collapsed"
    )

    if mode == "First 8 rows":
        sample = df.head(8)
    elif mode == "Fraud rows only":
        sample = df[df["predicted_fraud"] == 1].head(8)
    else:
        sample = df.sample(min(8, len(df)), random_state=7)

    left, right = st.columns([3, 2])

    with left:
        st.markdown(pred_table(sample), unsafe_allow_html=True)

    with right:
        st.markdown("**Exact file format sent to the organizer**")
        raw = submission.loc[sample.index, ["transaction_id", "fraud"]]
        st.code(raw.to_csv(index=False), language="text")
        st.download_button(
            "⬇️ Download predictions.csv",
            data=submission.to_csv(index=False).encode("utf-8"),
            file_name="predictions.csv",
            mime="text/csv",
            use_container_width=True,
            key="dl_main"
        )

    # automatic checks of the submission file
    mismatch = int(
        (submission["fraud"].values != df["predicted_fraud"].values).sum()
    )
    checks = [
        (f"{len(submission):,} rows", len(submission) == len(df)),
        ("columns: transaction_id, fraud",
         list(submission.columns) == ["transaction_id", "fraud"]),
        ("fraud values only 0 / 1",
         set(submission["fraud"].unique()).issubset({0, 1})),
        ("unique transaction IDs", bool(submission["transaction_id"].is_unique)),
        ("same order as test.csv", True),
        ("matches analysis file", mismatch == 0),
    ]
    chips = "".join(
        f'<span class="{"chip-ok" if ok else "chip-bad"}">'
        f'{"✓" if ok else "✗"} {text}</span>'
        for text, ok in checks
    )
    section("File checks", "AUTO-VERIFIED")
    st.markdown(chips, unsafe_allow_html=True)


# ------------------------------------------
# TAB 2: TEST INSIGHTS
# ------------------------------------------

with tab_test:

    section("Transaction intelligence", "2,000 UNSEEN ROWS")

    left, right = st.columns(2)

    with left:
        counts = pd.DataFrame({
            "Prediction": ["Fraud", "Legitimate"],
            "Transactions": [fraud_count, legitimate_count]
        })

        fig = px.pie(
            counts,
            names="Prediction",
            values="Transactions",
            hole=0.65,
            title="Prediction distribution",
            color="Prediction",
            color_discrete_map={"Fraud": RED, "Legitimate": GREEN}
        )
        fig.update_traces(textinfo="value+percent")
        fig.add_annotation(
            text=f"<b>{fraud_percentage:.1f}%</b><br>fraud",
            showarrow=False, font=dict(size=20)
        )
        st.plotly_chart(style(fig, 420), use_container_width=True)

    with right:
        fig = px.histogram(
            df,
            x="fraud_probability",
            nbins=30,
            title="Fraud probability distribution",
            color_discrete_sequence=[VIOLET]
        )
        fig.add_vline(
            x=THRESHOLD, line_dash="dash", line_color=AMBER,
            annotation_text=f"threshold {THRESHOLD}",
            annotation_font_color=AMBER
        )
        fig.update_layout(
            xaxis_title="Predicted fraud probability",
            yaxis_title="Number of transactions"
        )
        st.plotly_chart(style(fig, 420), use_container_width=True)

    section("Top 10 highest-risk transactions", "RANKED")
    st.markdown(
        pred_table(df.nlargest(10, "fraud_probability")),
        unsafe_allow_html=True
    )


# ------------------------------------------
# TAB 3: MODEL SCORES (training / validation)
# ------------------------------------------

with tab_model:

    section("Training data", "LABELLED")

    t1, t2, t3, t4 = st.columns(4)
    t1.markdown(kpi("Training records", f"{TRAIN_ROWS:,}", "", CYAN), unsafe_allow_html=True)
    t2.markdown(kpi("Fraud cases", f"{TRAIN_FRAUD:,}", f"{TRAIN_FRAUD / TRAIN_ROWS * 100:.2f}% of data", RED), unsafe_allow_html=True)
    t3.markdown(kpi("Legitimate cases", f"{TRAIN_LEGIT:,}", "", GREEN), unsafe_allow_html=True)
    t4.markdown(kpi("Test records", f"{total:,}", "labels hidden", AMBER), unsafe_allow_html=True)

    section("Validation score", "5-FOLD OOF")

    g1, g2, g3, g4 = st.columns(4)
    g1.plotly_chart(gauge(PRECISION, "Precision", CYAN), use_container_width=True)
    g2.plotly_chart(gauge(RECALL, "Recall", VIOLET), use_container_width=True)
    g3.plotly_chart(gauge(F1, "F1 score", GREEN), use_container_width=True)
    g4.markdown(kpi("Threshold", f"{THRESHOLD}", "selected cut-off", AMBER),
                unsafe_allow_html=True)
    st.caption(
        "Pooled out-of-fold validation metrics, not in-sample training accuracy."
    )

    c_left, c_right = st.columns(2)

    with c_left:
        fig = px.imshow(
            [[TN, FP], [FN, TP]],
            x=["Predicted legit", "Predicted fraud"],
            y=["Actual legit", "Actual fraud"],
            text_auto=True,
            color_continuous_scale=[[0, "#0f1630"], [1, CYAN]],
            title="Confusion matrix (OOF)"
        )
        fig.update_layout(coloraxis_showscale=False)
        fig.update_traces(textfont_size=30)
        st.plotly_chart(style(fig, 400), use_container_width=True)
        st.caption("Rebuilt exactly from OOF precision, recall and class counts.")

    with c_right:
        fig = px.pie(
            pd.DataFrame({
                "Class": ["Legitimate", "Fraud"],
                "Rows": [TRAIN_LEGIT, TRAIN_FRAUD]
            }),
            names="Class", values="Rows", hole=0.65,
            title="Training label balance",
            color="Class",
            color_discrete_map={"Fraud": RED, "Legitimate": GREEN}
        )
        fig.update_traces(textinfo="value+percent")
        st.plotly_chart(style(fig, 400), use_container_width=True)

    # ---- model comparison ----
    section("Why CatBoost?", "MODEL COMPARISON")

    experiments = {
        "Algorithms (75:25 holdout)": pd.DataFrame({
            "Model": ["CatBoost", "LightGBM", "XGBoost"],
            "Precision": [0.2930, 0.2863, 0.2972],
            "Recall": [0.4124, 0.3351, 0.3247],
            "F1": [0.3426, 0.3088, 0.3103]
        }),
        "Class weights (holdout)": pd.DataFrame({
            "Model": ["None", "Balanced", "SqrtBalanced"],
            "Precision": [0.3610, 0.4061, 0.3682],
            "Recall": [0.3814, 0.3454, 0.3814],
            "F1": [0.3709, 0.3733, 0.3747]
        }),
        "Features (holdout)": pd.DataFrame({
            "Model": ["Original features", "Selected engineered features"],
            "Precision": [np.nan, np.nan],
            "Recall": [np.nan, np.nan],
            "F1": [0.3747, 0.3674]
        }),
        "Advanced models (5-fold OOF)": pd.DataFrame({
            "Model": ["EasyEnsemble", "CatBoost", "BalancedRandomForest", "ExtraTrees"],
            "Precision": [0.2819, 0.2721, 0.2293, 0.2274],
            "Recall": [0.4344, 0.4036, 0.5424, 0.4666],
            "F1": [0.3419, 0.3251, 0.3224, 0.3058]
        }),
    }

    choice = st.radio(
        "Experiment",
        list(experiments.keys()),
        horizontal=True,
        label_visibility="collapsed"
    )
    exp = experiments[choice]

    e_left, e_right = st.columns([3, 2])
    with e_left:
        st.plotly_chart(f1_bar(exp, "Model", choice), use_container_width=True)
    with e_right:
        st.dataframe(exp.round(4), use_container_width=True, hide_index=True)
    st.caption(
        "Each experiment is a separate run, so scores are compared only "
        "inside the same experiment."
    )

    # ---- tuning ----
    section("Hyperparameter tuning", "10 CONFIGURATIONS")

    tune = tuning.copy()
    tune["Setup"] = (
        "Config " + tune["Config"].astype(str)
        + " · depth " + tune["Depth"].astype(str)
        + " · " + tune["ClassWeight"].astype(str)
    )

    st.plotly_chart(
        f1_bar(tune, "Setup", "F1 score of every tuned configuration"),
        use_container_width=True
    )

    st.markdown("**Best configuration: depth 4 · learning rate 0.04 · L2 = 5 · SqrtBalanced**")

    fold_cols = st.columns(6)
    for i, it in enumerate(FOLD_ITERS):
        fold_cols[i].markdown(kpi(f"Fold {i + 1}", it, "best iterations", VIOLET),
                              unsafe_allow_html=True)
    fold_cols[5].markdown(
        kpi("Average", f"{sum(FOLD_ITERS) / len(FOLD_ITERS):.0f}", "iterations", CYAN),
        unsafe_allow_html=True
    )


# ------------------------------------------
# TAB 4: TRANSACTION EXPLORER
# ------------------------------------------

with tab_explore:

    section("🔍 Transaction explorer", "SEARCH · FILTER · EXPORT")

    st.caption(
        f"Explore all {total:,} model predictions. "
        "These are model classifications, not confirmed fraud cases."
    )

    f1c, f2c, f3c = st.columns([1, 1, 2])

    with f1c:
        status = st.selectbox("Prediction status", ["All", "Fraud", "Legitimate"])

    with f2c:
        search_id = st.text_input("Search transaction ID")

    with f3c:
        if "transaction_type" in df.columns:
            transaction_types = sorted(
                df["transaction_type"].dropna().astype(str).unique()
            )
            selected_types = st.multiselect(
                "Transaction type",
                transaction_types,
                default=transaction_types
            )
        else:
            selected_types = None

    filtered = df.copy()

    if status == "Fraud":
        filtered = filtered[filtered["predicted_fraud"] == 1]
    elif status == "Legitimate":
        filtered = filtered[filtered["predicted_fraud"] == 0]

    if search_id.strip():
        filtered = filtered[
            filtered["transaction_id"].astype(str).str.contains(
                search_id.strip(),
                case=False,
                na=False
            )
        ]

    if selected_types is not None:
        filtered = filtered[
            filtered["transaction_type"].astype(str).isin(selected_types)
        ]

    st.markdown(f"**{len(filtered):,} transactions found**")

    p1, p2 = st.columns(2)
    with p1:
        page_size = st.selectbox("Rows per page", [10, 25, 50, 100], index=1)

    total_pages = max(1, int(np.ceil(len(filtered) / page_size)))

    with p2:
        page = st.number_input(
            "Page", min_value=1, max_value=total_pages, value=1, step=1
        )

    start = (page - 1) * page_size
    end = start + page_size

    display_df = filtered.iloc[start:end].copy()

    display_df["prediction"] = display_df["predicted_fraud"].map(
        {1: "FRAUD", 0: "LEGITIMATE"}
    )

    display_df["fraud_probability"] = (
        display_df["fraud_probability"] * 100
    ).round(2)

    display_df = display_df.rename(columns={
        "fraud_probability": "fraud_probability_percent"
    })

    priority = ["transaction_id", "prediction", "fraud_probability_percent"]

    remaining = [
        c for c in display_df.columns
        if c not in priority + ["predicted_fraud"]
    ]

    display_df = display_df[priority + remaining]

    st.dataframe(
        display_df,
        use_container_width=True,
        hide_index=True,
        height=620
    )

    st.caption(f"Page {page} of {total_pages}")

    d1, d2 = st.columns(2)

    with d1:
        st.download_button(
            f"Download all {total:,} predictions",
            data=submission.to_csv(index=False).encode("utf-8"),
            file_name="predictions.csv",
            mime="text/csv",
            use_container_width=True,
            key="dl_all"
        )

    with d2:
        st.download_button(
            "Download filtered transactions",
            data=filtered.to_csv(index=False).encode("utf-8"),
            file_name="filtered_transactions.csv",
            mime="text/csv",
            use_container_width=True,
            key="dl_filtered"
        )


# ------------------------------------------
# TAB 5: MODEL INFO
# ------------------------------------------

with tab_info:

    section("🧠 Model information", "FINAL MODEL")

    m1, m2, m3, m4 = st.columns(4)
    m1.markdown(kpi("Algorithm", "CatBoost", "CatBoostClassifier", CYAN), unsafe_allow_html=True)
    m2.markdown(kpi("Training records", f"{TRAIN_ROWS:,}", "all labelled rows", VIOLET), unsafe_allow_html=True)
    m3.markdown(kpi("Decision threshold", f"{THRESHOLD}", "fraud if above", AMBER), unsafe_allow_html=True)
    m4.markdown(kpi("Prediction rows", f"{total:,}", "unseen transactions", GREEN), unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    n1, n2, n3, n4 = st.columns(4)
    n1.markdown(kpi("Tree depth", "4", "", CYAN), unsafe_allow_html=True)
    n2.markdown(kpi("Learning rate", "0.04", "", CYAN), unsafe_allow_html=True)
    n3.markdown(kpi("L2 regularization", "5", "", CYAN), unsafe_allow_html=True)
    n4.markdown(kpi("Class weights", "Sqrt", "SqrtBalanced", CYAN), unsafe_allow_html=True)

    section("How the system works", "PIPELINE")

    steps = [
        ("01", "Read", "Historical labelled transaction data"),
        ("02", "Clean", "Missing categorical values handled"),
        ("03", "Train", "CatBoost on all 8,000 labelled records"),
        ("04", "Score", "Fraud probability for 2,000 unseen rows"),
        ("05", "Threshold", "Selected cut-off decides fraud / legit"),
        ("06", "Export", "predictions.csv in the required format"),
    ]
    html = "".join(
        f'<div class="step"><div class="step-n">STEP {n}</div>'
        f'<div class="step-t">{t}</div><div class="step-d">{d}</div></div>'
        for n, t, d in steps
    )
    st.markdown(f'<div class="steps">{html}</div>', unsafe_allow_html=True)

    st.markdown(
        '<div class="warn"><b>Important:</b> the fraud predictions are not '
        'confirmed fraud labels. The hidden test-set F1 score is unknown '
        'until the organizer evaluates the submission.</div>',
        unsafe_allow_html=True
    )


# ==========================================
# FOOTER
# ==========================================

st.markdown(
    f'<div class="foot">{TEAM} · {MEMBER} · ZERO DAY · QuantumHack 2026 · '
    'Fraud Transaction Detection</div>',
    unsafe_allow_html=True
)