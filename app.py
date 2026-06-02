"""
app.py — Traffic Accident Severity Prediction Web App
Capstone Project — Group 45 (TechCrush Cohort 5)

Run:  python3 -m streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Traffic Accident Severity Predictor",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# CUSTOM CSS — Premium Dark Theme
# ─────────────────────────────────────────────
st.markdown("""
<style>
  /* ── Google Font ── */
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

  /* ── Global ── */
  html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
  }
  .stApp {
    background: linear-gradient(135deg, #0d1117 0%, #161b22 50%, #0d1117 100%);
    color: #e6edf3;
  }

  /* ── Hero Banner ── */
  .hero {
    background: linear-gradient(135deg, #1a1f35 0%, #0f2460 40%, #1a1035 100%);
    border: 1px solid #30363d;
    border-radius: 16px;
    padding: 2.5rem 3rem;
    margin-bottom: 2rem;
    position: relative;
    overflow: hidden;
  }
  .hero::before {
    content: "";
    position: absolute;
    top: -50%;
    left: -50%;
    width: 200%;
    height: 200%;
    background: radial-gradient(ellipse at center, rgba(88,166,255,0.08) 0%, transparent 70%);
    pointer-events: none;
  }
  .hero-title {
    font-size: 2.6rem;
    font-weight: 800;
    background: linear-gradient(90deg, #58a6ff, #a371f7, #f78166);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin: 0 0 0.5rem 0;
    line-height: 1.2;
  }
  .hero-subtitle {
    font-size: 1.05rem;
    color: #8b949e;
    margin: 0;
    font-weight: 400;
  }
  .hero-badge {
    display: inline-block;
    background: linear-gradient(90deg, #238636, #2ea043);
    color: #fff;
    padding: 0.25rem 0.75rem;
    border-radius: 20px;
    font-size: 0.78rem;
    font-weight: 600;
    margin-top: 1rem;
    letter-spacing: 0.5px;
  }

  /* ── Metric cards ── */
  .metric-card {
    background: linear-gradient(135deg, #161b22, #1c2128);
    border: 1px solid #30363d;
    border-radius: 12px;
    padding: 1.25rem 1.5rem;
    text-align: center;
    transition: transform 0.2s, box-shadow 0.2s;
  }
  .metric-card:hover {
    transform: translateY(-3px);
    box-shadow: 0 8px 24px rgba(88,166,255,0.15);
    border-color: #58a6ff;
  }
  .metric-value {
    font-size: 2rem;
    font-weight: 700;
    background: linear-gradient(90deg, #58a6ff, #a371f7);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
  }
  .metric-label {
    font-size: 0.82rem;
    color: #8b949e;
    margin-top: 0.3rem;
    font-weight: 500;
    text-transform: uppercase;
    letter-spacing: 0.8px;
  }

  /* ── Section headings ── */
  .section-title {
    font-size: 1.35rem;
    font-weight: 700;
    color: #58a6ff;
    border-left: 3px solid #58a6ff;
    padding-left: 0.75rem;
    margin: 1.5rem 0 1rem 0;
  }

  /* ── Prediction result box ── */
  .pred-box {
    background: linear-gradient(135deg, #0f2460, #1a1035);
    border: 2px solid #58a6ff;
    border-radius: 16px;
    padding: 2rem;
    text-align: center;
    margin: 1rem 0;
    box-shadow: 0 0 30px rgba(88,166,255,0.2);
  }
  .pred-label {
    font-size: 0.9rem;
    color: #8b949e;
    text-transform: uppercase;
    letter-spacing: 1px;
    margin-bottom: 0.5rem;
  }
  .pred-value {
    font-size: 3rem;
    font-weight: 800;
    background: linear-gradient(90deg, #58a6ff, #a371f7);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
  }
  .pred-confidence {
    font-size: 0.95rem;
    color: #3fb950;
    margin-top: 0.5rem;
    font-weight: 500;
  }

  /* ── Severity badges ── */
  .badge-Small    { background:#238636; }
  .badge-Compact  { background:#1f6feb; }
  .badge-Midsize  { background:#9e6a03; }
  .badge-Large    { background:#6e40c9; }
  .badge-Sporty   { background:#b91c1c; }
  .badge-Van      { background:#0e7490; }
  .severity-badge {
    display: inline-block;
    padding: 0.3rem 1rem;
    border-radius: 20px;
    color: white;
    font-size: 0.85rem;
    font-weight: 600;
    margin: 0.2rem;
  }

  /* ── Sidebar ── */
  [data-testid="stSidebar"] {
    background: linear-gradient(180deg, #161b22 0%, #0d1117 100%);
    border-right: 1px solid #30363d;
  }
  [data-testid="stSidebar"] .stSelectbox label,
  [data-testid="stSidebar"] .stSlider label {
    color: #c9d1d9 !important;
    font-size: 0.85rem !important;
  }

  /* ── Tabs ── */
  .stTabs [data-baseweb="tab-list"] {
    background: #161b22;
    border-radius: 8px;
    padding: 4px;
    gap: 4px;
    border: 1px solid #30363d;
  }
  .stTabs [data-baseweb="tab"] {
    background: transparent;
    color: #8b949e;
    border-radius: 6px;
    font-weight: 500;
    padding: 0.5rem 1.2rem;
  }
  .stTabs [aria-selected="true"] {
    background: linear-gradient(90deg, #1f6feb, #58a6ff) !important;
    color: white !important;
  }

  /* ── Charts container ── */
  .chart-container {
    background: #161b22;
    border: 1px solid #30363d;
    border-radius: 12px;
    padding: 1rem;
  }

  /* ── Info box ── */
  .info-box {
    background: rgba(31,111,235,0.1);
    border: 1px solid #1f6feb;
    border-radius: 8px;
    padding: 1rem;
    font-size: 0.88rem;
    color: #79c0ff;
    margin: 0.5rem 0;
  }

  /* ── Model comparison table ── */
  .model-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 0.75rem 1rem;
    border-radius: 8px;
    margin: 0.4rem 0;
    background: #161b22;
    border: 1px solid #30363d;
    transition: border-color 0.2s;
  }
  .model-row.best {
    border-color: #3fb950;
    background: rgba(63,185,80,0.06);
  }
  .model-name { font-weight: 600; color: #e6edf3; }
  .model-acc  { font-weight: 700; color: #3fb950; font-size: 1.1rem; }
  .model-badge-best {
    background: #238636;
    color: white;
    padding: 0.15rem 0.6rem;
    border-radius: 12px;
    font-size: 0.72rem;
    font-weight: 600;
  }

  /* ── Hide Streamlit branding ── */
  #MainMenu, footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# LOAD ARTEFACTS
# ─────────────────────────────────────────────
@st.cache_resource
def load_models():
    try:
        model    = joblib.load("models/severity_model.pkl")
        scaler   = joblib.load("models/scaler.pkl")
        encoders = joblib.load("models/encoders.pkl")
        le_tgt   = joblib.load("models/label_encoder_target.pkl")
        opts     = joblib.load("models/options.pkl")
        return model, scaler, encoders, le_tgt, opts
    except FileNotFoundError:
        return None, None, None, None, None

model, scaler, encoders, le_target, opts = load_models()

# ─────────────────────────────────────────────
# LOAD DATASET (for EDA)
# ─────────────────────────────────────────────
@st.cache_data
def load_data():
    try:
        df = pd.read_csv("Cars93_miss.csv")
        df.rename(columns={"Type": "Severity"}, inplace=True)
        drop_cols = ["Manufacturer", "Model", "Make"]
        df = df.drop(columns=[c for c in drop_cols if c in df.columns])
        num_cols = df.select_dtypes(include=[np.number]).columns
        cat_cols = df.select_dtypes(include=["object"]).columns
        if "Severity" in cat_cols:
            cat_cols = cat_cols.drop("Severity")
        df[num_cols] = df[num_cols].fillna(df[num_cols].median())
        df[cat_cols] = df[cat_cols].ffill()
        df.dropna(inplace=True)
        return df
    except Exception:
        return None

df = load_data()

# ─────────────────────────────────────────────
# HERO BANNER
# ─────────────────────────────────────────────
st.markdown("""
<div class="hero">
  <p class="hero-title">🚦 Traffic Accident Severity Predictor</p>
  <p class="hero-subtitle">
    Machine Learning · Cars93 Dataset · UCI Repository
  </p>
  <span class="hero-badge">🎓 Capstone Project · Group 45 · TechCrush Cohort 5</span>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# CHECK MODELS LOADED
# ─────────────────────────────────────────────
if model is None:
    st.error(
        "⚠️ Models not found! Please run `python3 train.py` first to generate the model files."
    )
    st.code("python3 train.py", language="bash")
    st.stop()

# ─────────────────────────────────────────────
# SIDEBAR — INPUT CONTROLS
# ─────────────────────────────────────────────
st.sidebar.markdown("## 🎛️ Vehicle Parameters")
st.sidebar.markdown("Adjust the vehicle features below to predict the accident severity category.")
st.sidebar.markdown("---")

num_ranges = opts.get("num_ranges", {})
cat_options = opts.get("cat_options", {})
num_cols = opts.get("num_cols", [])
cat_cols = opts.get("cat_cols", [])

user_inputs = {}

# Numeric sliders
if num_cols:
    st.sidebar.markdown("### 📊 Numeric Features")
    for col in num_cols:
        r = num_ranges.get(col, {"min": 0.0, "max": 100.0, "median": 50.0})
        col_min  = float(r["min"])
        col_max  = float(r["max"])
        col_def  = float(r["median"])
        step_val = round((col_max - col_min) / 100, 2) if col_max != col_min else 0.1
        # Use integer steps for clearly integer-valued features
        if col in ["Passengers", "Cylinders"]:
            user_inputs[col] = float(st.sidebar.slider(
                col, int(col_min), int(col_max), int(col_def), step=1
            ))
        else:
            user_inputs[col] = st.sidebar.slider(
                col, col_min, col_max, col_def, step=step_val
            )

# Categorical dropdowns
if cat_cols:
    st.sidebar.markdown("### 🗂️ Categorical Features")
    for col in cat_cols:
        options_list = cat_options.get(col, [])
        user_inputs[col] = st.sidebar.selectbox(col, options=options_list, key=f"sel_{col}")

st.sidebar.markdown("---")

# ─────────────────────────────────────────────
# TABS
# ─────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["🔮 Predict Severity", "📊 Explore Data (EDA)", "🤖 Model Insights"])

# ══════════════════════════════════════════════
# TAB 1 — PREDICT
# ══════════════════════════════════════════════
with tab1:
    st.markdown('<div class="section-title">🚗 Vehicle Feature Summary</div>', unsafe_allow_html=True)

    # Show current inputs as a mini summary
    c1, c2, c3, c4 = st.columns(4)
    input_items = list(user_inputs.items())
    per_col = (len(input_items) + 3) // 4
    for i, col in enumerate([c1, c2, c3, c4]):
        chunk = input_items[i*per_col:(i+1)*per_col]
        for k, v in chunk:
            col.metric(k.replace(".", " "), f"{v}" if isinstance(v, str) else f"{v:.1f}")

    st.markdown("---")
    st.markdown('<div class="section-title">🎯 Prediction</div>', unsafe_allow_html=True)

    if st.button("🚀 Predict Severity Category", use_container_width=True, type="primary"):
        # Build input row
        feature_cols = opts.get("feature_cols", [])
        row = []
        for col in feature_cols:
            if col in cat_cols:
                le = encoders[col]
                val = user_inputs.get(col, le.classes_[0])
                encoded = le.transform([str(val)])[0]
                row.append(float(encoded))
            else:
                row.append(float(user_inputs.get(col, 0.0)))

        row_arr = np.array([row])
        # Scale numeric part
        row_arr[:, :len(num_cols)] = scaler.transform(row_arr[:, :len(num_cols)])

        # Predict
        pred_encoded = model.predict(row_arr)[0]
        pred_label = le_target.inverse_transform([pred_encoded])[0]

        # Confidence (if available)
        confidence_html = ""
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(row_arr)[0]
            confidence = proba[pred_encoded] * 100
            confidence_html = f'<div class="pred-confidence">Confidence: {confidence:.1f}%</div>'

        st.markdown(f"""
        <div class="pred-box">
          <div class="pred-label">Predicted Severity Category</div>
          <div class="pred-value">{pred_label}</div>
          {confidence_html}
        </div>
        """, unsafe_allow_html=True)

        # Probability breakdown
        if hasattr(model, "predict_proba"):
            classes = le_target.classes_
            probabilities = model.predict_proba(row_arr)[0]
            prob_df = pd.DataFrame({
                "Category": classes,
                "Probability (%)": (probabilities * 100).round(2)
            }).sort_values("Probability (%)", ascending=False)

            st.markdown('<div class="section-title">📈 Probability Breakdown</div>', unsafe_allow_html=True)

            colors_map = {
                "Small":   "#238636",
                "Compact": "#1f6feb",
                "Midsize": "#9e6a03",
                "Large":   "#6e40c9",
                "Sporty":  "#b91c1c",
                "Van":     "#0e7490",
            }

            fig, ax = plt.subplots(figsize=(8, 3))
            fig.patch.set_facecolor("#161b22")
            ax.set_facecolor("#161b22")

            bar_colors = [colors_map.get(c, "#58a6ff") for c in prob_df["Category"]]
            bars = ax.barh(
                prob_df["Category"],
                prob_df["Probability (%)"],
                color=bar_colors,
                edgecolor="none",
                height=0.6
            )
            for bar in bars:
                w = bar.get_width()
                ax.text(
                    w + 0.5, bar.get_y() + bar.get_height() / 2,
                    f"{w:.1f}%", va="center", ha="left",
                    color="#e6edf3", fontsize=9, fontweight="600"
                )
            ax.set_xlabel("Probability (%)", color="#8b949e", fontsize=9)
            ax.tick_params(colors="#c9d1d9", labelsize=9)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.spines["bottom"].set_color("#30363d")
            ax.spines["left"].set_color("#30363d")
            ax.set_xlim(0, 105)
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()
    else:
        st.markdown("""
        <div class="info-box">
          👈 Adjust the vehicle parameters in the <strong>sidebar</strong>, then click
          <strong>"Predict Severity Category"</strong> to get the prediction.
        </div>
        """, unsafe_allow_html=True)

        # Show severity class legend
        st.markdown('<div class="section-title">📋 Severity Categories Explained</div>', unsafe_allow_html=True)
        severity_info = {
            "Small":   ("🟢", "Small compact cars — typically lighter vehicles"),
            "Compact": ("🔵", "Standard compact sedans and hatchbacks"),
            "Midsize": ("🟡", "Medium-sized family vehicles"),
            "Large":   ("🟣", "Large sedans and full-size vehicles"),
            "Sporty":  ("🔴", "Performance-oriented sports cars"),
            "Van":     ("🩵", "Vans and multi-purpose vehicles"),
        }
        cols = st.columns(3)
        for i, (sev, (emoji, desc)) in enumerate(severity_info.items()):
            with cols[i % 3]:
                st.markdown(f"""
                <div class="metric-card" style="text-align:left;margin-bottom:0.75rem;">
                  <div style="font-size:1.4rem">{emoji}</div>
                  <div style="font-weight:700;color:#e6edf3;font-size:1rem">{sev}</div>
                  <div style="color:#8b949e;font-size:0.8rem;margin-top:0.2rem">{desc}</div>
                </div>
                """, unsafe_allow_html=True)

# ══════════════════════════════════════════════
# TAB 2 — EDA
# ══════════════════════════════════════════════
with tab2:
    if df is None:
        st.error("Dataset not found. Please ensure Cars93_miss.csv is in the project directory.")
    else:
        st.markdown('<div class="section-title">📊 Dataset Overview</div>', unsafe_allow_html=True)

        # Quick stats
        col1, col2, col3, col4 = st.columns(4)
        col1.markdown(f'<div class="metric-card"><div class="metric-value">{len(df)}</div><div class="metric-label">Total Records</div></div>', unsafe_allow_html=True)
        col2.markdown(f'<div class="metric-card"><div class="metric-value">{df.shape[1]}</div><div class="metric-label">Features</div></div>', unsafe_allow_html=True)
        col3.markdown(f'<div class="metric-card"><div class="metric-value">{df["Severity"].nunique()}</div><div class="metric-label">Classes</div></div>', unsafe_allow_html=True)
        col4.markdown(f'<div class="metric-card"><div class="metric-value">{df.isnull().sum().sum()}</div><div class="metric-label">Missing Values</div></div>', unsafe_allow_html=True)

        st.markdown("")

        # ── Severity Distribution Chart ──
        st.markdown('<div class="section-title">📊 Distribution of Severity Categories</div>', unsafe_allow_html=True)

        fig1, ax1 = plt.subplots(figsize=(10, 4))
        fig1.patch.set_facecolor("#161b22")
        ax1.set_facecolor("#161b22")

        severity_counts = df["Severity"].value_counts()
        palette = ["#238636", "#1f6feb", "#9e6a03", "#6e40c9", "#b91c1c", "#0e7490"]
        bars = ax1.bar(
            severity_counts.index,
            severity_counts.values,
            color=palette[:len(severity_counts)],
            edgecolor="none",
            width=0.6
        )
        for bar in bars:
            h = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2, h + 0.3,
                str(int(h)), ha="center", va="bottom",
                color="#e6edf3", fontsize=11, fontweight="600"
            )
        ax1.set_xlabel("Severity Category", color="#8b949e", fontsize=10)
        ax1.set_ylabel("Count", color="#8b949e", fontsize=10)
        ax1.set_title("Distribution of Accident Severity Levels", color="#e6edf3", fontsize=13, fontweight="600", pad=12)
        ax1.tick_params(colors="#c9d1d9", labelsize=10)
        ax1.spines["top"].set_visible(False)
        ax1.spines["right"].set_visible(False)
        ax1.spines["bottom"].set_color("#30363d")
        ax1.spines["left"].set_color("#30363d")
        plt.tight_layout()
        st.pyplot(fig1)
        plt.close()

        # ── Correlation Heatmap ──
        st.markdown('<div class="section-title">🌡️ Correlation Heatmap</div>', unsafe_allow_html=True)

        fig2, ax2 = plt.subplots(figsize=(12, 8))
        fig2.patch.set_facecolor("#161b22")
        ax2.set_facecolor("#161b22")

        corr = df.corr(numeric_only=True)
        mask = np.triu(np.ones_like(corr, dtype=bool))
        sns.heatmap(
            corr,
            ax=ax2,
            annot=True,
            fmt=".2f",
            cmap="coolwarm",
            mask=mask,
            linewidths=0.5,
            linecolor="#0d1117",
            annot_kws={"size": 7},
            cbar_kws={"shrink": 0.8},
        )
        ax2.set_title("Correlation Heatmap of Vehicle Features", color="#e6edf3", fontsize=13, fontweight="600", pad=12)
        ax2.tick_params(colors="#c9d1d9", labelsize=8)
        plt.tight_layout()
        st.pyplot(fig2)
        plt.close()

        # ── Numeric Feature Distributions ──
        st.markdown('<div class="section-title">📈 Feature Distributions by Severity</div>', unsafe_allow_html=True)

        num_feature_sel = st.selectbox(
            "Select a numeric feature to explore:",
            options=df.select_dtypes(include=[np.number]).columns.tolist(),
            index=0,
            key="eda_feature_sel"
        )

        fig3, ax3 = plt.subplots(figsize=(10, 4))
        fig3.patch.set_facecolor("#161b22")
        ax3.set_facecolor("#161b22")

        palette_dict = {
            "Small":   "#238636",
            "Compact": "#1f6feb",
            "Midsize": "#9e6a03",
            "Large":   "#6e40c9",
            "Sporty":  "#b91c1c",
            "Van":     "#0e7490",
        }
        for sev, color in palette_dict.items():
            subset = df[df["Severity"] == sev][num_feature_sel].dropna()
            if len(subset) > 1:
                subset.plot.kde(ax=ax3, label=sev, color=color, linewidth=2)

        ax3.set_xlabel(num_feature_sel.replace(".", " "), color="#8b949e", fontsize=10)
        ax3.set_ylabel("Density", color="#8b949e", fontsize=10)
        ax3.set_title(f"Distribution of {num_feature_sel} by Severity", color="#e6edf3", fontsize=13, fontweight="600", pad=12)
        ax3.tick_params(colors="#c9d1d9", labelsize=9)
        ax3.spines["top"].set_visible(False)
        ax3.spines["right"].set_visible(False)
        ax3.spines["bottom"].set_color("#30363d")
        ax3.spines["left"].set_color("#30363d")
        ax3.legend(fontsize=9, framealpha=0.2, labelcolor="#e6edf3")
        plt.tight_layout()
        st.pyplot(fig3)
        plt.close()

        # ── Raw data sample ──
        with st.expander("🗃️ View Sample Data (first 10 rows)"):
            st.dataframe(
                df.head(10),
                use_container_width=True,
            )

# ══════════════════════════════════════════════
# TAB 3 — MODEL INSIGHTS
# ══════════════════════════════════════════════
with tab3:
    model_results = opts.get("model_results", {})
    best_name = opts.get("best_model_name", "Random Forest")

    st.markdown('<div class="section-title">🏆 Model Comparison</div>', unsafe_allow_html=True)

    for name, acc in sorted(model_results.items(), key=lambda x: x[1], reverse=True):
        is_best = name == best_name
        badge_html = '<span class="model-badge-best">★ Best</span>' if is_best else ""
        row_class = "model-row best" if is_best else "model-row"
        st.markdown(f"""
        <div class="{row_class}">
          <span class="model-name">{name} {badge_html}</span>
          <span class="model-acc">{acc*100:.2f}%</span>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("")

    # Bar chart of model accuracies
    st.markdown('<div class="section-title">📊 Accuracy Chart</div>', unsafe_allow_html=True)

    fig4, ax4 = plt.subplots(figsize=(8, 3.5))
    fig4.patch.set_facecolor("#161b22")
    ax4.set_facecolor("#161b22")

    names = list(model_results.keys())
    accs  = [model_results[n] * 100 for n in names]
    bar_cols_m = ["#3fb950" if n == best_name else "#58a6ff" for n in names]
    bars_m = ax4.barh(names, accs, color=bar_cols_m, edgecolor="none", height=0.5)
    for bar in bars_m:
        w = bar.get_width()
        ax4.text(
            w + 0.3, bar.get_y() + bar.get_height() / 2,
            f"{w:.2f}%", va="center", ha="left",
            color="#e6edf3", fontsize=9, fontweight="600"
        )
    ax4.set_xlabel("Accuracy (%)", color="#8b949e", fontsize=9)
    ax4.tick_params(colors="#c9d1d9", labelsize=9)
    ax4.spines["top"].set_visible(False)
    ax4.spines["right"].set_visible(False)
    ax4.spines["bottom"].set_color("#30363d")
    ax4.spines["left"].set_color("#30363d")
    ax4.set_xlim(0, 115)
    plt.tight_layout()
    st.pyplot(fig4)
    plt.close()

    # ── About the Models ──
    st.markdown('<div class="section-title">📖 About the Models</div>', unsafe_allow_html=True)

    model_descriptions = {
        "Logistic Regression": {
            "icon": "📐",
            "desc": "A classic linear classifier that models the probability of each severity class. Works well when classes are linearly separable. Fast to train and easy to interpret.",
            "pros": ["Fast training", "Interpretable", "Low memory"],
            "cons": ["Linear boundaries only", "Struggles with complex patterns"],
        },
        "Random Forest": {
            "icon": "🌳",
            "desc": "An ensemble of 300 decision trees. Each tree votes on the class, and the majority wins. Robust to outliers and handles missing values well.",
            "pros": ["High accuracy", "Handles non-linearity", "Feature importance"],
            "cons": ["Slower training", "Less interpretable"],
        },
        "MLP Neural Network": {
            "icon": "🧠",
            "desc": "A multi-layer perceptron with two hidden layers (100 and 50 neurons). Learns complex non-linear patterns through backpropagation.",
            "pros": ["Captures complex patterns", "Flexible architecture"],
            "cons": ["Needs more data", "Harder to tune"],
        },
    }

    for name, info in model_descriptions.items():
        with st.expander(f"{info['icon']} {name}"):
            st.write(info["desc"])
            col_p, col_c = st.columns(2)
            with col_p:
                st.markdown("**✅ Pros**")
                for p in info["pros"]:
                    st.markdown(f"- {p}")
            with col_c:
                st.markdown("**⚠️ Cons**")
                for c in info["cons"]:
                    st.markdown(f"- {c}")

    # ── Feature importance (if RF) ──
    if hasattr(model, "feature_importances_") and opts.get("feature_cols"):
        st.markdown('<div class="section-title">🎯 Feature Importance (Random Forest)</div>', unsafe_allow_html=True)

        feature_names = opts["feature_cols"]
        importances = model.feature_importances_
        fi_df = pd.DataFrame({
            "Feature": feature_names,
            "Importance": importances
        }).sort_values("Importance", ascending=True).tail(15)

        fig5, ax5 = plt.subplots(figsize=(8, 5))
        fig5.patch.set_facecolor("#161b22")
        ax5.set_facecolor("#161b22")

        gradient_colors = plt.cm.Blues(np.linspace(0.3, 0.9, len(fi_df)))
        ax5.barh(fi_df["Feature"], fi_df["Importance"], color=gradient_colors, edgecolor="none", height=0.6)
        ax5.set_xlabel("Importance", color="#8b949e", fontsize=9)
        ax5.set_title("Top 15 Feature Importances", color="#e6edf3", fontsize=12, fontweight="600", pad=10)
        ax5.tick_params(colors="#c9d1d9", labelsize=8)
        ax5.spines["top"].set_visible(False)
        ax5.spines["right"].set_visible(False)
        ax5.spines["bottom"].set_color("#30363d")
        ax5.spines["left"].set_color("#30363d")
        plt.tight_layout()
        st.pyplot(fig5)
        plt.close()

    # ── Pipeline info ──
    st.markdown('<div class="section-title">🔧 Data Pipeline</div>', unsafe_allow_html=True)
    st.markdown("""
    <div class="info-box">
      <strong>Preprocessing steps (mirrors Colab notebook):</strong><br>
      1. Load <code>Cars93_miss.csv</code> — rename <code>Type</code> → <code>Severity</code><br>
      2. Drop identifier columns: <code>Manufacturer</code>, <code>Model</code>, <code>Make</code><br>
      3. Fill numeric NaN with <strong>median</strong> · Fill categorical NaN with <strong>forward-fill</strong><br>
      4. Encode categorical columns with <strong>LabelEncoder</strong> (one per column)<br>
      5. Scale numeric columns with <strong>StandardScaler</strong><br>
      6. 80 / 20 train–test split (stratified, random_state=42)
    </div>
    """, unsafe_allow_html=True)

# ─────────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────────
st.markdown("---")
st.markdown("""
<div style="text-align:center;color:#8b949e;font-size:0.82rem;padding:1rem 0;">
  🚦 <strong>Traffic Accident Severity Predictor</strong> ·
  Capstone Project · Group 45 · TechCrush Cohort 5 ·
  Dataset: UCI Cars93 (adapted)
</div>
""", unsafe_allow_html=True)
