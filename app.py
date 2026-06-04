"""
app.py  —  MediCost AI Insurance Predictor
Run: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ─────────────────────────────────────────
# PAGE CONFIG  (must be first Streamlit call)
# ─────────────────────────────────────────
st.set_page_config(
    page_title="MediCost AI",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────
# STYLING — clean white background
# ─────────────────────────────────────────
st.markdown("""
<style>
/* ── white canvas ── */
html, body,
[data-testid="stApp"],
[data-testid="stAppViewContainer"],
.main, .block-container {
    background: #ffffff !important;
}
[data-testid="stSidebar"] {
    background: #f8fafc !important;
    border-right: 1px solid #e2e8f0 !important;
}
[data-testid="stSidebar"] .block-container { background: #f8fafc !important; }

/* ── typography ── */
h1,h2,h3,h4 { color:#0f172a !important; font-weight:700 !important; letter-spacing:-0.3px; }
p, label, div { color:#334155; font-size:14px; }

/* ── primary button ── */
.stButton > button {
    background:#1d4ed8 !important;
    color:#ffffff !important;
    border:none !important;
    border-radius:10px !important;
    padding:13px 0 !important;
    font-size:16px !important;
    font-weight:600 !important;
    width:100% !important;
    letter-spacing:0.2px;
    transition:background .15s;
}
.stButton > button:hover { background:#1e40af !important; }
.stButton > button:active { background:#1e3a8a !important; }

/* ── inputs ── */
input[type="number"],
.stSelectbox div[data-baseweb="select"] > div {
    border-radius:8px !important;
    border:1.5px solid #e2e8f0 !important;
    background:#ffffff !important;
    font-size:14px !important;
}
input[type="number"]:focus,
.stSelectbox div[data-baseweb="select"] > div:focus-within {
    border-color:#1d4ed8 !important;
    box-shadow:0 0 0 3px rgba(29,78,216,.12) !important;
}

/* ── expanders ── */
[data-testid="stExpander"] {
    border:1px solid #e2e8f0 !important;
    border-radius:12px !important;
    background:#ffffff !important;
    overflow:hidden;
}
[data-testid="stExpander"] summary {
    background:#f8fafc !important;
    font-weight:600 !important;
    font-size:14px !important;
}

/* ── metric cards ── */
.mcard {
    background:#ffffff;
    border:1px solid #e2e8f0;
    border-radius:14px;
    padding:18px 20px;
    text-align:center;
    height:100%;
}
.mcard-label {
    font-size:11px;
    color:#94a3b8;
    text-transform:uppercase;
    letter-spacing:.7px;
    margin-bottom:6px;
    font-weight:600;
}
.mcard-value {
    font-size:26px;
    font-weight:700;
    color:#0f172a;
    line-height:1.1;
    margin-bottom:4px;
}
.mcard-sub { font-size:12px; color:#94a3b8; }

/* ── badges ── */
.badge {
    display:inline-block;
    padding:4px 12px;
    border-radius:20px;
    font-size:12px;
    font-weight:600;
    letter-spacing:.3px;
}
.badge-high { background:#fef2f2; color:#b91c1c; border:1px solid #fca5a5; }
.badge-med  { background:#fffbeb; color:#92400e; border:1px solid #fcd34d; }
.badge-low  { background:#f0fdf4; color:#15803d; border:1px solid #86efac; }

/* ── summary total card ── */
.total-card {
    background:#1d4ed8;
    border-radius:16px;
    padding:28px 32px;
    text-align:center;
    color:#ffffff;
}
.total-label { font-size:12px; opacity:.75; text-transform:uppercase; letter-spacing:.8px; margin-bottom:8px; }
.total-value { font-size:36px; font-weight:800; letter-spacing:-1px; }
.total-sub   { font-size:14px; opacity:.7; margin-top:6px; }

/* ── divider ── */
hr { border:none; border-top:1px solid #e2e8f0 !important; margin:24px 0 !important; }

/* ── sidebar labels ── */
[data-testid="stSidebar"] label { font-size:12px !important; color:#64748b !important; font-weight:600 !important; }

/* ── caption ── */
.stCaption { color:#94a3b8 !important; font-size:12px !important; }

/* ── number input label ── */
.stNumberInput label, .stSelectbox label { font-size:13px !important; font-weight:500 !important; color:#475569 !important; }

/* ── step header ── */
.step-header {
    font-size:13px;
    font-weight:700;
    color:#1d4ed8;
    text-transform:uppercase;
    letter-spacing:.6px;
    margin-bottom:4px;
}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────
# FEATURE ENGINEERING — MUST EXACTLY MATCH train_model.py
# ─────────────────────────────────────────
def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["smoker_bmi"]    = df["smoker"]   * df["bmi"]
    df["smoker_age"]    = df["smoker"]   * df["age"]
    df["diabetic_bmi"]  = df["diabetic"] * df["bmi"]
    df["obese"]         = (df["bmi"] >= 30).astype(int)
    df["obese_smoker"]  = df["obese"]   * df["smoker"]
    df["senior"]        = (df["age"] >= 50).astype(int)
    df["senior_smoker"] = df["senior"]  * df["smoker"]
    df["age_bmi_norm"]  = (df["age"] * df["bmi"]) / 1000.0
    return df


# ─────────────────────────────────────────
# LOAD ARTEFACTS  (cached per session)
# ─────────────────────────────────────────
@st.cache_resource(show_spinner="Loading AI model …")
def load_artefacts():
    pipeline      = joblib.load("models/model.pkl")
    explainer     = joblib.load("models/explainer.pkl")
    feature_names = joblib.load("models/feature_names.pkl")
    return pipeline, explainer, feature_names

pipeline, explainer, feature_names = load_artefacts()


# ─────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────
DISCOUNT_MAP = {1:0, 2:.03, 3:.06, 4:.09, 5:.12, 6:.15, 7:.18, 8:.21}

def risk_label_html(smoker, bmi, diabetic, age):
    score = smoker*3 + (1 if bmi>=30 else 0) + diabetic + (1 if age>=50 else 0)
    if score >= 4:
        return '<span class="badge badge-high">High risk</span>'
    if score >= 2:
        return '<span class="badge badge-med">Medium risk</span>'
    return '<span class="badge badge-low">Low risk</span>'

def bmi_category(bmi):
    if bmi < 18.5: return "Underweight", "#f59e0b"
    if bmi < 25.0: return "Healthy",     "#16a34a"
    if bmi < 30.0: return "Overweight",  "#d97706"
    return "Obese",                      "#dc2626"

def predict_member(member: dict):
    df_m   = pd.DataFrame([member])
    df_m   = add_features(df_m)
    premium = max(0.0, pipeline.predict(df_m)[0])
    X_proc  = pipeline.named_steps["preprocess"].transform(df_m)
    sv      = explainer.shap_values(X_proc)[0]
    return premium, sv, X_proc[0]

def shap_figure(sv, raw_data, fname_list):
    """Build clean top-5 SHAP waterfall figure."""
    abs_v   = np.abs(sv)
    top_idx = np.argsort(abs_v)[::-1][:5]

    shap_exp = shap.Explanation(
        values        = sv[top_idx],
        base_values   = float(explainer.expected_value),
        data          = raw_data[top_idx],
        feature_names = [fname_list[i] for i in top_idx],
    )

    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor":   "white",
        "axes.edgecolor":   "#e2e8f0",
        "grid.color":       "#f8fafc",
        "text.color":       "#1e293b",
        "xtick.color":      "#64748b",
        "ytick.color":      "#0f172a",
        "font.family":      "sans-serif",
        "font.size":        11,
    })
    fig, _ = plt.subplots(figsize=(8.5, 3.8))
    shap.waterfall_plot(shap_exp, show=False)
    plt.tight_layout(pad=1.2)
    return fig


# ─────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Policy settings")
    st.markdown("---")
    tax_pct  = st.slider("GST / Tax (%)", 0.0, 18.0, 5.0, 0.5,
                         help="Applied after family discount")
    usd_rate = st.number_input("Exchange rate  1 USD = ₹", value=83, min_value=50, max_value=150)
    st.markdown("---")
    st.markdown("""
**Model architecture**
- Stacking: RF + XGBoost + GBM
- Meta-learner: Ridge
- CV folds: 5

**Feature engineering**
- smoker × bmi interaction
- smoker × age interaction  
- obese_smoker flag
- senior_smoker flag
- age_bmi normalised
""")


# ─────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────
st.markdown("""
<div style="text-align:center;padding:28px 0 4px;">
  <div style="font-size:34px;font-weight:800;color:#0f172a;letter-spacing:-1px;">
    🏥 Smart Medical Insurance Premium Prediction
  </div>
  <div style="font-size:15px;color:#64748b;margin-top:6px;">
    Precision insurance premium prediction · Stacking ensemble + SHAP explainability
  </div>
</div>
""", unsafe_allow_html=True)
st.markdown("---")


# ─────────────────────────────────────────
# FAMILY CONFIG
# ─────────────────────────────────────────
cfg_c1, cfg_c2 = st.columns(2)
with cfg_c1:
    n_members = st.number_input("Number of family members", 1, 8, 1,
                                help="Each member is assessed individually")
with cfg_c2:
    region = st.selectbox("Region", ["southeast", "southwest", "northwest", "northeast"])

st.markdown("<br>", unsafe_allow_html=True)
st.markdown("### 👥 Member details")


# ─────────────────────────────────────────
# MEMBER INPUT FORMS
# ─────────────────────────────────────────
members = []
form_errors = []

for i in range(1, n_members + 1):
    with st.expander(f"Member {i}", expanded=True):

        c1, c2, c3 = st.columns(3)

        with c1:
            age      = st.number_input("Age",         1,   100, 30, key=f"age{i}")
            gender   = st.selectbox("Gender", ["male", "female"], key=f"gen{i}")
            children = st.number_input("Children",    0,     5,  0, key=f"ch{i}",
                                       help="Number of dependants")

        with c2:
            height = st.number_input("Height (cm)", 100, 220, 170, key=f"ht{i}")
            weight = st.number_input("Weight (kg)",  30, 200,  70, key=f"wt{i}")
            bp     = st.number_input("Blood pressure", 60, 200, 90, key=f"bp{i}",
                                     help="Systolic BP in mmHg")

        with c3:
            smoker   = st.selectbox("Smoker",   ["No", "Yes"], key=f"sm{i}")
            diabetic = st.selectbox("Diabetic", ["No", "Yes"], key=f"db{i}")

        # Compute BMI
        bmi = weight / ((height / 100) ** 2)
        bmi_cat, bmi_color = bmi_category(bmi)

        if bmi < 10 or bmi > 80:
            st.error(f"BMI {bmi:.1f} is not realistic — please check height/weight.")
            form_errors.append(i)
        else:
            st.markdown(
                f"<span style='font-size:13px;color:#64748b;'>BMI: </span>"
                f"<span style='font-size:14px;font-weight:700;color:{bmi_color};'>"
                f"{bmi:.1f} — {bmi_cat}</span>",
                unsafe_allow_html=True,
            )

        members.append({
            "age":           age,
            "gender":        gender.lower(),
            "bmi":           round(bmi, 4),
            "bloodpressure": bp,
            "diabetic":      1 if diabetic == "Yes" else 0,
            "children":      children,
            "smoker":        1 if smoker   == "Yes" else 0,
            "region":        region,
        })


# ─────────────────────────────────────────
# PREDICT BUTTON
# ─────────────────────────────────────────
st.markdown("<br>", unsafe_allow_html=True)
run = st.button("🔮 Calculate insurance premiums", use_container_width=True)

if run:
    if form_errors:
        st.error(f"Invalid BMI for member(s): {form_errors}. Please correct height/weight.")
        st.stop()

    st.markdown("---")
    st.markdown("## Results")

    all_premiums = []

    for idx, member in enumerate(members, 1):

        premium, sv, raw_data = predict_member(member)
        all_premiums.append(premium)

        st.markdown(f"### Member {idx}")

        # ── metric cards ──
        mc1, mc2, mc3, mc4 = st.columns(4)
        bmi_cat_str, bmi_col = bmi_category(member["bmi"])

        with mc1:
            st.markdown(f"""
            <div class="mcard">
              <div class="mcard-label">Predicted premium</div>
              <div class="mcard-value">₹{premium:,.0f}</div>
              <div class="mcard-sub">${premium/usd_rate:,.0f} USD</div>
            </div>""", unsafe_allow_html=True)

        with mc2:
            st.markdown(f"""
            <div class="mcard">
              <div class="mcard-label">BMI</div>
              <div class="mcard-value" style="color:{bmi_col};">{member['bmi']:.1f}</div>
              <div class="mcard-sub">{bmi_cat_str}</div>
            </div>""", unsafe_allow_html=True)

        with mc3:
            smoke_txt = "Yes ⚠️" if member["smoker"] else "No ✓"
            smoke_col = "#dc2626" if member["smoker"] else "#16a34a"
            st.markdown(f"""
            <div class="mcard">
              <div class="mcard-label">Smoker</div>
              <div class="mcard-value" style="color:{smoke_col};font-size:20px;">{smoke_txt}</div>
              <div class="mcard-sub">{'Major cost driver' if member['smoker'] else 'No smoking premium'}</div>
            </div>""", unsafe_allow_html=True)

        with mc4:
            st.markdown(f"""
            <div class="mcard">
              <div class="mcard-label">Risk profile</div>
              <div class="mcard-value" style="font-size:16px;padding-top:6px;">
                {risk_label_html(member['smoker'], member['bmi'], member['diabetic'], member['age'])}
              </div>
            </div>""", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # ── SHAP waterfall ──
        with st.expander(f"Feature impact — Member {idx}", expanded=True):
            st.caption(
                "How the top 5 features shifted this member's XGBoost estimate "
                "above (red) or below (blue) the dataset average. "
                "Final premium blends XGBoost, Random Forest and GBM."
            )

            fig = shap_figure(sv, raw_data, feature_names)
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

            # Plain-English bullets
            abs_v   = np.abs(sv)
            top_idx = np.argsort(abs_v)[::-1][:5]
            lines   = []
            for fi in top_idx:
                if abs(sv[fi]) > 200:
                    direction = "raised" if sv[fi] > 0 else "reduced"
                    lines.append(
                        f"&nbsp;&nbsp;• **{feature_names[fi]}** {direction} "
                        f"the estimate by ₹{abs(sv[fi]):,.0f}"
                    )
            if lines:
                st.markdown("**Key drivers:**")
                for line in lines:
                    st.markdown(line, unsafe_allow_html=True)

        st.markdown("---")

    # ─────────────────────────────────────
    # FAMILY SUMMARY
    # ─────────────────────────────────────
    st.markdown("## Family summary")

    subtotal    = sum(all_premiums)
    disc_rate   = DISCOUNT_MAP.get(n_members, 0)
    disc_amount = subtotal * disc_rate
    after_disc  = subtotal - disc_amount
    tax_amount  = after_disc * (tax_pct / 100)
    final       = after_disc + tax_amount

    s1, s2, s3 = st.columns(3)

    with s1:
        st.markdown(f"""
        <div class="mcard">
          <div class="mcard-label">Sum of premiums</div>
          <div class="mcard-value">₹{subtotal:,.0f}</div>
          <div class="mcard-sub">{n_members} member(s)</div>
        </div>""", unsafe_allow_html=True)

    with s2:
        st.markdown(f"""
        <div class="mcard">
          <div class="mcard-label">Family discount</div>
          <div class="mcard-value" style="color:#16a34a;">−{disc_rate*100:.0f}%</div>
          <div class="mcard-sub">−₹{disc_amount:,.0f}</div>
        </div>""", unsafe_allow_html=True)

    with s3:
        st.markdown(f"""
        <div class="mcard">
          <div class="mcard-label">Tax ({tax_pct:.1f}%)</div>
          <div class="mcard-value">+₹{tax_amount:,.0f}</div>
          <div class="mcard-sub">On discounted amount</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Big total card
    _, total_col, _ = st.columns([1, 2, 1])
    with total_col:
        st.markdown(f"""
        <div class="total-card">
          <div class="total-label">Total payable premium</div>
          <div class="total-value">₹{final:,.0f}</div>
          <div class="total-sub">${final/usd_rate:,.0f} USD &nbsp;·&nbsp;
               After {disc_rate*100:.0f}% discount + {tax_pct:.1f}% tax</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.caption(
        "Each premium is predicted independently by a stacking ensemble "
        "(Random Forest + XGBoost + Gradient Boosting → Ridge meta-learner). "
        "Family discount and tax are policy-layer adjustments applied to the combined total."
    )