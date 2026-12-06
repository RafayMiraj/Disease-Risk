import json
from pathlib import Path
import joblib, numpy as np, pandas as pd, plotly.graph_objects as go, plotly.express as px
import streamlit as st
from preprocessing import (CATEGORY_NAMES, LABELS, NUMERIC_BASE, RAW_FEATURES, TARGET, detect_outliers_iqr, load_and_clean)

ROOT = Path(__file__).parent
st.set_page_config(page_title="Heart Disease Risk Predictor", page_icon="🫀", layout="wide")

@st.cache_resource
def load_models():
    return joblib.load(ROOT / "models/all_models.joblib"), json.load(open(ROOT / "models/metadata.json"))

@st.cache_data
def load_data():
    return load_and_clean(str(ROOT / "data/heart.csv"))

models, meta = load_models()
df = load_data()

# ------------------------------------------------------------------ sidebar
st.sidebar.title("🫀 Disease Risk System")
page = st.sidebar.radio("Navigate", ["🔮 Risk Prediction", "📊 Data Visualization", "🏆 Model Performance", "ℹ️ About"])
st.sidebar.divider()
model_name = st.sidebar.selectbox("Model used for prediction", list(models), index=list(models).index(meta["best_model"]),
                                  help="The best model (highest cross-validated ROC-AUC) is pre-selected.")
if model_name == meta["best_model"]: st.sidebar.success("⭐ Best model")
st.sidebar.caption("⚠️ Educational project – not a medical device. Not a substitute for professional diagnosis.")

# ------------------------------------------------------------------ PREDICTION
def page_predict():
    st.title("🫀 Heart Disease Risk Prediction")
    st.write("Enter the patient's clinical information, then press **Predict**.")
    with st.form("patient"):
        c1, c2, c3 = st.columns(3)
        with c1:
            age = st.number_input(LABELS["age"], 20, 90, 54)
            sex = st.selectbox(LABELS["sex"], list(CATEGORY_NAMES["sex"]), format_func=CATEGORY_NAMES["sex"].get, index=1)
            cp = st.selectbox(LABELS["cp"], list(CATEGORY_NAMES["cp"]), format_func=CATEGORY_NAMES["cp"].get)
            trestbps = st.number_input(LABELS["trestbps"], 80, 220, 130)
        with c2:
            chol = st.number_input(LABELS["chol"], 100, 600, 240)
            fbs = st.selectbox(LABELS["fbs"], list(CATEGORY_NAMES["fbs"]), format_func=CATEGORY_NAMES["fbs"].get)
            restecg = st.selectbox(LABELS["restecg"], list(CATEGORY_NAMES["restecg"]), format_func=CATEGORY_NAMES["restecg"].get)
            thalach = st.number_input(LABELS["thalach"], 60, 220, 150)
        with c3:
            exang = st.selectbox(LABELS["exang"], list(CATEGORY_NAMES["exang"]), format_func=CATEGORY_NAMES["exang"].get)
            oldpeak = st.number_input(LABELS["oldpeak"], 0.0, 7.0, 1.0, step=0.1)
            slope = st.selectbox(LABELS["slope"], list(CATEGORY_NAMES["slope"]), format_func=CATEGORY_NAMES["slope"].get, index=1)
            ca = st.selectbox(LABELS["ca"], list(CATEGORY_NAMES["ca"]), format_func=CATEGORY_NAMES["ca"].get)
            thal = st.selectbox(LABELS["thal"], list(CATEGORY_NAMES["thal"]), format_func=CATEGORY_NAMES["thal"].get, index=1)
        submitted = st.form_submit_button("🔍 Predict", type="primary", width="stretch")

    if not submitted:
        st.info("Fill in the form and click **Predict** to see the result."); return

    row = pd.DataFrame([dict(age=age, sex=sex, cp=cp, trestbps=trestbps, chol=chol, fbs=fbs, restecg=restecg,
                             thalach=thalach, exang=exang, oldpeak=oldpeak, slope=slope, ca=ca, thal=thal)])[RAW_FEATURES]
    prob = float(models[model_name].predict_proba(row)[0, 1])
    level, color = ("Low", "#27ae60") if prob < 0.33 else ("Moderate", "#f39c12") if prob < 0.66 else ("High", "#c0392b")

    st.divider()
    left, right = st.columns([1, 1.2])
    with left:
        fig = go.Figure(go.Indicator(mode="gauge+number", value=prob * 100, number={"suffix": "%"},
            title={"text": "Predicted probability of heart disease"},
            gauge={"axis": {"range": [0, 100]}, "bar": {"color": color},
                   "steps": [{"range": [0, 33], "color": "#e8f6ec"}, {"range": [33, 66], "color": "#fdf2e0"}, {"range": [66, 100], "color": "#fbe5e2"}]}))
        fig.update_layout(height=300, margin=dict(t=60, b=0)); st.plotly_chart(fig, width="stretch")
    with right:
        if prob >= 0.5: st.error(f"### ⚠️ Prediction: Heart disease likely\n**Risk level: {level}**  ·  model: {model_name}")
        else: st.success(f"### ✅ Prediction: Heart disease unlikely\n**Risk level: {level}**  ·  model: {model_name}")
        st.write(f"The model estimates a **{prob:.1%}** chance of heart disease and **{1-prob:.1%}** chance of no disease (decision threshold 50%).")
        m = meta["test_metrics"][model_name]
        st.caption(f"Model reliability on unseen test patients — Accuracy {m['Accuracy']:.0%}, Recall {m['Recall']:.0%}, ROC-AUC {m['ROC-AUC']:.2f}.")
        # simple, transparent risk-factor flags
        flags = []
        if trestbps >= 140: flags.append(f"Resting blood pressure {trestbps} mm Hg is in the hypertensive range (≥140)")
        if chol >= 240: flags.append(f"Cholesterol {chol} mg/dl is high (≥240)")
        if thalach < 0.85 * (220 - age): flags.append(f"Max heart rate {thalach} is below 85% of the age-predicted maximum ({220-age})")
        if exang == 1: flags.append("Exercise-induced angina present")
        if oldpeak >= 2: flags.append(f"ST depression of {oldpeak} is notable (≥2)")
        if cp == 3: flags.append("Asymptomatic chest-pain type (strongly associated with disease in this dataset)")
        if ca >= 1: flags.append(f"{ca} major vessel(s) coloured by fluoroscopy")
        if thal == 3: flags.append("Reversible defect on thalassemia test")
        st.markdown("**Notable risk indicators in this patient**")
        st.markdown("\n".join(f"- {f}" for f in flags) if flags else "- No major flagged indicators.")

    t1, t2 = st.tabs(["📌 Which features matter most", "👥 Patient vs. dataset"])
    with t1:
        imp = pd.Series(meta["feature_importance"][model_name]).sort_values().rename(LABELS)
        fig = px.bar(imp, orientation="h", labels={"value": "Importance (drop in ROC-AUC)", "index": ""}, title=f"Feature importance – {model_name}")
        fig.update_layout(showlegend=False, height=420); fig.update_traces(marker_color="#c0392b"); st.plotly_chart(fig, width="stretch")
    with t2:
        cmp = pd.DataFrame({"Patient": row[NUMERIC_BASE].iloc[0],
                            "Healthy avg": df[df[TARGET] == 0][NUMERIC_BASE].mean(),
                            "Disease avg": df[df[TARGET] == 1][NUMERIC_BASE].mean()}).rename(index=LABELS).round(1)
        st.dataframe(cmp, width="stretch")
    with st.expander("Compare with all models"):
        allp = {n: float(m.predict_proba(row)[0, 1]) for n, m in models.items()}
        fig = px.bar(x=list(allp), y=[v * 100 for v in allp.values()], labels={"x": "", "y": "P(disease) %"}, range_y=[0, 100])
        st.plotly_chart(fig, width="stretch")

# ------------------------------------------------------------------ VISUALIZATION
def page_viz():
    st.title("📊 Data Visualization")
    d = df.copy(); d["Outcome"] = d[TARGET].map({0: "No disease", 1: "Disease"})
    k = st.columns(4); k[0].metric("Patients", len(d)); k[1].metric("Features", len(RAW_FEATURES))
    k[2].metric("Disease rate", f"{d[TARGET].mean():.0%}"); k[3].metric("Missing cells", int(d.isna().sum().sum()))
    a, b = st.columns(2)
    a.plotly_chart(px.pie(d, names="Outcome", title="Class balance", hole=.4, color="Outcome",
                          color_discrete_map={"No disease": "#27ae60", "Disease": "#c0392b"}), width="stretch")
    feat = b.selectbox("Numeric feature", NUMERIC_BASE, format_func=LABELS.get)
    b.plotly_chart(px.histogram(d, x=feat, color="Outcome", barmode="overlay", opacity=.65, marginal="box",
                                color_discrete_map={"No disease": "#27ae60", "Disease": "#c0392b"}), width="stretch")
    c, e = st.columns(2)
    cat = c.selectbox("Categorical feature", list(CATEGORY_NAMES), format_func=LABELS.get)
    g = d.assign(cat=d[cat].map(CATEGORY_NAMES[cat])).groupby("cat")[TARGET].agg(["mean", "count"]).reset_index()
    c.plotly_chart(px.bar(g, x="cat", y="mean", text="count", labels={"mean": "Disease rate", "cat": ""}, title=f"Disease rate by {LABELS[cat]} (n shown)"), width="stretch")
    corr = d[NUMERIC_BASE + [TARGET]].corr()
    e.plotly_chart(px.imshow(corr.rename(index=LABELS, columns=LABELS), text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1, title="Correlation matrix"), width="stretch")
    st.subheader("Scatter explorer")
    x, y = st.columns(2); xa = x.selectbox("X", NUMERIC_BASE, index=0, format_func=LABELS.get); ya = y.selectbox("Y", NUMERIC_BASE, index=3, format_func=LABELS.get)
    st.plotly_chart(px.scatter(d, x=xa, y=ya, color="Outcome", color_discrete_map={"No disease": "#27ae60", "Disease": "#c0392b"}), width="stretch")
    with st.expander("Outlier report (IQR method)"): st.dataframe(detect_outliers_iqr(df), width="stretch")
    with st.expander("Raw data"): st.dataframe(d, width="stretch")

# ------------------------------------------------------------------ PERFORMANCE
def page_perf():
    st.title("🏆 Model Performance")
    cmp = pd.read_csv(ROOT / "reports/model_comparison.csv")
    st.success(f"Best model: **{meta['best_model']}** — selected by highest 5-fold cross-validated ROC-AUC on the training set (test set untouched for selection).")
    st.subheader("Test-set metrics (tuned models)")
    t = pd.DataFrame(meta["test_metrics"]).T
    st.dataframe(t.style.highlight_max(axis=0, color="#d5f5e3").format("{:.3f}"), width="stretch")
    st.subheader("Before vs. after hyper-parameter tuning")
    metric = st.selectbox("Metric", ["CV ROC-AUC", "ROC-AUC", "Accuracy", "Precision", "Recall", "F1"])
    st.plotly_chart(px.bar(cmp, x="Model", y=metric, color="Stage", barmode="group", range_y=[0.6, 1]), width="stretch")
    st.dataframe(cmp.round(3), width="stretch")
    st.subheader("Confusion matrix")
    n = st.selectbox("Model", list(models), index=list(models).index(model_name), key="cm")
    cm = np.array(meta["confusion_matrices"][n])
    st.plotly_chart(px.imshow(cm, text_auto=True, x=["Pred: No", "Pred: Yes"], y=["Actual: No", "Actual: Yes"], color_continuous_scale="Blues"), width="stretch")
    c1, c2 = st.columns(2)
    c1.image(str(ROOT / "reports/roc_curves.png"), caption="ROC curves – test set")
    c2.image(str(ROOT / "reports/feature_importance.png"), caption=f"Feature importance – {meta['best_model']}")
    with st.expander("Best hyper-parameters found"): st.json(meta["best_params"])

def page_about():
    st.title("ℹ️ About")
    st.markdown(f"""
**Goal:** predict whether a patient has heart disease from 13 routine clinical measurements.

**Data:** UCI Cleveland Heart Disease dataset ({len(df)} unique patients after removing duplicates).
Labels were recoded so `1 = disease`. Invalid codes (`ca=4`, `thal=0`) were treated as missing and imputed.

**Pipeline:** IQR outlier capping → feature engineering (heart-rate reserve, BP/cholesterol flags, age×ST-depression)
→ median / most-frequent imputation → scaling + one-hot encoding → model.

**Models:** Logistic Regression, KNN, SVM, Random Forest, Gradient Boosting – tuned with GridSearchCV / RandomizedSearchCV.

**Limitations:** small dataset (≈300 patients), single hospital, so metrics have wide uncertainty and the model may not generalise
to other populations. This tool is for learning purposes only and must not be used for medical decisions.
""")

{"🔮 Risk Prediction": page_predict, "📊 Data Visualization": page_viz, "🏆 Model Performance": page_perf, "ℹ️ About": page_about}[page]()
