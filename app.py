import streamlit as st
import pickle
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.metrics import roc_curve, roc_auc_score, confusion_matrix
from sklearn.model_selection import train_test_split

st.set_page_config(
    page_title="Diabetes Predictor",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .stApp { background: linear-gradient(135deg, #0f0c29, #302b63, #24243e); }
    [data-testid="stSidebar"] {
        background: rgba(255,255,255,0.05);
        backdrop-filter: blur(10px);
        border-right: 1px solid rgba(255,255,255,0.1);
    }
    .card {
        background: rgba(255,255,255,0.07);
        border: 1px solid rgba(255,255,255,0.12);
        border-radius: 16px;
        padding: 24px;
        margin-bottom: 16px;
    }
    .result-low  { background: linear-gradient(135deg,#11998e,#38ef7d); border-radius:16px; padding:32px; text-align:center; box-shadow:0 8px 32px rgba(17,153,142,0.4); }
    .result-mid  { background: linear-gradient(135deg,#f7971e,#ffd200); border-radius:16px; padding:32px; text-align:center; box-shadow:0 8px 32px rgba(247,151,30,0.4); }
    .result-high { background: linear-gradient(135deg,#cb2d3e,#ef473a); border-radius:16px; padding:32px; text-align:center; box-shadow:0 8px 32px rgba(203,45,62,0.4); }
    .result-low h1,.result-mid h1,.result-high h1 { color:white; font-size:3rem; margin:0; }
    .result-low p,.result-mid p,.result-high p    { color:rgba(255,255,255,0.85); font-size:1rem; margin:6px 0 0; }
    .metric-card { background:rgba(255,255,255,0.07); border-radius:12px; padding:16px; text-align:center; border:1px solid rgba(255,255,255,0.1); }
    .metric-card .value { font-size:1.5rem; font-weight:700; color:#a78bfa; }
    .metric-card .label { font-size:0.78rem; color:rgba(255,255,255,0.5); margin-top:4px; }
    .badge { display:inline-block; padding:4px 12px; border-radius:20px; font-size:0.8rem; font-weight:600; margin:2px; }
    .badge-green  { background:rgba(52,211,153,0.2);  color:#34d399; border:1px solid #34d399; }
    .badge-yellow { background:rgba(251,191,36,0.2);  color:#fbbf24; border:1px solid #fbbf24; }
    .badge-red    { background:rgba(248,113,113,0.2); color:#f87171; border:1px solid #f87171; }
    h1,h2,h3 { color:white !important; }
    p,label,.stMarkdown { color:rgba(255,255,255,0.85) !important; }
    .stButton > button {
        background: linear-gradient(135deg,#667eea,#764ba2) !important;
        color:white !important; border:none !important; border-radius:12px !important;
        padding:14px !important; font-size:1.1rem !important; font-weight:600 !important;
        width:100% !important; box-shadow:0 4px 15px rgba(102,126,234,0.4) !important;
    }
    hr { border-color:rgba(255,255,255,0.1) !important; }
    .stTabs [data-baseweb="tab"] { color:rgba(255,255,255,0.6) !important; }
    .stTabs [aria-selected="true"] { color:#a78bfa !important; border-bottom-color:#a78bfa !important; }
</style>
""", unsafe_allow_html=True)

PLOT_THEME = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(255,255,255,0.04)",
    font_color="rgba(255,255,255,0.85)",
    xaxis=dict(gridcolor="rgba(255,255,255,0.08)", zerolinecolor="rgba(255,255,255,0.1)"),
    yaxis=dict(gridcolor="rgba(255,255,255,0.08)", zerolinecolor="rgba(255,255,255,0.1)"),
)

# ── Load ─────────────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    with open("diabetes_model.pkl", "rb") as f:
        return pickle.load(f)

@st.cache_data
def load_data():
    df = pd.read_csv("diabetes.csv")
    cols = ['Glucose','BloodPressure','SkinThickness','Insulin','BMI']
    df[cols] = df[cols].replace(0, np.nan)
    df.fillna(df.median(), inplace=True)
    return df

model = load_model()
df    = load_data()

X = df.drop("Outcome", axis=1)
y = df["Outcome"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# ── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🩺 Diabetes Predictor")
    st.markdown("Powered by **Gradient Boosting** · AUC = 0.817")
    st.divider()
    st.markdown("### 👤 Patient Details")
    age         = st.slider("Age", 18, 90, 33)
    pregnancies = st.number_input("Pregnancies", min_value=0, max_value=20, value=2)
    st.markdown("### 🔬 Clinical Measurements")
    glucose        = st.slider("Glucose (mg/dL)", 50, 250, 120)
    blood_pressure = st.slider("Blood Pressure (mm Hg)", 30, 130, 70)
    bmi            = st.number_input("BMI", min_value=10.0, max_value=70.0, value=28.0, step=0.1)
    skin_thickness = st.slider("Skin Thickness (mm)", 5, 60, 20)
    insulin        = st.slider("Insulin (μU/mL)", 10, 500, 80)
    dpf            = st.number_input("Diabetes Pedigree Function", min_value=0.05, max_value=2.5, value=0.5, step=0.01)
    st.divider()
    predict_btn = st.button("🔮 Predict Diabetes Risk", use_container_width=True)

input_df = pd.DataFrame([[pregnancies, glucose, blood_pressure, skin_thickness,
                           insulin, bmi, dpf, age]],
    columns=['Pregnancies','Glucose','BloodPressure','SkinThickness',
             'Insulin','BMI','DiabetesPedigreeFunction','Age'])

# ── Main ─────────────────────────────────────────────────────────────────────
st.markdown("# 🩺 Diabetes Risk Predictor")
st.markdown("Clinical risk assessment using Gradient Boosting trained on the Pima Indians Diabetes dataset.")
st.divider()

tab1, tab2, tab3, tab4 = st.tabs(["🔮 Prediction", "📊 Data Overview", "📈 Feature Analysis", "🤖 Model Performance"])

# ════════════════════════════════════════════════════════════════════════════
# TAB 1 — PREDICTION
# ════════════════════════════════════════════════════════════════════════════
with tab1:
    col1, col2 = st.columns([1, 1], gap="large")

    with col1:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown("### 👤 Patient Summary")
        m1, m2, m3 = st.columns(3)
        with m1:
            st.markdown(f'<div class="metric-card"><div class="value">{age}</div><div class="label">Age</div></div>', unsafe_allow_html=True)
        with m2:
            st.markdown(f'<div class="metric-card"><div class="value">{glucose}</div><div class="label">Glucose</div></div>', unsafe_allow_html=True)
        with m3:
            st.markdown(f'<div class="metric-card"><div class="value">{bmi}</div><div class="label">BMI</div></div>', unsafe_allow_html=True)
        st.markdown("<br>", unsafe_allow_html=True)

        badges = []
        badges.append('<span class="badge badge-green">Normal Glucose</span>' if glucose < 100
                      else '<span class="badge badge-yellow">Pre-diabetic</span>' if glucose < 126
                      else '<span class="badge badge-red">High Glucose</span>')
        badges.append('<span class="badge badge-green">Normal BMI</span>' if bmi < 25
                      else '<span class="badge badge-yellow">Overweight</span>' if bmi < 30
                      else '<span class="badge badge-red">Obese</span>')
        badges.append('<span class="badge badge-green">Normal BP</span>' if blood_pressure < 80
                      else '<span class="badge badge-yellow">Elevated BP</span>' if blood_pressure < 90
                      else '<span class="badge badge-red">High BP</span>')
        st.markdown(" ".join(badges), unsafe_allow_html=True)
        st.markdown("<br>", unsafe_allow_html=True)
        for k, v in [("Pregnancies", pregnancies), ("Insulin", f"{insulin} μU/mL"),
                     ("Skin Thickness", f"{skin_thickness} mm"), ("Pedigree Function", dpf)]:
            st.markdown(f"**{k}:** {v}")
        st.markdown('</div>', unsafe_allow_html=True)

        # Radar chart — patient vs dataset average
        categories = ['Glucose','BMI','Age','Insulin','BloodPressure']
        patient_vals = [glucose, bmi, age, insulin, blood_pressure]
        avg_vals     = [df[c].mean() for c in categories]

        fig_radar = go.Figure()
        fig_radar.add_trace(go.Scatterpolar(r=patient_vals, theta=categories, fill='toself',
                                             name='Patient', line_color='#a78bfa'))
        fig_radar.add_trace(go.Scatterpolar(r=avg_vals, theta=categories, fill='toself',
                                             name='Dataset Avg', line_color='#38ef7d', opacity=0.5))
        fig_radar.update_layout(polar=dict(radialaxis=dict(visible=True, gridcolor="rgba(255,255,255,0.1)")),
                                 showlegend=True, title="Patient vs Dataset Average",
                                 **{k: v for k, v in PLOT_THEME.items() if k in ['paper_bgcolor','font_color']},
                                 height=320, margin=dict(t=50, b=20))
        st.plotly_chart(fig_radar, use_container_width=True)

    with col2:
        if predict_btn:
            prob = model.predict_proba(input_df)[0][1]
            pct  = prob * 100

            if pct < 35:
                box_class, label, emoji = "result-low",  "Low Risk",      "✅"
            elif pct < 65:
                box_class, label, emoji = "result-mid",  "Moderate Risk", "⚠️"
            else:
                box_class, label, emoji = "result-high", "High Risk",     "🚨"

            st.markdown(f"""
            <div class="{box_class}">
                <p>{emoji} {label}</p>
                <h1>{pct:.1f}%</h1>
                <p>Probability of Diabetes</p>
            </div>
            """, unsafe_allow_html=True)
            st.markdown("<br>", unsafe_allow_html=True)

            # Gauge chart
            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number+delta",
                value=pct,
                delta={'reference': 34.9, 'increasing': {'color': '#f87171'}, 'decreasing': {'color': '#34d399'}},
                gauge={
                    'axis': {'range': [0, 100], 'tickcolor': 'white'},
                    'bar': {'color': '#a78bfa'},
                    'steps': [
                        {'range': [0, 35],  'color': 'rgba(52,211,153,0.3)'},
                        {'range': [35, 65], 'color': 'rgba(251,191,36,0.3)'},
                        {'range': [65, 100],'color': 'rgba(248,113,113,0.3)'},
                    ],
                    'threshold': {'line': {'color': 'white', 'width': 2}, 'thickness': 0.75, 'value': pct}
                },
                title={'text': "Diabetes Risk %", 'font': {'color': 'white'}}
            ))
            fig_gauge.update_layout(paper_bgcolor="rgba(0,0,0,0)", font_color="white",
                                     height=280, margin=dict(t=60, b=20))
            st.plotly_chart(fig_gauge, use_container_width=True)

            r1, r2 = st.columns(2)
            with r1:
                st.markdown(f'<div class="metric-card"><div class="value">{pct:.1f}%</div><div class="label">Diabetes Risk</div></div>', unsafe_allow_html=True)
            with r2:
                st.markdown(f'<div class="metric-card"><div class="value">{100-pct:.1f}%</div><div class="label">No Diabetes</div></div>', unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown('<div class="card">', unsafe_allow_html=True)
            st.markdown("### 💡 Key Risk Drivers")
            for feat, val, warn, danger, unit in [
                ("Glucose", glucose, 100, 126, "mg/dL"),
                ("BMI", bmi, 25, 30, ""),
                ("Age", age, 35, 50, "yrs"),
                ("Blood Pressure", blood_pressure, 80, 90, "mm Hg"),
            ]:
                icon = "🟢" if val < warn else "🟡" if val < danger else "🔴"
                st.markdown(f"{icon} **{feat}:** {val} {unit}")
            st.markdown('</div>', unsafe_allow_html=True)

        else:
            st.markdown("""
            <div class="card" style="text-align:center; padding:60px 24px;">
                <div style="font-size:4rem;">🩺</div>
                <h3>Ready to Assess</h3>
                <p>Enter patient details in the sidebar and click <strong>Predict Diabetes Risk</strong></p>
            </div>
            """, unsafe_allow_html=True)

# ════════════════════════════════════════════════════════════════════════════
# TAB 2 — DATA OVERVIEW
# ════════════════════════════════════════════════════════════════════════════
with tab2:
    st.markdown("### 📊 Dataset Overview")

    c1, c2, c3, c4 = st.columns(4)
    for col, val, lbl in zip([c1,c2,c3,c4],
        [len(df), f"{df['Outcome'].mean()*100:.1f}%", f"{df['Age'].mean():.0f}", f"{df['Glucose'].mean():.0f}"],
        ["Patients", "Diabetes Rate", "Avg Age", "Avg Glucose"]):
        with col:
            st.markdown(f'<div class="metric-card"><div class="value">{val}</div><div class="label">{lbl}</div></div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Class distribution pie + bar
    col_a, col_b = st.columns(2)
    with col_a:
        counts = df['Outcome'].value_counts().reset_index()
        counts.columns = ['Outcome','Count']
        counts['Label'] = counts['Outcome'].map({0:'No Diabetes', 1:'Diabetes'})
        fig_pie = px.pie(counts, values='Count', names='Label',
                         color_discrete_sequence=['#667eea','#f093fb'],
                         title='Class Distribution')
        fig_pie.update_layout(**{k:v for k,v in PLOT_THEME.items() if k in ['paper_bgcolor','font_color']},
                               height=320)
        st.plotly_chart(fig_pie, use_container_width=True)

    with col_b:
        fig_bar = px.bar(counts, x='Label', y='Count',
                         color='Label', color_discrete_sequence=['#667eea','#f093fb'],
                         title='Patient Count by Outcome', text='Count')
        fig_bar.update_layout(**PLOT_THEME, height=320, showlegend=False)
        st.plotly_chart(fig_bar, use_container_width=True)

    # Distribution histograms for all features
    st.markdown("### 📉 Feature Distributions by Outcome")
    features = ['Glucose','BMI','Age','Insulin','BloodPressure','DiabetesPedigreeFunction','Pregnancies','SkinThickness']
    fig_hist = make_subplots(rows=2, cols=4, subplot_titles=features)

    df_plot = df.copy()
    df_plot['Label'] = df_plot['Outcome'].map({0:'No Diabetes', 1:'Diabetes'})

    for i, feat in enumerate(features):
        row, col = divmod(i, 4)
        for outcome, color, name in [(0,'#667eea','No Diabetes'), (1,'#f093fb','Diabetes')]:
            vals = df[df['Outcome']==outcome][feat]
            fig_hist.add_trace(
                go.Histogram(x=vals, name=name, marker_color=color,
                             opacity=0.7, showlegend=(i==0), nbinsx=20),
                row=row+1, col=col+1
            )

    fig_hist.update_layout(barmode='overlay', height=500,
                            paper_bgcolor="rgba(0,0,0,0)",
                            plot_bgcolor="rgba(255,255,255,0.04)",
                            font_color="rgba(255,255,255,0.85)",
                            title_text="Feature Distributions — Diabetic vs Non-Diabetic")
    fig_hist.update_xaxes(gridcolor="rgba(255,255,255,0.08)")
    fig_hist.update_yaxes(gridcolor="rgba(255,255,255,0.08)")
    st.plotly_chart(fig_hist, use_container_width=True)

    # Box plots
    st.markdown("### 📦 Box Plots by Outcome")
    feat_box = st.selectbox("Select feature", features)
    fig_box = px.box(df_plot, x='Label', y=feat_box, color='Label',
                     color_discrete_sequence=['#667eea','#f093fb'],
                     points='all', title=f'{feat_box} by Outcome')
    fig_box.update_layout(**PLOT_THEME, height=400, showlegend=False)
    st.plotly_chart(fig_box, use_container_width=True)

    with st.expander("🔍 Raw Dataset"):
        st.dataframe(df, use_container_width=True)

# ════════════════════════════════════════════════════════════════════════════
# TAB 3 — FEATURE ANALYSIS
# ════════════════════════════════════════════════════════════════════════════
with tab3:
    st.markdown("### 🔗 Correlation Heatmap")
    corr = df.corr().round(2)
    fig_heat = go.Figure(go.Heatmap(
        z=corr.values, x=corr.columns, y=corr.columns,
        colorscale='RdBu', zmid=0, text=corr.values,
        texttemplate="%{text}", textfont_size=11,
        hoverongaps=False
    ))
    fig_heat.update_layout(**{k:v for k,v in PLOT_THEME.items() if k in ['paper_bgcolor','font_color']},
                            height=500, title="Feature Correlation Matrix")
    st.plotly_chart(fig_heat, use_container_width=True)

    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown("### 🏆 Feature Importance")
        importance = {
            'Glucose':0.3819,'BMI':0.1879,'DiabetesPedigreeFunction':0.1212,
            'Age':0.1116,'Insulin':0.0773,'Pregnancies':0.0611,
            'BloodPressure':0.0316,'SkinThickness':0.0274
        }
        imp_df = pd.DataFrame(importance.items(), columns=['Feature','Importance']).sort_values('Importance')
        fig_imp = px.bar(imp_df, x='Importance', y='Feature', orientation='h',
                         color='Importance', color_continuous_scale='Purples',
                         title='Gradient Boosting Feature Importance')
        fig_imp.update_layout(**PLOT_THEME, height=380, coloraxis_showscale=False)
        st.plotly_chart(fig_imp, use_container_width=True)

    with col_b:
        st.markdown("### 🔵 Scatter: Glucose vs BMI")
        df_plot2 = df.copy()
        df_plot2['Outcome_Label'] = df_plot2['Outcome'].map({0:'No Diabetes',1:'Diabetes'})
        fig_scatter = px.scatter(df_plot2, x='Glucose', y='BMI',
                                  color='Outcome_Label',
                                  color_discrete_sequence=['#667eea','#f093fb'],
                                  opacity=0.7, title='Glucose vs BMI by Outcome',
                                  hover_data=['Age','Insulin'])
        fig_scatter.update_layout(**PLOT_THEME, height=380)
        st.plotly_chart(fig_scatter, use_container_width=True)

    # Pairwise scatter — top 4 features
    st.markdown("### 🔀 Pairplot — Top 4 Features")
    top4 = ['Glucose','BMI','Age','DiabetesPedigreeFunction']
    df_pair = df[top4 + ['Outcome']].copy()
    df_pair['Outcome'] = df_pair['Outcome'].map({0:'No Diabetes',1:'Diabetes'})
    fig_pair = px.scatter_matrix(df_pair, dimensions=top4, color='Outcome',
                                  color_discrete_sequence=['#667eea','#f093fb'],
                                  opacity=0.5, title='Scatter Matrix — Top Features')
    fig_pair.update_traces(diagonal_visible=False, marker_size=3)
    fig_pair.update_layout(**{k:v for k,v in PLOT_THEME.items() if k in ['paper_bgcolor','font_color']},
                            height=550)
    st.plotly_chart(fig_pair, use_container_width=True)

# ════════════════════════════════════════════════════════════════════════════
# TAB 4 — MODEL PERFORMANCE
# ════════════════════════════════════════════════════════════════════════════
with tab4:
    st.markdown("### 🤖 Model Evaluation")

    y_prob_test = model.predict_proba(X_test)[:,1]
    y_pred_test = model.predict(X_test)

    col_a, col_b = st.columns(2)

    with col_a:
        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred_test)
        fig_cm = go.Figure(go.Heatmap(
            z=cm, x=['Predicted: No','Predicted: Yes'],
            y=['Actual: No','Actual: Yes'],
            colorscale='Purples', text=cm, texttemplate="%{text}",
            textfont_size=18, showscale=False
        ))
        fig_cm.update_layout(**{k:v for k,v in PLOT_THEME.items() if k in ['paper_bgcolor','font_color']},
                              title='Confusion Matrix', height=380)
        st.plotly_chart(fig_cm, use_container_width=True)

    with col_b:
        # ROC curve
        fpr, tpr, _ = roc_curve(y_test, y_prob_test)
        auc = roc_auc_score(y_test, y_prob_test)
        fig_roc = go.Figure()
        fig_roc.add_trace(go.Scatter(x=fpr, y=tpr, mode='lines', name=f'AUC = {auc:.4f}',
                                      line=dict(color='#a78bfa', width=2.5)))
        fig_roc.add_trace(go.Scatter(x=[0,1], y=[0,1], mode='lines', name='Random',
                                      line=dict(color='#f87171', dash='dash', width=1.5)))
        fig_roc.update_layout(**PLOT_THEME, title='ROC Curve', height=380,
                               xaxis_title='False Positive Rate',
                               yaxis_title='True Positive Rate')
        st.plotly_chart(fig_roc, use_container_width=True)

    # Probability distribution
    st.markdown("### 📊 Predicted Probability Distribution")
    prob_df = pd.DataFrame({'Probability': y_prob_test,
                             'Actual': y_test.map({0:'No Diabetes',1:'Diabetes'}).values})
    fig_prob = px.histogram(prob_df, x='Probability', color='Actual', nbins=30,
                             barmode='overlay', opacity=0.75,
                             color_discrete_sequence=['#667eea','#f093fb'],
                             title='Predicted Probability Distribution by True Label')
    fig_prob.update_layout(**PLOT_THEME, height=380)
    st.plotly_chart(fig_prob, use_container_width=True)

    # Metrics summary
    st.markdown("### 📋 Metrics Summary")
    tn, fp, fn, tp = cm.ravel()
    metrics_data = {
        "Metric": ["Accuracy", "ROC-AUC", "Precision (Diabetes)", "Recall (Diabetes)", "Specificity", "F1 (Diabetes)"],
        "Value": [
            f"{(tp+tn)/(tp+tn+fp+fn)*100:.2f}%",
            f"{auc:.4f}",
            f"{tp/(tp+fp)*100:.2f}%",
            f"{tp/(tp+fn)*100:.2f}%",
            f"{tn/(tn+fp)*100:.2f}%",
            f"{2*tp/(2*tp+fp+fn)*100:.2f}%",
        ]
    }
    st.dataframe(pd.DataFrame(metrics_data), use_container_width=True, hide_index=True)

    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown("""
    ### ℹ️ About the Model
    **Gradient Boosting Classifier** trained on 768 patients (Pima Indians Diabetes Dataset).
    Data cleaning applied: physiologically impossible zeros in Glucose, BMI, BloodPressure,
    SkinThickness, and Insulin were replaced with column medians.

    **Top predictors:** Glucose (38%) > BMI (19%) > Pedigree Function (12%) > Age (11%)

    ⚠️ *For educational purposes only. Not a substitute for medical advice.*
    """)
    st.markdown('</div>', unsafe_allow_html=True)
