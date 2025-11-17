
# app.py — HydroChain Dashboard (Sustainability Theme, refined explanations, fixed colors)
import os, io, zipfile, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

import plotly.express as px
import plotly.graph_objects as go

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler, label_binarize
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, confusion_matrix,
                             roc_curve, auc, silhouette_score, davies_bouldin_score,
                             mean_absolute_error, mean_squared_error, r2_score)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.cluster import KMeans
from sklearn.multiclass import OneVsRestClassifier
from sklearn.decomposition import PCA

from mlxtend.frequent_patterns import apriori, association_rules

# ----- Page, Theme (Sustainability) -----
st.set_page_config(page_title="HydroChain Dashboard", layout="wide", page_icon="🌿")
st.markdown("""
<style>
:root { --leaf:#1B5E20; --canopy:#2E7D32; --mint:#E8F5E9; --line:#A5D6A7; --card:#F1F8E9; --ink:#0e2a12; }
html, body, [data-testid="stAppViewContainer"] { background: linear-gradient(180deg, #f7fbf8, #eef8f1); }
h1, h2, h3 { color: var(--leaf); }
hr { border: 0; height: 1px; background: var(--line); }
.card { background: var(--card); border:1px solid var(--line); border-radius:16px; padding:16px 16px; box-shadow: 0 8px 18px rgba(46,125,50,.08); }
.badge { display:inline-block; background:#c8e6c9; color:#1b5e20; padding:4px 10px; border-radius:999px; font-size:.85rem; border:1px solid #a5d6a7;}
.small-table table { font-size: 0.95rem; }
.dataframe th { background:#e1f3e4 !important; color:#184f25 !important; }
.stTabs [data-baseweb="tab-list"] { gap: 6px; }
.stTabs [data-baseweb="tab"] { color:#184f25; background:#e7f6ea; border-radius:10px; border:1px solid #c8e6c9; padding:10px 14px; }
.stTabs [data-baseweb="tab-highlight"] { background:#c8e6c9; border-radius:10px; }
.caption { color:#1b5e20; font-size:0.92rem; margin-top:-8px; margin-bottom:14px;}
.tooltip-term { border-bottom:1px dotted #1b5e20; cursor:help; }
</style>
""", unsafe_allow_html=True)

st.title("🌿 HydroChain Dashboard")
st.markdown('<span class="badge">Sustainability-first • Interactive • Data-driven</span>', unsafe_allow_html=True)

def tt(label, text):
    return f'<span class="tooltip-term" title="{text}">{label}</span>'

# ----- Sidebar Controls -----
st.sidebar.header("Controls")
uploaded = st.sidebar.file_uploader("Upload a CSV to replace the dataset (schema should match)", type=["csv"])

st.sidebar.subheader("Classification")
cls_models_choice = st.sidebar.multiselect(
    "Models to include",
    options=["LogisticRegression","DecisionTree","RandomForest","GradientBoosting"],
    default=["LogisticRegression","DecisionTree","RandomForest","GradientBoosting"]
)
cls_fontsize = st.sidebar.slider("Plot text size", 8, 20, 11)

st.sidebar.subheader("Clustering")
k_user = st.sidebar.slider("Number of clusters (K)", min_value=2, max_value=10, value=3)

st.sidebar.subheader("Association Rules")
support_min = st.sidebar.slider("Min Support", 0.01, 0.2, 0.05, step=0.01)
confidence_min = st.sidebar.slider("Min Confidence", 0.2, 0.95, 0.5, step=0.05)
topN_rules = st.sidebar.slider("Top N Rules", 5, 50, 15, step=5)

st.sidebar.subheader("Regression")
alpha_val = st.sidebar.slider("Ridge α (regularization)", 0.1, 200.0, 10.0)
test_size_val = st.sidebar.slider("Test size", 0.1, 0.4, 0.2)

# ----- Data helpers -----
def df_to_csv_bytes(dfin: pd.DataFrame) -> bytes:
    return dfin.to_csv(index=False).encode("utf-8")

def figs_to_zip_bytes(figs: list, base_prefix: str = "fig"):
    mem = io.BytesIO()
    with zipfile.ZipFile(mem, "w", zipfile.ZIP_DEFLATED) as zf:
        for i, (name, fig) in enumerate(figs, start=1):
            buf = io.BytesIO()
            fig.savefig(buf, format="png", bbox_inches="tight", dpi=150)
            buf.seek(0)
            fname = f"{base_prefix}_{i:02d}_{name.replace(' ', '_').replace('/', '-')}.png"
            zf.writestr(fname, buf.read())
    mem.seek(0)
    return mem.getvalue()

# ----- Load Data -----
DATA_FILE = "HydroChain_Survey_Data.csv"
np.random.seed(42)

def generate_dataset(n=600, seed=42):
    import random
    np.random.seed(seed); random.seed(seed)
    def weighted_choice(options, weights):
        return random.choices(options, weights=weights, k=1)[0]
    def random_int_range(low, high):
        return np.random.randint(low, high + 1)
    def random_multi_select(options, min_select=1, max_select=3):
        count = random.randint(min_select, max_select)
        return ", ".join(random.sample(options, count))
    industry_sectors = ["Steel","Cement","Chemical","Energy","Logistics","Aviation","Other"]
    ownership_type = ["Private","Government","Joint Venture"]
    roles = ["CEO","Sustainability Head","Operations Manager","CTO","ESG Officer","Procurement Lead"]
    locations = ["Dubai","Abu Dhabi","Sharjah","Ras Al Khaimah","Ajman","Fujairah","Al Ain"]
    adoption_interest = ["Yes","Maybe","No"]
    digital_maturity = [1,2,3,4,5]
    integration_willingness = [1,2,3,4,5]
    iot_infra = ["None","Partial","Fully Integrated"]
    traceability = ["Yes","No"]
    drivers = ["Government Mandate","Corporate ESG Goal","Cost Efficiency","Innovation","Brand Reputation","Investor Pressure"]
    gov_entities = ["Masdar","DEWA","ADNOC","TAQA","MOEI","Dubai Municipality"]
    industry_partners = ["Emirates Steel","DP World","ENOC","ADNOC Logistics","Etihad Airways","CEMEX"]
    tech_partners = ["IBM","Siemens","SAP","Microsoft","Oracle","AWS"]
    policies = ["UAE Hydrogen Strategy 2031","Net Zero 2050","Green Finance Framework","Carbon Credits"]
    rows = []
    for i in range(n):
        rows.append({
            "Company_Name": f"Company_{i+1}",
            "Industry_Sector": weighted_choice(industry_sectors,[0.25,0.15,0.15,0.2,0.15,0.07,0.03]),
            "Role": np.random.choice(roles),
            "Company_Size": np.random.choice(["<100","100-500","500-1000",">1000"]),
            "Annual_Revenue_USD_million": random_int_range(50,5000),
            "Location": np.random.choice(locations),
            "Ownership_Type": weighted_choice(ownership_type,[0.6,0.3,0.1]),
            "Carbon_Neutrality_Target_Year": np.random.choice([2028,2030,2035,2040,2050]),
            "Hydrogen_Awareness_Level": np.random.choice([1,2,3,4,5], p=[0.1,0.15,0.25,0.3,0.2]),
            "Participated_in_H2_Pilot": np.random.choice(["Yes","No"]),
            "Current_Energy_Mix": np.random.choice(["Fossil Fuel","Natural Gas","Renewable","Hydrogen","Mixed Sources"]),
            "Transition_Potential_2030_percent": random_int_range(10,90),
            "Adoption_Drivers": random_multi_select(drivers,2,4),
            "Gov_Associations": random_multi_select(gov_entities,1,3),
            "Industry_Partners": random_multi_select(industry_partners,1,3),
            "Tech_Partners": random_multi_select(tech_partners,1,2),
            "Preferred_Data_Model": np.random.choice(["Blockchain-based ledger","Cloud platform","Manual reporting","Hybrid"]),
            "Policy_Influence": random_multi_select(policies,1,3),
            "Digital_Maturity_Score": np.random.choice(digital_maturity),
            "IoT_Infrastructure": np.random.choice(iot_infra),
            "Blockchain_Traceability_Used": np.random.choice(traceability),
            "Monthly_Data_Collected_GB": random_int_range(50,500),
            "Integration_Willingness_Score": np.random.choice(integration_willingness),
            "ESG_Budget_USD": random_int_range(50_000,5_000_000),
            "Hydrogen_Adoption_Budget_USD": random_int_range(100_000,8_000_000),
            "Willingness_to_Spend_on_HydroChain_USD": random_int_range(20_000,500_000),
            "Preferred_Payment_Model": np.random.choice(["Subscription","Per-Transaction","Revenue Share","One-time Integration"]),
            "HydroChain_Adoption_Interest": weighted_choice(adoption_interest,[0.55,0.30,0.15])
        })
    return pd.DataFrame(rows)

required_columns = [
 "Company_Name","Industry_Sector","Role","Company_Size","Annual_Revenue_USD_million","Location",
 "Ownership_Type","Carbon_Neutrality_Target_Year","Hydrogen_Awareness_Level","Participated_in_H2_Pilot",
 "Current_Energy_Mix","Transition_Potential_2030_percent","Adoption_Drivers","Gov_Associations",
 "Industry_Partners","Tech_Partners","Preferred_Data_Model","Policy_Influence","Digital_Maturity_Score",
 "IoT_Infrastructure","Blockchain_Traceability_Used","Monthly_Data_Collected_GB","Integration_Willingness_Score",
 "ESG_Budget_USD","Hydrogen_Adoption_Budget_USD","Willingness_to_Spend_on_HydroChain_USD",
 "Preferred_Payment_Model","HydroChain_Adoption_Interest"
]

if uploaded is not None:
    try:
        df = pd.read_csv(uploaded)
        if not set(required_columns).issubset(set(df.columns)):
            st.sidebar.error("Uploaded CSV is missing required columns. Using default dataset instead.")
            df = pd.read_csv(DATA_FILE) if os.path.exists(DATA_FILE) else generate_dataset()
        else:
            st.sidebar.success("Custom dataset loaded.")
    except Exception as e:
        st.sidebar.error(f"Failed to read CSV: {e}. Using default dataset.")
        df = pd.read_csv(DATA_FILE) if os.path.exists(DATA_FILE) else generate_dataset()
else:
    if os.path.exists(DATA_FILE):
        df = pd.read_csv(DATA_FILE)
    else:
        df = generate_dataset()
        df.to_csv(DATA_FILE, index=False)

numeric_features = ["Annual_Revenue_USD_million","Digital_Maturity_Score","Integration_Willingness_Score",
                    "ESG_Budget_USD","Hydrogen_Adoption_Budget_USD","Transition_Potential_2030_percent",
                    "Hydrogen_Awareness_Level","Monthly_Data_Collected_GB"]
categorical_features = ["Industry_Sector","Role","Company_Size","Location","Ownership_Type",
                        "Participated_in_H2_Pilot","IoT_Infrastructure","Blockchain_Traceability_Used",
                        "Carbon_Neutrality_Target_Year","Preferred_Payment_Model","Current_Energy_Mix"]

CLASS_TARGET = "HydroChain_Adoption_Interest"
REG_TARGET = "Willingness_to_Spend_on_HydroChain_USD"

def make_preprocess(nf, cf):
    return ColumnTransformer(
        transformers=[("num", StandardScaler(), nf),
                      ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cf)],
        remainder="drop"
    )

X = df[numeric_features + categorical_features]

# --- Classification ---
cls_results = []; cls_figs = []; roc_figs = []
if CLASS_TARGET in df.columns:
    y = df[CLASS_TARGET].astype(str)
    preprocess = make_preprocess(numeric_features, categorical_features)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size_val, stratify=y, random_state=42)

    model_bank = {
        "LogisticRegression": LogisticRegression(max_iter=2000, multi_class="ovr", random_state=42),
        "DecisionTree": DecisionTreeClassifier(random_state=42),
        "RandomForest": RandomForestClassifier(n_estimators=300, random_state=42),
        "GradientBoosting": GradientBoostingClassifier(random_state=42),
    }
    models = {k:v for k,v in model_bank.items() if k in cls_models_choice}
    labels_sorted = sorted(y.unique())

    for name, clf in models.items():
        pipe = Pipeline(steps=[("preprocess", preprocess), ("model", clf)])
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
        rec = recall_score(y_test, y_pred, average="weighted", zero_division=0)
        f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)
        cls_results.append({"Model": name, "Accuracy": acc, "Precision": prec, "Recall": rec, "F1": f1})

        cm = confusion_matrix(y_test, y_pred, labels=labels_sorted)
        fig_cm, ax = plt.subplots()
        sns.heatmap(cm, annot=True, fmt="d", cmap="Greens", xticklabels=labels_sorted, yticklabels=labels_sorted, ax=ax)
        ax.set_title(f"Confusion Matrix — {name}", fontsize=cls_fontsize+1)
        ax.set_xlabel("Predicted", fontsize=cls_fontsize); ax.set_ylabel("Actual", fontsize=cls_fontsize)
        ax.tick_params(axis='both', labelsize=cls_fontsize-1)
        cls_figs.append((f"CM_{name}", fig_cm))

        try:
            ovr = Pipeline(steps=[("preprocess", preprocess), ("model", OneVsRestClassifier(clf))])
            ovr.fit(X_train, y_train)
            y_test_bin = label_binarize(y_test, classes=labels_sorted)
            y_score = ovr.predict_proba(X_test)
            roc_traces = []
            for i, cls in enumerate(labels_sorted):
                fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_score[:, i])
                roc_auc = auc(fpr, tpr)
                roc_traces.append((cls, fpr, tpr, roc_auc))
            fig_roc = go.Figure()
            for cls_name, fpr, tpr, roc_auc in roc_traces:
                fig_roc.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"{cls_name} (AUC={roc_auc:.2f})"))
            fig_roc.add_trace(go.Scatter(x=[0,1], y=[0,1], mode="lines", name="Chance", line=dict(dash="dash", color="gray")))
            fig_roc.update_layout(title=f"ROC Curves — {name}", xaxis_title="False Positive Rate", yaxis_title="True Positive Rate", height=380)
            roc_figs.append((f"ROC_{name}", fig_roc))
        except Exception:
            pass

cls_df = pd.DataFrame(cls_results).round(3).sort_values("F1", ascending=False)

def plot_metric_radar(df_metrics):
    if df_metrics.empty: return go.Figure()
    categories = ["Accuracy","Precision","Recall","F1"]
    fig = go.Figure()
    for _, row in df_metrics.iterrows():
        vals = [row[c] for c in categories]
        vals.append(vals[0])
        fig.add_trace(go.Scatterpolar(r=vals, theta=categories+categories[:1], fill='toself', name=row["Model"]))
    fig.update_layout(polar=dict(radialaxis=dict(visible=True, range=[0,1])), showlegend=True, height=420, title="Model Metrics Radar")
    return fig

radar_fig = plot_metric_radar(cls_df.copy())

# --- Clustering ---
pre_clu = make_preprocess(numeric_features, categorical_features)
X_no_na = X.dropna().copy()
idx_no_na = X_no_na.index
Xc = pre_clu.fit_transform(X_no_na)

sil_rows = []
for k in range(2, 11):
    km_tmp = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels_tmp = km_tmp.fit_predict(Xc)
    if len(set(labels_tmp)) > 1:
        sil = silhouette_score(Xc, labels_tmp)
        db = davies_bouldin_score(Xc, labels_tmp)
        sil_rows.append({"k": k, "silhouette": sil, "davies_bouldin": db})
sil_df = pd.DataFrame(sil_rows)

best_k = int(k_user)
km = KMeans(n_clusters=best_k, random_state=42, n_init=10)
labels = km.fit_predict(Xc)

pca = PCA(n_components=2, random_state=42)
X2 = pca.fit_transform(Xc)

cluster_sizes = pd.Series(labels).value_counts().rename_axis("Cluster").reset_index(name="Count")
cluster_sizes["Share_%"] = (cluster_sizes["Count"] / cluster_sizes["Count"].sum() * 100).round(1)

num_df = df.loc[idx_no_na, numeric_features].copy()
num_df["Cluster"] = labels
cluster_numeric_means = num_df.groupby("Cluster")[numeric_features].mean().round(1)

cluster_preview = pd.concat([cluster_sizes.set_index("Cluster"), cluster_numeric_means], axis=1).reset_index()

cluster_map = df.loc[idx_no_na, ["Company_Name","Industry_Sector","Ownership_Type","Location"]].copy()
cluster_map["Cluster"] = labels

# --- Association Rules ---
multi_cols = ["Adoption_Drivers","Gov_Associations","Industry_Partners","Tech_Partners","Policy_Influence"]
transactions = []
for _, row in df.iterrows():
    items = set()
    for c in multi_cols:
        if c in df.columns:
            val = str(row[c])
            if pd.notna(val) and val.strip():
                for token in [t.strip() for t in val.split(",") if t.strip()]:
                    items.add(f"{c}:{token}")
    for c in ["Industry_Sector","Ownership_Type","Preferred_Payment_Model","Current_Energy_Mix"]:
        items.add(f"{c}:{row[c]}")
    for c in ["ESG_Budget_USD","Hydrogen_Adoption_Budget_USD"]:
        v = float(row[c]); b = "Low" if v < 2e5 else ("Mid" if v < 1e6 else "High")
        items.add(f"{c}_BIN:{b}")
    transactions.append(items)
all_items = sorted(list(set().union(*transactions)))
basket = pd.DataFrame(False, index=np.arange(len(transactions)), columns=all_items)
for i, items in enumerate(transactions): basket.loc[i, list(items)] = True

freq = apriori(basket, min_support=support_min, use_colnames=True)
if not freq.empty:
    rules = association_rules(freq, metric="confidence", min_threshold=confidence_min)
    if not rules.empty:
        rules = rules.sort_values(["lift","confidence","support"], ascending=False).head(topN_rules).copy()
        rules["antecedents"] = rules["antecedents"].apply(lambda s: ", ".join(sorted(list(s))))
        rules["consequents"] = rules["consequents"].apply(lambda s: ", ".join(sorted(list(s))))
        rules_view = rules[["antecedents","consequents","support","confidence","lift"]].rename(columns={
            "antecedents":"Antecedents", "consequents":"Consequents",
            "support":"Support", "confidence":"Confidence", "lift":"Lift"
        })
    else:
        rules_view = pd.DataFrame({"Notice":["No rules meet the current thresholds. Try lowering support or confidence."]})
else:
    rules_view = pd.DataFrame({"Notice":["No frequent itemsets at this support level. Move the slider down to see rules."]})

# --- Regression (Ridge) ---
pre_reg = make_preprocess(numeric_features, categorical_features)
Xr = df[numeric_features + categorical_features]
yr = df[REG_TARGET].astype(float)
Xr_train, Xr_test, yr_train, yr_test = train_test_split(Xr, yr, test_size=test_size_val, random_state=42)
ridge = Pipeline(steps=[("pre", pre_reg), ("model", Ridge(alpha=alpha_val, random_state=42))])
ridge.fit(Xr_train, yr_train)
yr_pred = ridge.predict(Xr_test)
R2 = r2_score(yr_test, yr_pred); MAE = mean_absolute_error(yr_test, yr_pred); RMSE = np.sqrt(mean_squared_error(yr_test, yr_pred))

# ================== TABS ==================
tab_overview, tab_cls, tab_clu, tab_arm, tab_reg = st.tabs(["🧭 Overview","🔮 Classification","🧩 Clustering","🧷 Association Rules","📈 Regression"])

with tab_overview:
    st.markdown("### Overall Sustainability Snapshot")
    kpi_df = pd.DataFrame({
        "Metric":["Responses","Avg ESG Budget (USD)","Avg Willingness (USD)"],
        "Value":[len(df), df["ESG_Budget_USD"].mean(), df["Willingness_to_Spend_on_HydroChain_USD"].mean()]
    })
    fig_kpi = px.bar(kpi_df, x="Metric", y="Value", text=kpi_df["Value"].round(0),
                     color="Metric", color_discrete_sequence=px.colors.sequential.Greens)
    fig_kpi.update_traces(textposition="outside")
    fig_kpi.update_layout(showlegend=False, yaxis_title="", height=360)
    st.plotly_chart(fig_kpi, use_container_width=True)
    st.caption("High-level view of survey scale and the average budgets available for ESG initiatives and HydroChain adoption.")

    st.markdown("---")
    tmap_df = df.groupby(["Industry_Sector","Preferred_Payment_Model"]).size().reset_index(name="Respondents")
    fig_treemap = px.treemap(tmap_df, path=["Industry_Sector","Preferred_Payment_Model"], values="Respondents",
                             color="Respondents", color_continuous_scale="Greens")
    st.plotly_chart(fig_treemap, use_container_width=True)
    st.caption("Distribution of respondents by industry and preferred payment model, helping you spot where different commercial models resonate most.")

    colB1, colB2 = st.columns(2)
    with colB1:
        a_df = df["HydroChain_Adoption_Interest"].value_counts().reset_index()
        a_df.columns = ["Interest","Respondents"]
        fig_bar = px.bar(a_df, x="Interest", y="Respondents",
                         color="Interest", color_discrete_sequence=px.colors.sequential.Greens)
        st.plotly_chart(fig_bar, use_container_width=True)
        st.caption("Share of respondents who say Yes / Maybe / No to adopting HydroChain, indicating overall demand and fence-sitter potential.")
    with colB2:
        wi = df.groupby("Industry_Sector")["Willingness_to_Spend_on_HydroChain_USD"].mean().round(0).reset_index()
        fig_wi = px.bar(wi, x="Industry_Sector", y="Willingness_to_Spend_on_HydroChain_USD",
                        color="Industry_Sector", color_discrete_sequence=px.colors.sequential.Greens)
        fig_wi.update_layout(showlegend=False, yaxis_title="Avg Willingness (USD)")
        st.plotly_chart(fig_wi, use_container_width=True)
        st.caption("Average willingness to spend by sector, useful for prioritising which industries to target in the first go-to-market wave.")

    colC1, colC2, colC3 = st.columns(3)
    with colC1:
        sec_df = df["Industry_Sector"].value_counts().reset_index()
        sec_df.columns = ["Industry_Sector","Count"]
        fig_sec = px.pie(sec_df, names="Industry_Sector", values="Count",
                         color_discrete_sequence=px.colors.sequential.Greens, hole=0.4)
        fig_sec.update_layout(height=340)
        st.plotly_chart(fig_sec, use_container_width=True)
        st.caption("Composition of the sample across hard-to-abate sectors, indicating who is most present in this dataset.")
    with colC2:
        year_df = df["Carbon_Neutrality_Target_Year"].value_counts().sort_index().reset_index()
        year_df.columns = ["Target_Year","Count"]
        fig_year = px.bar(year_df, x="Target_Year", y="Count",
                          color="Target_Year", color_discrete_sequence=px.colors.sequential.Greens)
        fig_year.update_layout(showlegend=False, height=340)
        st.plotly_chart(fig_year, use_container_width=True)
        st.caption("Timeline of carbon-neutrality targets, which shows when different organisations expect to achieve net-zero ambitions.")
    with colC3:
        fig_esg = px.histogram(df, x="ESG_Budget_USD", nbins=30,
                               color_discrete_sequence=px.colors.sequential.Greens)
        fig_esg.update_layout(height=340, yaxis_title="Number of Companies")
        st.plotly_chart(fig_esg, use_container_width=True)
        st.caption("Distribution of ESG budgets across the sample, highlighting how many companies are operating at low, mid, or high spend levels.")

    colD1, colD2, colD3 = st.columns(3)
    with colD1:
        ha_df = df["Hydrogen_Awareness_Level"].value_counts().sort_index().reset_index()
        ha_df.columns = ["Awareness_Level","Count"]
        fig_ha = px.bar(ha_df, x="Awareness_Level", y="Count",
                        color="Awareness_Level", color_discrete_sequence=px.colors.sequential.Greens)
        fig_ha.update_layout(showlegend=False, height=320)
        st.plotly_chart(fig_ha, use_container_width=True)
        st.caption("How familiar decision-makers are with green hydrogen today, signalling the level of education and advisory support required.")
    with colD2:
        dm_df = df["Digital_Maturity_Score"].value_counts().sort_index().reset_index()
        dm_df.columns = ["Digital_Maturity_Score","Count"]
        fig_dm = px.bar(dm_df, x="Digital_Maturity_Score", y="Count",
                        color="Digital_Maturity_Score", color_discrete_sequence=px.colors.sequential.Greens)
        fig_dm.update_layout(showlegend=False, height=320)
        st.plotly_chart(fig_dm, use_container_width=True)
        st.caption("Readiness of organisations for advanced digital solutions like AI, IoT, and blockchain-based platforms such as HydroChain.")
    with colD3:
        iot_df = df["IoT_Infrastructure"].value_counts().reset_index()
        iot_df.columns = ["IoT_Infrastructure","Count"]
        fig_iot = px.bar(iot_df, x="IoT_Infrastructure", y="Count",
                         color="IoT_Infrastructure", color_discrete_sequence=px.colors.sequential.Greens)
        fig_iot.update_layout(showlegend=False, height=320)
        st.plotly_chart(fig_iot, use_container_width=True)
        st.caption("Current IoT infrastructure across respondents, showing how easily HydroChain can integrate with existing sensor networks.")

    colE1, colE2, colE3 = st.columns(3)
    with colE1:
        bt_df = df["Blockchain_Traceability_Used"].value_counts().reset_index()
        bt_df.columns = ["Blockchain_Traceability_Used","Count"]
        fig_bt = px.bar(bt_df, x="Blockchain_Traceability_Used", y="Count",
                        color="Blockchain_Traceability_Used", color_discrete_sequence=px.colors.sequential.Greens)
        fig_bt.update_layout(showlegend=False, height=320)
        st.plotly_chart(fig_bt, use_container_width=True)
        st.caption("Extent to which organisations already use blockchain-style traceability, indicating how new or familiar auditable supply chains will be.")
    with colE2:
        pilot_df = df["Participated_in_H2_Pilot"].value_counts().reset_index()
        pilot_df.columns = ["Participated_in_H2_Pilot","Count"]
        fig_pilot = px.bar(pilot_df, x="Participated_in_H2_Pilot", y="Count",
                           color="Participated_in_H2_Pilot", color_discrete_sequence=px.colors.sequential.Greens)
        fig_pilot.update_layout(showlegend=False, height=320)
        st.plotly_chart(fig_pilot, use_container_width=True)
        st.caption("Share of respondents who have already run hydrogen pilots, highlighting immediate early-adopter candidates for HydroChain.")
    with colE3:
        loc_df = df["Location"].value_counts().reset_index()
        loc_df.columns = ["Location","Count"]
        fig_loc = px.bar(loc_df, x="Location", y="Count",
                         color="Location", color_discrete_sequence=px.colors.sequential.Greens)
        fig_loc.update_layout(showlegend=False, height=320)
        st.plotly_chart(fig_loc, use_container_width=True)
        st.caption("Geographical spread across the UAE, suggesting which emirates and industrial hubs to prioritise in rollout plans.")

    colF1, colF2 = st.columns(2)
    with colF1:
        fig_tp = px.histogram(df, x="Transition_Potential_2030_percent", nbins=20,
                              color_discrete_sequence=px.colors.sequential.Greens)
        fig_tp.update_layout(height=360, xaxis_title="Transition Potential by 2030 (%)",
                             yaxis_title="Number of Companies")
        st.plotly_chart(fig_tp, use_container_width=True)
        st.caption("How much of each organisation’s operations could realistically transition to green hydrogen by 2030, indicating decarbonisation ambition and scope.")
    with colF2:
        fig_sc_bw = px.scatter(df, x="ESG_Budget_USD", y="Willingness_to_Spend_on_HydroChain_USD",
                               color="HydroChain_Adoption_Interest",
                               color_discrete_sequence=px.colors.sequential.Greens,
                               trendline="ols")
        fig_sc_bw.update_layout(height=360, xaxis_title="ESG Budget (USD)",
                                yaxis_title="Willingness to Spend on HydroChain (USD)")
        st.plotly_chart(fig_sc_bw, use_container_width=True)
        st.caption("Relationship between ESG budgets and willingness to spend on HydroChain, coloured by adoption interest to highlight high-potential leads.")

    colG1, colG2 = st.columns([1.1, 0.9])
    with colG1:
        fig_box = px.box(df, x="Industry_Sector", y="Willingness_to_Spend_on_HydroChain_USD",
                         color="Industry_Sector", color_discrete_sequence=px.colors.sequential.Greens)
        fig_box.update_layout(showlegend=False, height=360, xaxis_title="Industry Sector",
                              yaxis_title="Willingness to Spend (USD)")
        st.plotly_chart(fig_box, use_container_width=True)
        st.caption("Variation in budget appetite by sector, helping you see which industries contain both high-value and more constrained customers.")
    with colG2:
        corr_cols = ["Annual_Revenue_USD_million","ESG_Budget_USD",
                     "Hydrogen_Adoption_Budget_USD","Willingness_to_Spend_on_HydroChain_USD",
                     "Digital_Maturity_Score","Hydrogen_Awareness_Level",
                     "Transition_Potential_2030_percent","Monthly_Data_Collected_GB"]
        corr_df = df[corr_cols].corr()
        fig_corr, ax = plt.subplots(figsize=(4.5, 4))
        sns.heatmap(corr_df, annot=False, cmap="Greens", ax=ax)
        ax.set_title("Correlation Heatmap", fontsize=10)
        plt.xticks(rotation=90, fontsize=7)
        plt.yticks(fontsize=7)
        st.pyplot(fig_corr, use_container_width=True)
        st.caption("High-level view of how revenue, budgets, maturity scores and data volumes move together, guiding feature selection and strategic focus areas.")

with tab_cls:
    st.markdown("### Classification — Model Performance")
    st.plotly_chart(radar_fig, use_container_width=True)
    st.caption("The radar compares each model on Accuracy, Precision, Recall and F1. A larger filled area means stronger performance across these four metrics.")
    with st.expander("Model Metrics Table (Accuracy, Precision, Recall, F1)", expanded=False):
        st.dataframe(cls_df.style.background_gradient(cmap="Greens"), use_container_width=True, height=160)
        st.caption("Models are ordered by F1 score, which combines Precision and Recall into a single, balanced metric.")
    for name, fig in cls_figs:
        with st.expander(f"Confusion Matrix — {name[3:]}", expanded=False):
            st.pyplot(fig)
            st.caption("Confusion matrices show how often each class is predicted correctly versus misclassified, helping you understand specific error patterns.")
    for name, fig in roc_figs:
        with st.expander(f"ROC Curves — {name[4:]}", expanded=False):
            st.plotly_chart(fig, use_container_width=True)
            st.caption("ROC curves display the trade-off between catching positives (True Positive Rate) and avoiding false alarms (False Positive Rate). Higher AUC values indicate better separation between classes.")
    col1, col2 = st.columns(2)
    with col1:
        st.download_button("⬇️ Download Metrics (CSV)",
                           data=df_to_csv_bytes(cls_df),
                           file_name="classification_metrics.csv",
                           mime="text/csv")
    with col2:
        st.download_button("⬇️ Download Confusion Matrices (ZIP)",
                           data=figs_to_zip_bytes(cls_figs, base_prefix="cls"),
                           file_name="classification_cms.zip",
                           mime="application/zip")

with tab_clu:
    st.markdown("### Clustering — Segments and Quality")
    if not sil_df.empty:
        fig_sil = px.line(sil_df, x="k", y="silhouette", markers=True, title="Silhouette vs K (higher is better)",
                          color_discrete_sequence=px.colors.sequential.Greens)
        st.plotly_chart(fig_sil, use_container_width=True)
        st.caption("Silhouette scores help you judge how well-separated the clusters are for each value of K; higher scores suggest clearer, more meaningful segments.")
        db_row = sil_df.loc[sil_df["k"]==best_k]
        if not db_row.empty:
            db_k = float(db_row["davies_bouldin"].values[0])
            sil_k = float(db_row["silhouette"].values[0])
            st.write(f"**Selected K:** {best_k} | **Davies-Bouldin:** {db_k:.3f} | **Silhouette (K={best_k}):** {sil_k:.3f}")
            st.caption("Davies–Bouldin complements Silhouette: lower values indicate compact, well-separated clusters and therefore cleaner segmentation.")
    pca_df = pd.DataFrame(X2, columns=["PC1","PC2"])
    pca_df["Cluster"] = labels
    pca_df["Company_Name"] = df.loc[idx_no_na,"Company_Name"].values
    fig_sc = px.scatter(pca_df, x="PC1", y="PC2", color="Cluster", hover_data=["Company_Name"],
                        color_continuous_scale="Greens")
    st.plotly_chart(fig_sc, use_container_width=True)
    st.caption("Two-dimensional view of clusters after PCA reduction. Points that sit close together represent similar companies; colours indicate their assigned cluster.")
    st.markdown("**Cluster Summary**")
    st.dataframe(cluster_preview.style.background_gradient(cmap="Greens"), use_container_width=True, height=140)
    st.caption("Cluster summary combines segment size and average numeric attributes, helping you label clusters such as ‘high-budget pioneers’ or ‘smaller, cost-sensitive followers’.")
    st.markdown("**Interactive Mapping (sample rows)**")
    st.dataframe(cluster_map.head(200), use_container_width=True, height=200)
    st.caption("Sample rows mapping companies to clusters and key descriptors. Export and filter further for detailed account planning.")

with tab_arm:
    st.markdown("### Association Rules — Patterns in Behaviour")
    st.dataframe(rules_view.style.background_gradient(cmap="Greens") if "Support" in rules_view.columns else rules_view,
                 use_container_width=True, height=200)
    st.caption("Each rule captures a pattern of items that tend to occur together. Support shows how common the pattern is, Confidence shows how reliable it is, and Lift indicates how strong the relationship is relative to chance.")
    if "Lift" in rules_view.columns:
        top_rules = rules_view.head(15)
        fig_lift = px.bar(top_rules, x="Antecedents", y="Lift", color="Confidence",
                          color_discrete_sequence=px.colors.sequential.Greens)
        fig_lift.update_layout(xaxis_title="Antecedents", yaxis_title="Lift", height=420)
        st.plotly_chart(fig_lift, use_container_width=True)
        st.caption("High-lift rules point to powerful combinations — for example, certain industries plus payment preferences and policy drivers — that you can turn into targeted commercial offers.")
    st.download_button("⬇️ Download Rules (CSV)", data=df_to_csv_bytes(rules_view), file_name="association_rules.csv", mime="text/csv")

with tab_reg:
    st.markdown("### Regression — Budget Sensitivity")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("R²", f"{R2:.3f}")
    c2.metric("MAE (USD)", f"{MAE:,.0f}")
    c3.metric("RMSE (USD)", f"{RMSE:,.0f}")
    c4.metric("α (Ridge)", f"{alpha_val:.2f}")
    st.caption("R² shows how much of the variation in willingness-to-spend the model can explain. MAE and RMSE summarise typical error sizes in dollars, while α controls how strongly the model penalises overly complex patterns to avoid overfitting.")
    reg_df = pd.DataFrame({"Actual":yr_test, "Predicted":yr_pred, "Residual":yr_pred-yr_test})
    fig_ap = px.scatter(reg_df, x="Actual", y="Predicted", trendline="ols", color="Residual",
                        color_continuous_scale="Greens")
    fig_ap.update_layout(height=420, title="Actual vs Predicted")
    st.plotly_chart(fig_ap, use_container_width=True)
    st.caption("Comparison of actual versus predicted spend levels. Points close to the diagonal indicate good predictions; strong deviations highlight where the model struggles.")
    fig_res = px.histogram(reg_df, x="Residual", nbins=40, marginal="box",
                           color_discrete_sequence=px.colors.sequential.Greens)
    fig_res.update_layout(height=420, title="Residuals Distribution")
    st.plotly_chart(fig_res, use_container_width=True)
    st.caption("Residuals clustered tightly around zero suggest a well-calibrated model. Wide or skewed residuals indicate bias or volatility in predictions.")
    metrics_df = pd.DataFrame([{"R2":R2, "MAE":MAE, "RMSE":RMSE, "Alpha":alpha_val}])
    col1, col2 = st.columns(2)
    with col1:
        st.download_button("⬇️ Regression Metrics (CSV)", data=df_to_csv_bytes(metrics_df), file_name="regression_metrics.csv", mime="text/csv")
    with col2:
        st.download_button("⬇️ Residuals CSV", data=df_to_csv_bytes(reg_df), file_name="regression_residuals.csv", mime="text/csv")
