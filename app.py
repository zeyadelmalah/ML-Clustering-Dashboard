import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN, MeanShift, estimate_bandwidth
from sklearn.mixture import GaussianMixture
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score

st.set_page_config(page_title="Clustering Analytics | ML Project", page_icon="📊", layout="wide")

st.markdown("""
<style>
.block-container {padding-top: 1.5rem; padding-bottom: 2rem;}
[data-testid="stMetric"] {background: rgba(120,120,120,.08); padding: 14px; border-radius: 12px;}
.hero {padding: 1.4rem 1.6rem; border-radius: 16px; background: linear-gradient(120deg,#10243a,#174c68); color: white; margin-bottom: 1rem;}
.hero h1 {margin:0; font-size:2rem;}
.hero p {margin:.45rem 0 0 0; opacity:.86;}
</style>
""", unsafe_allow_html=True)

@st.cache_data(show_spinner=False)
def load_data(uploaded_file):
    if uploaded_file is not None:
        return pd.read_csv(uploaded_file)
    return pd.read_csv("Train-selected-columns.csv")

@st.cache_data(show_spinner=False)
def prepare_data(df):
    work = df.drop(columns=["ID"], errors="ignore").copy()
    categorical_cols = [c for c in ["Warehouse_block", "Mode_of_Shipment", "Gender"] if c in work.columns]
    encoded = pd.get_dummies(work, columns=categorical_cols, dtype=int)
    if "Product_importance" in encoded.columns:
        encoded["Product_importance"] = work["Product_importance"].map(
            {"low": 1, "medium": 2, "high": 3}
        )
    encoded = encoded.fillna(encoded.median(numeric_only=True))
    scaler = StandardScaler()
    scaled = scaler.fit_transform(encoded)
    return encoded, pd.DataFrame(scaled, columns=encoded.columns, index=encoded.index)

@st.cache_data(show_spinner=False)
def get_pca(scaled_df):
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(scaled_df)
    return pd.DataFrame(coords, columns=["PC1", "PC2"]), pca.explained_variance_ratio_

def evaluate(labels, X):
    labels = np.asarray(labels)
    mask = labels != -1
    clean_labels = labels[mask]
    clean_X = X.iloc[np.where(mask)[0]]
    n_clusters = len(set(clean_labels))
    noise_count = int((labels == -1).sum())
    result = {
        "Clusters": n_clusters,
        "Noise points": noise_count,
        "Noise %": round(noise_count / len(labels) * 100, 2)
    }
    if n_clusters >= 2 and len(clean_labels) > n_clusters:
        result["Silhouette"] = round(float(silhouette_score(clean_X, clean_labels)), 4)
        result["Davies-Bouldin"] = round(float(davies_bouldin_score(clean_X, clean_labels)), 4)
        result["Calinski-Harabasz"] = round(float(calinski_harabasz_score(clean_X, clean_labels)), 2)
    else:
        result["Silhouette"] = np.nan
        result["Davies-Bouldin"] = np.nan
        result["Calinski-Harabasz"] = np.nan
    return result

@st.cache_data(show_spinner="Training clustering models and calculating metrics...")
def run_models(scaled_df, k, eps, min_samples, bandwidth_quantile):
    X = scaled_df
    labels = {}
    labels["K-Means"] = KMeans(n_clusters=k, random_state=42, n_init=10).fit_predict(X)
    labels["Hierarchical"] = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(X)
    labels["DBSCAN"] = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(X)
    labels["GMM"] = GaussianMixture(n_components=k, random_state=42, n_init=5).fit_predict(X)

    # Keep the same bandwidth-estimation approach as the original notebook.
    sample_n = min(1000, len(X))
    bandwidth = estimate_bandwidth(
        X, quantile=bandwidth_quantile, n_samples=sample_n, random_state=42
    )
    if not np.isfinite(bandwidth) or bandwidth <= 0:
        bandwidth = None
    labels["Mean Shift"] = MeanShift(
        bandwidth=bandwidth, bin_seeding=True
    ).fit_predict(X)
    return labels, bandwidth

st.markdown("""
<div class="hero">
  <h1>Clustering Analytics Dashboard</h1>
  <p>Exploratory analysis · Unsupervised learning · Model evaluation · Cluster insights</p>
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.header("Dashboard Controls")
    uploaded = st.file_uploader("Upload dataset (CSV)", type=["csv"])
    st.caption("If no file is uploaded, the app reads Train-selected-columns.csv from this folder.")
    st.divider()
    st.subheader("Model parameters")
    k = st.slider("Number of clusters (K)", 2, 10, 3)
    eps = st.slider("DBSCAN eps", 0.1, 2.0, 0.5, 0.05)
    min_samples = st.slider("DBSCAN min_samples", 2, 20, 5)
    bandwidth_q = st.slider("Mean Shift bandwidth quantile", 0.05, 0.50, 0.20, 0.05)

try:
    df = load_data(uploaded)
except Exception as e:
    st.error(f"Could not load the dataset: {e}")
    st.stop()

if df.empty:
    st.error("The uploaded dataset is empty.")
    st.stop()

encoded, scaled = prepare_data(df)
pca_df, explained = get_pca(scaled)

tab_overview, tab_eda, tab_models, tab_compare, tab_insights = st.tabs([
    "Overview", "Data Exploration", "Clustering", "Model Comparison", "Cluster Insights"
])

with tab_overview:
    st.subheader("Project overview")
    st.write("This project applies unsupervised clustering algorithms to shipping and customer-related data, then compares their grouping behavior using internal clustering metrics.")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Records", f"{len(df):,}")
    c2.metric("Original features", len(df.columns))
    c3.metric("Encoded features", encoded.shape[1])
    c4.metric("Algorithms", "5")
    st.markdown("#### Dataset preview")
    st.dataframe(df.head(12), use_container_width=True)
    st.markdown("#### Data quality snapshot")
    q1, q2, q3 = st.columns(3)
    q1.metric("Missing values", int(df.isna().sum().sum()))
    q2.metric("Duplicate rows", int(df.duplicated().sum()))
    q3.metric("Numeric features", len(df.select_dtypes(include=np.number).columns))
    st.caption("ID is excluded from model training, matching the original notebook's preprocessing.")

with tab_eda:
    st.subheader("Explore the dataset")
    numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
    categorical_cols = df.select_dtypes(exclude=np.number).columns.tolist()
    left, right = st.columns(2)
    with left:
        st.markdown("#### Numeric feature distribution")
        if numeric_cols:
            selected_num = st.selectbox("Choose numeric feature", numeric_cols, key="num_dist")
            fig = px.histogram(df, x=selected_num, nbins=30, marginal="box", title=f"Distribution of {selected_num}")
            st.plotly_chart(fig, use_container_width=True)
    with right:
        st.markdown("#### Categorical breakdown")
        if categorical_cols:
            selected_cat = st.selectbox("Choose categorical feature", categorical_cols, key="cat_dist")
            counts = df[selected_cat].astype(str).value_counts().reset_index()
            counts.columns = [selected_cat, "Count"]
            fig = px.bar(counts, x=selected_cat, y="Count", title=f"{selected_cat} counts")
            st.plotly_chart(fig, use_container_width=True)
    st.markdown("#### Correlation heatmap")
    if len(numeric_cols) > 1:
        corr = df[numeric_cols].corr(numeric_only=True)
        fig = px.imshow(corr, text_auto=".2f", aspect="auto", color_continuous_scale="RdBu_r", title="Numeric feature correlations")
        st.plotly_chart(fig, use_container_width=True)
    st.markdown("#### Missing values by column")
    missing = df.isna().sum().rename("Missing values").reset_index()
    missing.columns = ["Feature", "Missing values"]
    st.dataframe(missing, use_container_width=True, hide_index=True)

with st.spinner("Fitting models using the selected parameters..."):
    labels_by_model, estimated_bandwidth = run_models(scaled, k, eps, min_samples, bandwidth_q)

comparison_rows = []
for model_name, model_labels in labels_by_model.items():
    row = {"Algorithm": model_name}
    row.update(evaluate(model_labels, scaled))
    comparison_rows.append(row)
comparison = pd.DataFrame(comparison_rows)

with tab_models:
    st.subheader("Explore clustering results")
    selected_model = st.selectbox("Select algorithm", list(labels_by_model.keys()))
    labels = labels_by_model[selected_model]
    eval_result = evaluate(labels, scaled)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Clusters found", eval_result["Clusters"])
    m2.metric("Noise points", f'{eval_result["Noise points"]:,}')
    m3.metric("Silhouette", "N/A" if pd.isna(eval_result["Silhouette"]) else eval_result["Silhouette"])
    m4.metric("Noise share", f'{eval_result["Noise %"]}%')
    plot_df = pca_df.copy()
    plot_df["Cluster"] = labels.astype(str)
    fig = px.scatter(
        plot_df, x="PC1", y="PC2", color="Cluster",
        title=f"{selected_model} clusters projected onto PCA components",
        opacity=0.68, render_mode="webgl"
    )
    fig.update_traces(marker={"size": 5})
    st.plotly_chart(fig, use_container_width=True)
    st.caption(f"PCA explained variance: PC1 {explained[0]*100:.1f}% · PC2 {explained[1]*100:.1f}% · Total {sum(explained)*100:.1f}%")
    if selected_model == "DBSCAN":
        st.info("DBSCAN labels -1 as noise. Noise points are excluded from the three internal metrics, matching the original notebook's evaluation approach.")
    if selected_model == "Mean Shift" and eval_result["Clusters"] < 2:
        st.warning("Mean Shift found fewer than two clusters with the current bandwidth setting, so the three clustering metrics are not available.")
    st.markdown("#### Cluster sizes")
    sizes = pd.Series(labels, name="Cluster").value_counts().sort_index().rename_axis("Cluster").reset_index(name="Records")
    sizes["Cluster"] = sizes["Cluster"].astype(str)
    fig = px.bar(sizes, x="Cluster", y="Records", title="Number of records in each cluster")
    st.plotly_chart(fig, use_container_width=True)

with tab_compare:
    st.subheader("Compare all five algorithms")
    st.write("Silhouette: higher is better. Davies-Bouldin: lower is better. Calinski-Harabasz: higher is generally better.")
    st.dataframe(comparison, use_container_width=True, hide_index=True)
    valid = comparison.dropna(subset=["Silhouette"])
    if not valid.empty:
        fig = px.bar(valid, x="Algorithm", y="Silhouette", title="Silhouette score comparison", text_auto=".3f")
        st.plotly_chart(fig, use_container_width=True)
    st.download_button(
        "Download model comparison (CSV)",
        data=comparison.to_csv(index=False).encode("utf-8"),
        file_name="clustering_model_comparison.csv",
        mime="text/csv"
    )
    st.caption(f"Estimated Mean Shift bandwidth at the current quantile: {estimated_bandwidth:.4f}" if estimated_bandwidth else "Mean Shift bandwidth could not be estimated as a positive value.")

with tab_insights:
    st.subheader("Understand the clusters")
    insight_model = st.selectbox("Choose algorithm for feature profiling", list(labels_by_model.keys()), key="insight_model")
    insight_labels = labels_by_model[insight_model]
    profile = df.copy()
    profile["Cluster"] = insight_labels
    profile_numeric = profile.select_dtypes(include=np.number).drop(columns=["ID"], errors="ignore")
    if len(profile_numeric.columns):
        means = profile.groupby("Cluster")[profile_numeric.columns].mean().round(2)
        st.markdown("#### Average numeric feature values by cluster")
        st.dataframe(means, use_container_width=True)
        feature = st.selectbox("Feature to compare across clusters", profile_numeric.columns.tolist())
        chart_data = profile.groupby("Cluster")[feature].mean().reset_index()
        chart_data["Cluster"] = chart_data["Cluster"].astype(str)
        fig = px.bar(chart_data, x="Cluster", y=feature, title=f"Average {feature} by cluster", text_auto=".2f")
        st.plotly_chart(fig, use_container_width=True)
    st.markdown("#### Categorical composition")
    cats = profile.select_dtypes(exclude=np.number).columns.tolist()
    if cats:
        cat_feature = st.selectbox("Categorical feature", cats)
        counts = profile.groupby(["Cluster", cat_feature], dropna=False).size().reset_index(name="Records")
        counts["Cluster"] = counts["Cluster"].astype(str)
        fig = px.bar(counts, x="Cluster", y="Records", color=cat_feature, barmode="stack", title=f"{cat_feature} composition by cluster")
        st.plotly_chart(fig, use_container_width=True)
    st.caption("Cluster IDs are algorithm-specific labels; for example, Cluster 0 in K-Means is not necessarily equivalent to Cluster 0 in GMM.")

st.divider()
st.caption("Built with Python, Streamlit, Plotly and scikit-learn · Results are recalculated from the uploaded dataset and selected parameters.")
