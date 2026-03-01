# =========================
# Pairs Trading via Clustering (Indian Stocks)
# FINAL FIXED VERSION
# =========================

import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

import plotly.express as px

# -------------------------
# Streamlit Config
# -------------------------
st.set_page_config(layout="wide")
st.title("📈 Pairs Trading via Unsupervised Clustering (NSE Stocks)")

# -------------------------
# Stock Universe
# -------------------------
stocks = [
    "RELIANCE.NS",
    "TCS.NS",
    "INFY.NS",
    "HDFCBANK.NS",
    "ICICIBANK.NS",
    "SBIN.NS",
    "HINDUNILVR.NS",
    "ITC.NS",
    "LT.NS",
    "AXISBANK.NS"
]

# -------------------------
# Load Price Data (IMPORTANT FIX)
# -------------------------
@st.cache_data
def load_prices():
    prices = yf.download(
        stocks,
        start="2020-01-01",
        auto_adjust=True,
        progress=False
    )["Close"]  # 🔥 FIX HERE
    return prices

prices = load_prices()

# -------------------------
# Returns
# -------------------------
returns = prices.pct_change().dropna()

# -------------------------
# Feature Engineering
# -------------------------
features = pd.DataFrame(index=stocks)

features["mean_return"] = returns.mean()
features["volatility"] = returns.std()

# Max Drawdown (Safe)
max_dd = {}
for stock in stocks:
    price = prices[stock].dropna()
    max_dd[stock] = (price / price.cummax() - 1).min()

features["max_drawdown"] = pd.Series(max_dd)

# 🔥 Remove NaNs
features = features.dropna()

# -------------------------
# Scaling
# -------------------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(features)

# -------------------------
# Clustering
# -------------------------
k = st.slider("Number of Clusters", 2, 5, 3)

kmeans = KMeans(
    n_clusters=k,
    random_state=42,
    n_init=10
)

features["cluster"] = kmeans.fit_predict(X_scaled)

# -------------------------
# PCA (3D)
# -------------------------
pca = PCA(n_components=3)
X_3d = pca.fit_transform(X_scaled)

features["PC1"] = X_3d[:, 0]
features["PC2"] = X_3d[:, 1]
features["PC3"] = X_3d[:, 2]

# -------------------------
# 3D Visualization
# -------------------------
st.subheader("🧠 3D PCA Clustering")

fig_3d = px.scatter_3d(
    features,
    x="PC1",
    y="PC2",
    z="PC3",
    color="cluster",
    text=features.index,
    title="Stock Clusters (PCA 3D)"
)

fig_3d.update_traces(marker=dict(size=7))
st.plotly_chart(fig_3d, use_container_width=True)

# -------------------------
# Pairs Trading
# -------------------------
st.subheader("📊 Pairs Trading Strategy")

cluster_id = st.selectbox(
    "Select Cluster",
    sorted(features["cluster"].unique())
)

cluster_stocks = features[
    features["cluster"] == cluster_id
].index.tolist()

pair = st.multiselect(
    "Select TWO stocks from the same cluster",
    cluster_stocks,
    max_selections=2
)

# -------------------------
# Spread & Z-score
# -------------------------
def compute_spread_zscore(stock_a, stock_b):
    spread = prices[stock_a] - prices[stock_b]
    spread = spread.dropna()
    zscore = (spread - spread.mean()) / spread.std()
    return spread, zscore

if len(pair) == 2:
    a, b = pair

    spread, z = compute_spread_zscore(a, b)

    st.write(f"### Spread: {a} − {b}")
    st.line_chart(spread, height=300)

    st.write("### Z-Score")
    st.line_chart(z, height=300)

    st.markdown(
        """
        **Trading Rules**
        - Z > +2 → Short spread  
        - Z < -2 → Long spread  
        - Exit at Z ≈ 0  
        """
    )

# -------------------------
# Footer
# -------------------------
st.markdown("---")
st.markdown("Built with **Unsupervised Learning, PCA (3D), and Streamlit**")