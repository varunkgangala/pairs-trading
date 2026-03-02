import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

import plotly.express as px

st.set_page_config(
    page_title="AI Stock Pairs Trading",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ========================
# Sidebar – Controls
# ========================
st.sidebar.title("Settings")

stocks = st.sidebar.multiselect(
    "Select Stocks (NSE tickers)",
    options=[
        "RELIANCE.NS","TCS.NS","INFY.NS","HDFCBANK.NS","ICICIBANK.NS",
        "SBIN.NS","HINDUNILVR.NS","ITC.NS","LT.NS","AXISBANK.NS"
    ],
    default=[
        "RELIANCE.NS","TCS.NS","INFY.NS","HDFCBANK.NS"
    ]
)

start_date = st.sidebar.date_input(
    "Start Date", value=pd.to_datetime("2020-01-01")
)

clusters = st.sidebar.slider("Clusters", 2, 6, 3)

st.sidebar.markdown("---")
st.sidebar.markdown("Built with 📊 Streamlit + ML")

# ========================
# Header
# ========================
st.title("📈 AI Stock Pairs Trading Dashboard")
st.write("""
Interactive dashboard for **unsupervised clustering**, **3D visualisation**, 
and **pairs trading strategy** using Z-score signals.
""")

# ========================
# Download Data
# ========================
@st.cache_data
def fetch_data(stocks, start):
    df = yf.download(stocks, start=start, auto_adjust=True)["Close"]
    return df

if len(stocks) < 2:
    st.error("Select at least 2 tickers")
    st.stop()

prices = fetch_data(stocks, start_date)
returns = prices.pct_change().dropna()

# ========================
# Feature Engine
# ========================
features = pd.DataFrame(index=stocks)
features["mean_return"] = returns.mean()
features["volatility"] = returns.std()

max_dd = {}
for s in stocks:
    price = prices[s].dropna()
    max_dd[s] = (price / price.cummax() - 1).min()

features["max_drawdown"] = pd.Series(max_dd)
features = features.dropna()

# ========================
# Clustering
# ========================
X = StandardScaler().fit_transform(features)
kmeans = KMeans(n_clusters=clusters, random_state=42, n_init=10)
features["cluster"] = kmeans.fit_predict(X)

# ========================
# 3D PCA Plot
# ========================
pca = PCA(n_components=3)
coords = pca.fit_transform(X)

features["PC1"], features["PC2"], features["PC3"] = coords[:,0], coords[:,1], coords[:,2]

st.subheader("🔹 3D PCA Clusters")
fig3d = px.scatter_3d(
    features, x="PC1", y="PC2", z="PC3",
    color="cluster", symbol=features.index,
    hover_name=features.index,
    title="Stock Clusters in 3D Space"
)
st.plotly_chart(fig3d, use_container_width=True)

# ========================
# Pairs Trading Section
# ========================
st.subheader("🔹 Pairs Trading Signals")

cluster_choice = st.selectbox(
    "Choose Cluster", sorted(features["cluster"].unique())
)
cluster_stocks = features[features["cluster"] == cluster_choice].index.tolist()

pair = st.multiselect(
    "Select Pair (2 stocks)",
    options=cluster_stocks,
    default=cluster_stocks[:2],
    max_selections=2
)

def get_spread_z(stockA, stockB):
    spread = prices[stockA] - prices[stockB]
    z = (spread - spread.mean()) / spread.std()
    return spread.dropna(), z.dropna()

if len(pair) == 2:
    s, z = get_spread_z(pair[0], pair[1])

    st.write(f"### Spread: {pair[0]} – {pair[1]}")
    st.line_chart(s)

    st.write("### Z-Score")
    st.line_chart(z)

    # Metrics summary
    st.markdown("#### 🧮 Stats Summary")
    st.write({
        "Mean Z-Score": float(z.mean()),
        "Volatility Z-Score": float(z.std())
    })
else:
    st.info("Select **two stocks** for pairs trading")

st.markdown("---")
st.caption("Dashboard powered by Streamlit and scikit-learn")