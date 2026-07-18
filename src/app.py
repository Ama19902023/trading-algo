import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import pickle
import sys
sys.path.append('src')

from data import get_data
from features import add_features
from backtest import backtest
from lightgbm import LGBMClassifier
from sklearn.model_selection import TimeSeriesSplit

FEATURES = [
    'ema_20', 'ema_50', 'ema_200',
    'macd', 'macd_signal', 'macd_diff',
    'rsi', 'stoch', 'atr',
    'bb_high', 'bb_low', 'bb_width',
    'obv', 'return_1d', 'return_5d',
    'return_20d', 'volatility_20d'
]

st.set_page_config(
    page_title="Trading Algo Dashboard",
    page_icon="📈",
    layout="wide"
)

st.title("📈 Trading Algo — ML Signal Dashboard")
st.markdown("*LightGBM + Walk-Forward Backtest — NQ Futures*")

# Sidebar
st.sidebar.title("⚙️ Paramètres")
ticker = st.sidebar.selectbox("Instrument", ["NQ=F", "ES=F", "^FCHI"])
period = st.sidebar.selectbox("Période", ["1y", "2y", "5y"])

if st.sidebar.button("🚀 Lancer le backtest"):
    with st.spinner("Téléchargement des données..."):
        df = get_data(ticker, period=period)
        df = add_features(df)

    with st.spinner("Entraînement du modèle walk-forward..."):
        X = df[FEATURES]
        y = df['target']
        tscv = TimeSeriesSplit(n_splits=5)
        df['signal'] = 0

        for train_idx, test_idx in tscv.split(X):
            X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
            y_train = y.iloc[train_idx]
            model = LGBMClassifier(
                n_estimators=200,
                learning_rate=0.05,
                max_depth=4,
                num_leaves=15,
                random_state=42,
                verbose=-1
            )
            model.fit(X_train, y_train)
            df.iloc[test_idx, df.columns.get_loc('signal')] = model.predict(X_test)

    df_bt, stats = backtest(df, model)
    st.session_state['df_bt'] = df_bt
    st.session_state['stats'] = stats
    st.session_state['model'] = model

if 'stats' in st.session_state:
    df_bt = st.session_state['df_bt']
    stats = st.session_state['stats']
    model = st.session_state['model']

    # KPIs
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Return Stratégie", stats['Return Total Stratégie'])
    col2.metric("Sharpe Ratio", stats['Sharpe Ratio'])
    col3.metric("Max Drawdown", stats['Max Drawdown'])
    col4.metric("Win Rate", stats['Win Rate'])

    # Equity curve
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df_bt.index,
        y=df_bt['equity_strategy'],
        name='Stratégie ML',
        line=dict(color='#00ff88', width=2)
    ))
    fig.add_trace(go.Scatter(
        x=df_bt.index,
        y=df_bt['equity_strategy'],
        name='Stratégie ML',
        line=dict(color='#00ff88', width=2)
    ))