# 📈 Trading Algo — ML Signal Dashboard

Système de trading algorithmique basé sur **LightGBM** avec backtesting walk-forward.

## 🎯 Fonctionnalités
- Signaux ML sur NQ, ES, CAC40
- Walk-forward backtest (pas de data leakage)
- Dashboard interactif Streamlit + Plotly
- Feature importance des indicateurs techniques
- Signal du jour (Long/Cash)

## 📊 Résultats (NQ Futures, 2 ans)
- Win Rate : ~53.5%
- Max Drawdown : -15.1%
- Walk-forward validé sur 5 folds

## 🛠️ Stack technique
- **ML** : LightGBM
- **Data** : Yahoo Finance
- **Backtest** : Walk-Forward TimeSeriesSplit
- **Dashboard** : Streamlit + Plotly
- **Features** : 17 indicateurs techniques (RSI, MACD, ATR, BB...)

## 🚀 Installation
```bash
git clone https://github.com/Ama19902023/trading-algo.git
cd trading-algo
pip install -r requirements.txt
streamlit run src/app.py
```

## 👤 Auteur
Amine Meddour — Actuaire Senior | Quant | IA