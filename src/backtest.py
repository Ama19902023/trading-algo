import pandas as pd
import numpy as np
import pickle
from data import get_data
from features import add_features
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

def backtest(df: pd.DataFrame, model) -> tuple:
    """Backteste la stratégie ML vs Buy & Hold."""
    
    df = df.copy()
    
    # Returns journaliers
    df['market_return'] = df['Close'].pct_change()
    
    # Stratégie : long si signal=1, cash si signal=0
    df['strategy_return'] = df['signal'].shift(1) * df['market_return']
    
    # Equity curves
    df['equity_market'] = (1 + df['market_return']).cumprod()
    df['equity_strategy'] = (1 + df['strategy_return']).cumprod()
    
    # Stats
    n_days = len(df)
    n_years = n_days / 252
    
    market_total = df['equity_market'].iloc[-1] - 1
    strategy_total = df['equity_strategy'].iloc[-1] - 1
    
    market_annual = (1 + market_total) ** (1/n_years) - 1
    strategy_annual = (1 + strategy_total) ** (1/n_years) - 1
    
    # Sharpe ratio
    sharpe = (df['strategy_return'].mean() / df['strategy_return'].std()) * np.sqrt(252)
    
    # Max drawdown
    rolling_max = df['equity_strategy'].cummax()
    drawdown = (df['equity_strategy'] - rolling_max) / rolling_max
    max_dd = drawdown.min()
    
    # Win rate
    wins = (df['strategy_return'] > 0).sum()
    total_trades = (df['signal'] == 1).sum()
    winrate = wins / total_trades if total_trades > 0 else 0
    
    stats = {
        'Return Total Stratégie': f"{strategy_total:.1%}",
        'Return Total Buy&Hold': f"{market_total:.1%}",
        'Return Annuel Stratégie': f"{strategy_annual:.1%}",
        'Return Annuel Buy&Hold': f"{market_annual:.1%}",
        'Sharpe Ratio': f"{sharpe:.2f}",
        'Max Drawdown': f"{max_dd:.1%}",
        'Win Rate': f"{winrate:.1%}",
        'Nombre de trades': total_trades
    }
    
    print("\n📊 Résultats du backtest :")
    for k, v in stats.items():
        print(f"  {k}: {v}")
    
    return df, stats


if __name__ == "__main__":
    # Données
    df = get_data("NQ=F", period="2y")
    df = add_features(df)
    
    X = df[FEATURES]
    y = df['target']
    
    # Walk-forward : train sur passé, predict sur futur uniquement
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
    
    # Backtest walk-forward
    df_bt, stats = backtest(df, model)
    
    # Sauvegarde
    with open('data/model.pkl', 'wb') as f:
        pickle.dump(model, f)
    
    df_bt.to_csv('data/backtest_results.csv')
    print("\n✅ Résultats sauvegardés dans data/backtest_results.csv")