import pandas as pd
import numpy as np
import ta

def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Ajoute les indicateurs techniques comme features ML."""
    
    # Trend
    df['ema_20'] = ta.trend.ema_indicator(df['Close'], window=20)
    df['ema_50'] = ta.trend.ema_indicator(df['Close'], window=50)
    df['ema_200'] = ta.trend.ema_indicator(df['Close'], window=200)
    df['macd'] = ta.trend.macd(df['Close'])
    df['macd_signal'] = ta.trend.macd_signal(df['Close'])
    df['macd_diff'] = ta.trend.macd_diff(df['Close'])
    
    # Momentum
    df['rsi'] = ta.momentum.rsi(df['Close'], window=14)
    df['stoch'] = ta.momentum.stoch(df['High'], df['Low'], df['Close'])
    
    # Volatilité
    df['atr'] = ta.volatility.average_true_range(df['High'], df['Low'], df['Close'])
    df['bb_high'] = ta.volatility.bollinger_hband(df['Close'])
    df['bb_low'] = ta.volatility.bollinger_lband(df['Close'])
    df['bb_width'] = (df['bb_high'] - df['bb_low']) / df['Close']
    
    # Volume
    df['obv'] = ta.volume.on_balance_volume(df['Close'], df['Volume'])
    
    # Price features
    df['return_1d'] = df['Close'].pct_change(1)
    df['return_5d'] = df['Close'].pct_change(5)
    df['return_20d'] = df['Close'].pct_change(20)
    df['volatility_20d'] = df['return_1d'].rolling(20).std()
    
    # Target : direction J+1
    df['target'] = (df['Close'].shift(-1) > df['Close']).astype(int)
    
    df = df.dropna()
    return df

if __name__ == "__main__":
    from data import get_data
    df = get_data("NQ=F")
    df = add_features(df)
    print(f"✅ {len(df)} lignes, {len(df.columns)} features")
    print(df.tail())