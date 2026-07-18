import yfinance as yf
import pandas as pd

def get_data(ticker: str = "NQ=F", period: str = "2y", interval: str = "1d") -> pd.DataFrame:
    """Télécharge les données de marché via Yahoo Finance."""
    df = yf.download(ticker, period=period, interval=interval, auto_adjust=True)
    df.columns = df.columns.droplevel(1) if isinstance(df.columns, pd.MultiIndex) else df.columns
    df = df.dropna()
    print(f"✅ {ticker} — {len(df)} bougies téléchargées")
    return df

if __name__ == "__main__":
    # Test
    df = get_data("NQ=F")
    print(df.tail())
    
    df2 = get_data("ES=F")
    print(df2.tail())
    
    df3 = get_data("^FCHI")  # CAC40
    print(df3.tail())