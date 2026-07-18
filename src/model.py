import pandas as pd
import numpy as np
from lightgbm import LGBMClassifier
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import accuracy_score, classification_report
import pickle

FEATURES = [
    'ema_20', 'ema_50', 'ema_200',
    'macd', 'macd_signal', 'macd_diff',
    'rsi', 'stoch', 'atr',
    'bb_high', 'bb_low', 'bb_width',
    'obv', 'return_1d', 'return_5d',
    'return_20d', 'volatility_20d'
]

def train_model(df: pd.DataFrame):
    """Entraîne un LightGBM sur les features techniques."""
    
    X = df[FEATURES]
    y = df['target']
    
    # TimeSeriesSplit — pas de data leakage
    tscv = TimeSeriesSplit(n_splits=5)
    
    scores = []
    for fold, (train_idx, val_idx) in enumerate(tscv.split(X)):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
        
        model = LGBMClassifier(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=6,
            num_leaves=31,
            random_state=42,
            verbose=-1
        )
        model.fit(X_train, y_train)
        
        score = accuracy_score(y_val, model.predict(X_val))
        scores.append(score)
        print(f"Fold {fold+1} — Accuracy: {score:.3f}")
    
    print(f"\n✅ Accuracy moyenne : {np.mean(scores):.3f} (+/- {np.std(scores):.3f})")
    
    # Entraînement final sur tout le dataset
    final_model = LGBMClassifier(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=6,
        num_leaves=31,
        random_state=42,
        verbose=-1
    )
    final_model.fit(X, y)
    
    # Sauvegarde
    with open('data/model.pkl', 'wb') as f:
        pickle.dump(final_model, f)
    print("✅ Modèle sauvegardé dans data/model.pkl")
    
    return final_model, scores

def load_model():
    """Charge le modèle sauvegardé."""
    with open('data/model.pkl', 'rb') as f:
        return pickle.load(f)

if __name__ == "__main__":
    from data import get_data
    from features import add_features
    
    df = get_data("NQ=F", period="2y")
    df = add_features(df)
    model, scores = train_model(df)
    
    # Feature importance
    importance = pd.DataFrame({
        'feature': FEATURES,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    print("\n📊 Top 5 features :")
    print(importance.head())