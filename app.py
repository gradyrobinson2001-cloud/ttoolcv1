"""
Trade Finder Pro v4.0 - Auto-Scan Edition
Auto-refresh scanner, Sniper Mode (low risk / high win), mobile-optimised
ML signals, sentiment analysis, smart filtering, trade journal, strategy builder, risk tools
For educational/mock trading purposes only
"""

import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime, timedelta, timezone
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from dataclasses import dataclass, asdict
from typing import List, Dict, Optional, Tuple
import json
import sqlite3
import os
import time
import warnings
warnings.filterwarnings('ignore')

# ML imports
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score
import pickle

# ============== PAGE CONFIG ==============
st.set_page_config(
    page_title="Trade Finder Pro v4",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS - mobile responsive + dark theme
st.markdown("""
<style>
    @media (max-width: 768px) {
        .stColumn { min-width: 100% !important; }
        .block-container { padding: 0.5rem 0.5rem !important; }
        h1 { font-size: 1.4rem !important; }
        h2 { font-size: 1.2rem !important; }
        .stMetric label { font-size: 0.75rem !important; }
        .stMetric [data-testid="stMetricValue"] { font-size: 1.2rem !important; }
    }
    .stMetric {background: rgba(255,255,255,0.03); padding: 10px; border-radius: 8px;}
    .signal-high {background: linear-gradient(135deg, #1b5e20 0%, #2e7d32 100%); padding: 15px; border-radius: 10px; margin: 10px 0;}
    .signal-low {background: linear-gradient(135deg, #b71c1c 0%, #c62828 100%); padding: 15px; border-radius: 10px; margin: 10px 0;}
    .filter-pass {color: #4caf50; font-weight: bold;}
    .filter-fail {color: #f44336; font-weight: bold;}
    .accuracy-badge {display: inline-block; padding: 4px 12px; border-radius: 20px; font-size: 14px; font-weight: bold; background: #1976d2;}
    @keyframes pulse { 0% {opacity:1;} 50% {opacity:0.4;} 100% {opacity:1;} }
    .scan-active { animation: pulse 2s infinite; color: #4caf50; font-weight: bold; font-size: 1.1em; }
    .scan-inactive { color: #888; font-size: 1.1em; }
</style>
""", unsafe_allow_html=True)

# ============== CONFIGURATION ==============

ASSETS = {
    "Crypto": {
        "BTC/USD": {"symbol": "BTC-USD", "pip": 1, "volatile": True, "session_sensitive": False},
        "ETH/USD": {"symbol": "ETH-USD", "pip": 0.01, "volatile": True, "session_sensitive": False},
        "SOL/USD": {"symbol": "SOL-USD", "pip": 0.01, "volatile": True, "session_sensitive": False},
        "XRP/USD": {"symbol": "XRP-USD", "pip": 0.0001, "volatile": True, "session_sensitive": False},
        "ADA/USD": {"symbol": "ADA-USD", "pip": 0.0001, "volatile": True, "session_sensitive": False},
        "DOGE/USD": {"symbol": "DOGE-USD", "pip": 0.00001, "volatile": True, "session_sensitive": False},
        "AVAX/USD": {"symbol": "AVAX-USD", "pip": 0.01, "volatile": True, "session_sensitive": False},
        "LINK/USD": {"symbol": "LINK-USD", "pip": 0.01, "volatile": True, "session_sensitive": False},
    },
    "Forex": {
        "EUR/USD": {"symbol": "EURUSD=X", "pip": 0.0001, "volatile": False, "session_sensitive": True},
        "GBP/USD": {"symbol": "GBPUSD=X", "pip": 0.0001, "volatile": False, "session_sensitive": True},
        "USD/JPY": {"symbol": "USDJPY=X", "pip": 0.01, "volatile": False, "session_sensitive": True},
        "AUD/USD": {"symbol": "AUDUSD=X", "pip": 0.0001, "volatile": False, "session_sensitive": True},
        "USD/CAD": {"symbol": "USDCAD=X", "pip": 0.0001, "volatile": False, "session_sensitive": True},
        "NZD/USD": {"symbol": "NZDUSD=X", "pip": 0.0001, "volatile": False, "session_sensitive": True},
        "EUR/GBP": {"symbol": "EURGBP=X", "pip": 0.0001, "volatile": False, "session_sensitive": True},
        "GBP/JPY": {"symbol": "GBPJPY=X", "pip": 0.01, "volatile": True, "session_sensitive": True},
    }
}

TIMEFRAMES = {
    "15 Minutes": {"interval": "15m", "days": 10, "hold_time": "1-4 hours", "ml_lookback": 500},
    "1 Hour": {"interval": "1h", "days": 60, "hold_time": "4-24 hours", "ml_lookback": 500},
    "4 Hours": {"interval": "1h", "days": 120, "hold_time": "1-5 days", "ml_lookback": 500},
    "Daily": {"interval": "1d", "days": 500, "hold_time": "1-4 weeks", "ml_lookback": 500},
}

# Trading sessions (UTC)
SESSIONS = {
    "Sydney": {"start": 21, "end": 6, "pairs": ["AUD/USD", "NZD/USD"]},
    "Tokyo": {"start": 0, "end": 9, "pairs": ["USD/JPY", "EUR/JPY", "GBP/JPY"]},
    "London": {"start": 7, "end": 16, "pairs": ["EUR/USD", "GBP/USD", "EUR/GBP"]},
    "New York": {"start": 12, "end": 21, "pairs": ["EUR/USD", "GBP/USD", "USD/CAD"]},
}

# High impact news events (simplified - in production would fetch from API)
HIGH_IMPACT_EVENTS = {
    "NFP": {"day": "first_friday", "time": "13:30", "impact": "USD"},
    "FOMC": {"frequency": "6_weeks", "time": "19:00", "impact": "USD"},
    "CPI": {"day": "monthly", "time": "13:30", "impact": "USD"},
    "ECB": {"frequency": "6_weeks", "time": "12:45", "impact": "EUR"},
}

# ============== SCAN MODE PRESETS ==============

SCAN_MODES = {
    "🎯 Sniper Mode": {
        "description": "Low risk, high win probability. Small consistent gains.",
        "min_win_prob": 60,
        "min_confidence": 55,
        "show_grades": ["A+", "A"],
        "max_risk_level": "MEDIUM",
        "atr_sl_multiplier": 1.0,
        "atr_tp1_multiplier": 1.0,
        "atr_tp2_multiplier": 1.5,
        "atr_tp3_multiplier": 2.0,
        "require_ml_agreement": True,
        "min_filters_passed": 4,
    },
    "⚡ Scalp Mode": {
        "description": "Quick in-and-out. Very tight stops and targets.",
        "min_win_prob": 55,
        "min_confidence": 50,
        "show_grades": ["A+", "A", "B"],
        "max_risk_level": "MEDIUM",
        "atr_sl_multiplier": 0.75,
        "atr_tp1_multiplier": 0.75,
        "atr_tp2_multiplier": 1.0,
        "atr_tp3_multiplier": 1.5,
        "require_ml_agreement": False,
        "min_filters_passed": 3,
    },
    "📊 Standard Mode": {
        "description": "Balanced risk/reward. All signals shown.",
        "min_win_prob": 0,
        "min_confidence": 0,
        "show_grades": ["A+", "A", "B", "C", "D"],
        "max_risk_level": "VERY HIGH",
        "atr_sl_multiplier": 1.5,
        "atr_tp1_multiplier": 1.5,
        "atr_tp2_multiplier": 3.0,
        "atr_tp3_multiplier": 4.5,
        "require_ml_agreement": False,
        "min_filters_passed": 0,
    },
}

# ============== DATABASE FOR JOURNAL ==============

DB_PATH = "trade_journal.db"

def init_database():
    """Initialize SQLite database for trade journal"""
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    
    # Trades table
    c.execute('''
        CREATE TABLE IF NOT EXISTS trades (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT,
            asset TEXT,
            direction TEXT,
            entry_price REAL,
            stop_loss REAL,
            take_profit REAL,
            position_size REAL,
            confidence REAL,
            ml_score REAL,
            sentiment_score REAL,
            filters_passed TEXT,
            status TEXT DEFAULT 'OPEN',
            exit_price REAL,
            exit_timestamp TEXT,
            pnl REAL,
            r_multiple REAL,
            notes TEXT
        )
    ''')
    
    # Strategies table
    c.execute('''
        CREATE TABLE IF NOT EXISTS strategies (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT UNIQUE,
            config TEXT,
            created_at TEXT,
            win_rate REAL,
            total_trades INTEGER
        )
    ''')
    
    # Scan history table (v4)
    c.execute('''
        CREATE TABLE IF NOT EXISTS scan_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT,
            mode TEXT,
            timeframe TEXT,
            total_signals INTEGER,
            top_signal_asset TEXT,
            top_signal_direction TEXT,
            top_signal_win_prob REAL,
            top_signal_quality TEXT,
            signals_json TEXT
        )
    ''')
    
    conn.commit()
    conn.close()

init_database()

# ============== TECHNICAL ANALYSIS ==============

class TechnicalAnalysis:
    """Comprehensive technical analysis engine"""
    
    def __init__(self, data: pd.DataFrame):
        self.data = data
        self.close = data['Close']
        self.high = data['High']
        self.low = data['Low']
        self.open = data['Open']
        self.volume = data['Volume'] if 'Volume' in data.columns else pd.Series([0] * len(data))
    
    def ema(self, period: int) -> pd.Series:
        return self.close.ewm(span=period, adjust=False).mean()
    
    def sma(self, period: int) -> pd.Series:
        return self.close.rolling(window=period).mean()
    
    def rsi(self, period: int = 14) -> pd.Series:
        delta = self.close.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        rs = gain / loss
        return 100 - (100 / (1 + rs))
    
    def macd(self, fast: int = 12, slow: int = 26, signal: int = 9) -> Tuple[pd.Series, pd.Series, pd.Series]:
        ema_fast = self.close.ewm(span=fast, adjust=False).mean()
        ema_slow = self.close.ewm(span=slow, adjust=False).mean()
        macd_line = ema_fast - ema_slow
        signal_line = macd_line.ewm(span=signal, adjust=False).mean()
        histogram = macd_line - signal_line
        return macd_line, signal_line, histogram
    
    def stochastic(self, k_period: int = 14, d_period: int = 3) -> Tuple[pd.Series, pd.Series]:
        lowest_low = self.low.rolling(window=k_period).min()
        highest_high = self.high.rolling(window=k_period).max()
        k = 100 * ((self.close - lowest_low) / (highest_high - lowest_low))
        d = k.rolling(window=d_period).mean()
        return k, d
    
    def bollinger_bands(self, period: int = 20, std_dev: float = 2.0) -> Tuple[pd.Series, pd.Series, pd.Series]:
        sma = self.close.rolling(window=period).mean()
        std = self.close.rolling(window=period).std()
        upper = sma + (std * std_dev)
        lower = sma - (std * std_dev)
        return upper, sma, lower
    
    def atr(self, period: int = 14) -> pd.Series:
        tr1 = self.high - self.low
        tr2 = abs(self.high - self.close.shift())
        tr3 = abs(self.low - self.close.shift())
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        return tr.rolling(window=period).mean()
    
    def adx(self, period: int = 14) -> Tuple[pd.Series, pd.Series, pd.Series]:
        plus_dm = self.high.diff()
        minus_dm = -self.low.diff()
        plus_dm = plus_dm.where((plus_dm > minus_dm) & (plus_dm > 0), 0)
        minus_dm = minus_dm.where((minus_dm > plus_dm) & (minus_dm > 0), 0)
        
        atr = self.atr(period)
        plus_di = 100 * (plus_dm.ewm(span=period, adjust=False).mean() / atr)
        minus_di = 100 * (minus_dm.ewm(span=period, adjust=False).mean() / atr)
        
        dx = 100 * abs(plus_di - minus_di) / (plus_di + minus_di)
        adx = dx.ewm(span=period, adjust=False).mean()
        return adx, plus_di, minus_di
    
    def cci(self, period: int = 20) -> pd.Series:
        typical_price = (self.high + self.low + self.close) / 3
        sma = typical_price.rolling(period).mean()
        mad = typical_price.rolling(period).apply(lambda x: np.abs(x - x.mean()).mean())
        return (typical_price - sma) / (0.015 * mad)
    
    def williams_r(self, period: int = 14) -> pd.Series:
        highest_high = self.high.rolling(period).max()
        lowest_low = self.low.rolling(period).min()
        return -100 * (highest_high - self.close) / (highest_high - lowest_low)
    
    def mfi(self, period: int = 14) -> pd.Series:
        typical_price = (self.high + self.low + self.close) / 3
        raw_money_flow = typical_price * self.volume
        
        positive_flow = pd.Series(0.0, index=self.data.index)
        negative_flow = pd.Series(0.0, index=self.data.index)
        
        for i in range(1, len(self.data)):
            if typical_price.iloc[i] > typical_price.iloc[i-1]:
                positive_flow.iloc[i] = raw_money_flow.iloc[i]
            elif typical_price.iloc[i] < typical_price.iloc[i-1]:
                negative_flow.iloc[i] = raw_money_flow.iloc[i]
        
        positive_mf = positive_flow.rolling(period).sum()
        negative_mf = negative_flow.rolling(period).sum()
        mfi = 100 - (100 / (1 + positive_mf / (negative_mf + 1e-10)))
        return mfi
    
    def obv(self) -> pd.Series:
        obv = pd.Series(index=self.data.index, dtype=float)
        obv.iloc[0] = 0
        for i in range(1, len(self.data)):
            if self.close.iloc[i] > self.close.iloc[i-1]:
                obv.iloc[i] = obv.iloc[i-1] + self.volume.iloc[i]
            elif self.close.iloc[i] < self.close.iloc[i-1]:
                obv.iloc[i] = obv.iloc[i-1] - self.volume.iloc[i]
            else:
                obv.iloc[i] = obv.iloc[i-1]
        return obv
    
    def supertrend(self, period: int = 10, multiplier: float = 3.0) -> Tuple[pd.Series, pd.Series]:
        atr = self.atr(period)
        hl2 = (self.high + self.low) / 2
        upper_band = hl2 + (multiplier * atr)
        lower_band = hl2 - (multiplier * atr)
        
        supertrend = pd.Series(index=self.data.index, dtype=float)
        direction = pd.Series(index=self.data.index, dtype=int)
        
        supertrend.iloc[0] = upper_band.iloc[0]
        direction.iloc[0] = 1
        
        for i in range(1, len(self.data)):
            if self.close.iloc[i] > supertrend.iloc[i-1]:
                supertrend.iloc[i] = lower_band.iloc[i]
                direction.iloc[i] = 1
            else:
                supertrend.iloc[i] = upper_band.iloc[i]
                direction.iloc[i] = -1
        
        return supertrend, direction
    
    def pivot_points(self) -> Dict[str, float]:
        high = self.high.iloc[-1]
        low = self.low.iloc[-1]
        close = self.close.iloc[-1]
        pivot = (high + low + close) / 3
        
        return {
            'R2': pivot + (high - low),
            'R1': 2 * pivot - low,
            'Pivot': pivot,
            'S1': 2 * pivot - high,
            'S2': pivot - (high - low),
        }
    
    def detect_patterns(self) -> Dict[str, str]:
        """Detect candlestick patterns"""
        patterns = {}
        if len(self.data) < 5:
            return patterns
        
        c = [self.data.iloc[i] for i in range(-5, 0)]
        
        def body(candle):
            return abs(candle['Close'] - candle['Open'])
        def range_(candle):
            return candle['High'] - candle['Low']
        def is_bullish(candle):
            return candle['Close'] > candle['Open']
        def is_bearish(candle):
            return candle['Close'] < candle['Open']
        def upper_wick(candle):
            return candle['High'] - max(candle['Close'], candle['Open'])
        def lower_wick(candle):
            return min(candle['Close'], candle['Open']) - candle['Low']
        
        curr, prev, prev2 = c[-1], c[-2], c[-3]
        
        # Hammer
        if is_bullish(curr) and lower_wick(curr) > body(curr) * 2 and upper_wick(curr) < body(curr) * 0.5:
            patterns['Hammer'] = 'BULLISH'
        
        # Shooting Star
        if is_bearish(curr) and upper_wick(curr) > body(curr) * 2 and lower_wick(curr) < body(curr) * 0.5:
            patterns['Shooting Star'] = 'BEARISH'
        
        # Engulfing
        if is_bearish(prev) and is_bullish(curr) and curr['Open'] < prev['Close'] and curr['Close'] > prev['Open']:
            patterns['Bullish Engulfing'] = 'BULLISH'
        if is_bullish(prev) and is_bearish(curr) and curr['Open'] > prev['Close'] and curr['Close'] < prev['Open']:
            patterns['Bearish Engulfing'] = 'BEARISH'
        
        # Morning/Evening Star
        if is_bearish(prev2) and body(prev) < body(prev2) * 0.3 and is_bullish(curr):
            patterns['Morning Star'] = 'BULLISH'
        if is_bullish(prev2) and body(prev) < body(prev2) * 0.3 and is_bearish(curr):
            patterns['Evening Star'] = 'BEARISH'
        
        # Doji
        if body(curr) < range_(curr) * 0.1:
            patterns['Doji'] = 'NEUTRAL'
        
        return patterns
    
    def get_ml_features(self) -> pd.DataFrame:
        """Generate features for ML model"""
        features = pd.DataFrame(index=self.data.index)
        
        # Price features
        features['returns_1'] = self.close.pct_change(1)
        features['returns_5'] = self.close.pct_change(5)
        features['returns_10'] = self.close.pct_change(10)
        features['returns_20'] = self.close.pct_change(20)
        
        # Volatility
        features['volatility_10'] = features['returns_1'].rolling(10).std()
        features['volatility_20'] = features['returns_1'].rolling(20).std()
        features['atr_norm'] = self.atr(14) / self.close
        
        # Trend
        features['ema_8_dist'] = (self.close - self.ema(8)) / self.close
        features['ema_21_dist'] = (self.close - self.ema(21)) / self.close
        features['ema_50_dist'] = (self.close - self.ema(50)) / self.close
        features['ema_cross'] = (self.ema(8) - self.ema(21)) / self.close
        
        # Momentum
        features['rsi'] = self.rsi(14) / 100
        macd_line, signal_line, histogram = self.macd()
        features['macd_hist'] = histogram / self.close
        features['macd_signal_dist'] = (macd_line - signal_line) / self.close
        
        stoch_k, stoch_d = self.stochastic()
        features['stoch_k'] = stoch_k / 100
        features['stoch_d'] = stoch_d / 100
        
        features['cci'] = self.cci(20) / 200  # Normalize
        features['williams_r'] = (self.williams_r(14) + 50) / 100  # Normalize to 0-1
        
        # Bollinger
        bb_upper, bb_middle, bb_lower = self.bollinger_bands()
        features['bb_position'] = (self.close - bb_lower) / (bb_upper - bb_lower + 1e-10)
        features['bb_width'] = (bb_upper - bb_lower) / bb_middle
        
        # ADX
        adx, plus_di, minus_di = self.adx()
        features['adx'] = adx / 100
        features['di_diff'] = (plus_di - minus_di) / 100
        
        # Volume
        if self.volume.sum() > 0:
            features['volume_ratio'] = self.volume / self.volume.rolling(20).mean()
            features['obv_change'] = self.obv().pct_change(5)
            features['mfi'] = self.mfi(14) / 100
        else:
            features['volume_ratio'] = 0
            features['obv_change'] = 0
            features['mfi'] = 0.5
        
        # Supertrend
        _, st_direction = self.supertrend()
        features['supertrend'] = st_direction
        
        # Price position
        features['high_20_dist'] = (self.close - self.high.rolling(20).max()) / self.close
        features['low_20_dist'] = (self.close - self.low.rolling(20).min()) / self.close
        
        return features.fillna(0)


# ============== ML ENGINE ==============

class MLEngine:
    """Machine Learning signal generator"""
    
    def __init__(self):
        self.models = {}
        self.scalers = {}
        self.feature_importance = {}
    
    def prepare_labels(self, data: pd.DataFrame, forward_periods: int = 5, threshold: float = 0.005) -> pd.Series:
        """Create labels: 1 = profitable long, -1 = profitable short, 0 = no trade"""
        future_returns = data['Close'].shift(-forward_periods) / data['Close'] - 1
        
        labels = pd.Series(0, index=data.index)
        labels[future_returns > threshold] = 1  # Long opportunity
        labels[future_returns < -threshold] = -1  # Short opportunity
        
        return labels
    
    def train(self, data: pd.DataFrame, asset_name: str) -> Dict:
        """Train ML model on historical data"""
        ta = TechnicalAnalysis(data)
        features = ta.get_ml_features()
        labels = self.prepare_labels(data)
        
        # Remove NaN rows
        valid_idx = features.dropna().index.intersection(labels.dropna().index)
        X = features.loc[valid_idx]
        y = labels.loc[valid_idx]
        
        # Remove rows where we don't have future data for labels
        X = X.iloc[:-10]
        y = y.iloc[:-10]
        
        if len(X) < 100:
            return {"error": "Insufficient data for training"}
        
        # Scale features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # Train ensemble
        rf = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)
        gb = GradientBoostingClassifier(n_estimators=100, max_depth=5, random_state=42)
        
        # Cross-validation
        rf_scores = cross_val_score(rf, X_scaled, y, cv=5, scoring='accuracy')
        gb_scores = cross_val_score(gb, X_scaled, y, cv=5, scoring='accuracy')
        
        # Fit on full data
        rf.fit(X_scaled, y)
        gb.fit(X_scaled, y)
        
        # Store models
        self.models[asset_name] = {'rf': rf, 'gb': gb}
        self.scalers[asset_name] = scaler
        self.feature_importance[asset_name] = dict(zip(X.columns, rf.feature_importances_))
        
        return {
            "rf_accuracy": rf_scores.mean(),
            "rf_std": rf_scores.std(),
            "gb_accuracy": gb_scores.mean(),
            "gb_std": gb_scores.std(),
            "samples": len(X),
            "feature_importance": self.feature_importance[asset_name]
        }
    
    def predict(self, data: pd.DataFrame, asset_name: str) -> Dict:
        """Generate ML prediction for current state"""
        try:
            if asset_name not in self.models:
                # Train if not exists
                train_result = self.train(data, asset_name)
                if "error" in train_result:
                    return {"direction": "NEUTRAL", "confidence": 50, "agreement": True, "probabilities": {"long": 0.33, "short": 0.33, "neutral": 0.34}}
            
            ta = TechnicalAnalysis(data)
            features = ta.get_ml_features()
            
            # Get latest features
            X = features.iloc[[-1]].fillna(0)
            
            # Check for invalid values
            if X.isnull().any().any() or np.isinf(X.values).any():
                X = X.fillna(0).replace([np.inf, -np.inf], 0)
            
            X_scaled = self.scalers[asset_name].transform(X)
            
            # Get predictions from both models
            rf = self.models[asset_name]['rf']
            gb = self.models[asset_name]['gb']
            
            rf_pred = rf.predict(X_scaled)[0]
            rf_proba = rf.predict_proba(X_scaled)[0]
            
            gb_pred = gb.predict(X_scaled)[0]
            gb_proba = gb.predict_proba(X_scaled)[0]
            
            # Ensemble: average probabilities
            avg_proba = (rf_proba + gb_proba) / 2
            
            # Get class mapping
            classes = rf.classes_
            
            # Find predicted class and confidence
            pred_idx = np.argmax(avg_proba)
            prediction = classes[pred_idx]
            confidence = avg_proba[pred_idx]
            
            # Direction
            if prediction == 1:
                direction = "LONG"
            elif prediction == -1:
                direction = "SHORT"
            else:
                direction = "NEUTRAL"
            
            # Agreement bonus
            agreement = rf_pred == gb_pred
            
            return {
                "direction": direction,
                "confidence": confidence * 100,
                "rf_prediction": int(rf_pred),
                "gb_prediction": int(gb_pred),
                "agreement": agreement,
                "probabilities": {
                    "long": float(avg_proba[list(classes).index(1)] if 1 in classes else 0.33),
                    "short": float(avg_proba[list(classes).index(-1)] if -1 in classes else 0.33),
                    "neutral": float(avg_proba[list(classes).index(0)] if 0 in classes else 0.34)
                }
            }
        except Exception as e:
            # Fallback if ML fails
            return {
                "direction": "NEUTRAL", 
                "confidence": 50, 
                "agreement": True,
                "rf_prediction": 0,
                "gb_prediction": 0,
                "probabilities": {"long": 0.33, "short": 0.33, "neutral": 0.34},
                "error": str(e)
            }


# ============== SENTIMENT ANALYSIS ==============

class SentimentAnalyzer:
    """Market sentiment analysis"""
    
    def __init__(self):
        self.cache = {}
        self.cache_time = {}
    
    def get_fear_greed_index(self) -> Dict:
        """Get crypto fear & greed index (simulated based on price action)"""
        # In production, fetch from alternative.me API
        # For now, calculate from BTC price action
        try:
            btc = yf.Ticker("BTC-USD")
            data = btc.history(period="30d")
            
            if len(data) < 20:
                return {"value": 50, "classification": "Neutral", "source": "calculated"}
            
            # Calculate based on recent performance and volatility
            returns_7d = (data['Close'].iloc[-1] / data['Close'].iloc[-7] - 1) * 100
            returns_30d = (data['Close'].iloc[-1] / data['Close'].iloc[0] - 1) * 100
            volatility = data['Close'].pct_change().std() * 100
            
            # Score components
            momentum_score = np.clip(50 + returns_7d * 5, 0, 100)
            trend_score = np.clip(50 + returns_30d * 2, 0, 100)
            volatility_score = np.clip(100 - volatility * 20, 0, 100)  # High vol = fear
            
            # Weighted average
            fear_greed = (momentum_score * 0.4 + trend_score * 0.4 + volatility_score * 0.2)
            
            if fear_greed >= 75:
                classification = "Extreme Greed"
            elif fear_greed >= 55:
                classification = "Greed"
            elif fear_greed >= 45:
                classification = "Neutral"
            elif fear_greed >= 25:
                classification = "Fear"
            else:
                classification = "Extreme Fear"
            
            return {
                "value": round(fear_greed),
                "classification": classification,
                "momentum_7d": round(returns_7d, 2),
                "trend_30d": round(returns_30d, 2),
                "volatility": round(volatility, 2),
                "source": "calculated"
            }
        except:
            return {"value": 50, "classification": "Neutral", "source": "default"}
    
    def get_market_sentiment(self, asset_type: str) -> Dict:
        """Get overall market sentiment"""
        if asset_type == "Crypto":
            fg = self.get_fear_greed_index()
            
            # Determine bias
            if fg['value'] >= 65:
                bias = "BULLISH"
                strength = (fg['value'] - 50) / 50
            elif fg['value'] <= 35:
                bias = "BEARISH"
                strength = (50 - fg['value']) / 50
            else:
                bias = "NEUTRAL"
                strength = 0.5
            
            return {
                "fear_greed": fg,
                "bias": bias,
                "strength": strength,
                "recommendation": self._get_sentiment_recommendation(fg['value'])
            }
        else:  # Forex
            # For forex, use DXY-based sentiment (simulated)
            try:
                dxy = yf.Ticker("DX-Y.NYB")
                data = dxy.history(period="10d")
                
                if len(data) < 5:
                    return {"bias": "NEUTRAL", "strength": 0.5}
                
                dxy_change = (data['Close'].iloc[-1] / data['Close'].iloc[-5] - 1) * 100
                
                if dxy_change > 0.5:
                    bias = "USD_BULLISH"
                elif dxy_change < -0.5:
                    bias = "USD_BEARISH"
                else:
                    bias = "NEUTRAL"
                
                return {
                    "dxy_change": round(dxy_change, 2),
                    "bias": bias,
                    "strength": min(abs(dxy_change) / 2, 1),
                    "recommendation": f"DXY {'strengthening' if dxy_change > 0 else 'weakening'} - affects USD pairs"
                }
            except:
                return {"bias": "NEUTRAL", "strength": 0.5}
    
    def _get_sentiment_recommendation(self, fg_value: int) -> str:
        if fg_value >= 80:
            return "⚠️ Extreme greed - consider taking profits, avoid new longs"
        elif fg_value >= 65:
            return "Market greedy - be cautious with new positions"
        elif fg_value <= 20:
            return "⚠️ Extreme fear - potential buying opportunity (contrarian)"
        elif fg_value <= 35:
            return "Market fearful - look for oversold bounces"
        else:
            return "Neutral sentiment - trade based on technicals"
    
    def get_asset_sentiment(self, data: pd.DataFrame, asset_name: str) -> Dict:
        """Calculate sentiment for specific asset"""
        ta = TechnicalAnalysis(data)
        
        # Multi-factor sentiment
        rsi = ta.rsi().iloc[-1]
        macd_line, signal_line, _ = ta.macd()
        macd_cross = macd_line.iloc[-1] > signal_line.iloc[-1]
        
        bb_upper, bb_middle, bb_lower = ta.bollinger_bands()
        bb_position = (data['Close'].iloc[-1] - bb_lower.iloc[-1]) / (bb_upper.iloc[-1] - bb_lower.iloc[-1])
        
        adx, plus_di, minus_di = ta.adx()
        trend_strength = adx.iloc[-1]
        trend_direction = plus_di.iloc[-1] > minus_di.iloc[-1]
        
        # Calculate composite score (-100 to +100)
        rsi_score = (rsi - 50) * 2  # -100 to +100
        macd_score = 50 if macd_cross else -50
        bb_score = (bb_position - 0.5) * 100
        trend_score = trend_strength if trend_direction else -trend_strength
        
        composite = (rsi_score * 0.25 + macd_score * 0.25 + bb_score * 0.25 + trend_score * 0.25)
        
        if composite > 30:
            bias = "BULLISH"
        elif composite < -30:
            bias = "BEARISH"
        else:
            bias = "NEUTRAL"
        
        return {
            "composite_score": round(composite, 1),
            "bias": bias,
            "rsi": round(rsi, 1),
            "macd_bullish": macd_cross,
            "bb_position": round(bb_position, 2),
            "trend_strength": round(trend_strength, 1),
            "trend_bullish": trend_direction
        }


# ============== SMART FILTERS ==============

class SmartFilters:
    """Smart filtering for high-quality signals only"""
    
    def __init__(self):
        pass
    
    def check_session(self, asset_name: str, asset_config: Dict) -> Dict:
        """Check if current session is optimal for this pair"""
        if not asset_config.get('session_sensitive', False):
            return {"pass": True, "reason": "Asset trades 24/7", "quality": 1.0}
        
        now_utc = datetime.now(timezone.utc).hour
        
        active_sessions = []
        optimal = False
        
        for session_name, session_info in SESSIONS.items():
            start, end = session_info['start'], session_info['end']
            
            # Handle overnight sessions
            if start > end:
                is_active = now_utc >= start or now_utc < end
            else:
                is_active = start <= now_utc < end
            
            if is_active:
                active_sessions.append(session_name)
                if asset_name in session_info.get('pairs', []):
                    optimal = True
        
        # Session overlap (London-NY) is best
        overlap = "London" in active_sessions and "New York" in active_sessions
        
        if overlap:
            quality = 1.0
            reason = "🟢 London-NY overlap - optimal liquidity"
        elif optimal:
            quality = 0.8
            reason = f"🟢 Active in optimal session: {', '.join(active_sessions)}"
        elif active_sessions:
            quality = 0.5
            reason = f"🟡 Active but not optimal: {', '.join(active_sessions)}"
        else:
            quality = 0.2
            reason = "🔴 Low liquidity period - avoid trading"
        
        return {
            "pass": quality >= 0.5,
            "reason": reason,
            "quality": quality,
            "active_sessions": active_sessions
        }
    
    def check_volatility(self, data: pd.DataFrame, asset_config: Dict) -> Dict:
        """Check if volatility is appropriate"""
        ta = TechnicalAnalysis(data)
        atr = ta.atr(14)
        
        current_atr = atr.iloc[-1]
        avg_atr = atr.iloc[-50:].mean()
        atr_ratio = current_atr / avg_atr
        
        if 0.7 <= atr_ratio <= 1.5:
            quality = 1.0
            reason = "🟢 Normal volatility range"
            pass_filter = True
        elif 0.5 <= atr_ratio < 0.7:
            quality = 0.6
            reason = "🟡 Low volatility - smaller moves expected"
            pass_filter = True
        elif 1.5 < atr_ratio <= 2.5:
            quality = 0.6
            reason = "🟡 Elevated volatility - use wider stops"
            pass_filter = True
        elif atr_ratio > 2.5:
            quality = 0.3
            reason = "🔴 Extreme volatility - high risk"
            pass_filter = False
        else:
            quality = 0.3
            reason = "🔴 Very low volatility - poor opportunity"
            pass_filter = False
        
        return {
            "pass": pass_filter,
            "reason": reason,
            "quality": quality,
            "atr_ratio": round(atr_ratio, 2),
            "current_atr": current_atr,
            "avg_atr": avg_atr
        }
    
    def check_trend_strength(self, data: pd.DataFrame) -> Dict:
        """Check if trend is strong enough"""
        ta = TechnicalAnalysis(data)
        adx, plus_di, minus_di = ta.adx()
        
        current_adx = adx.iloc[-1]
        
        if current_adx >= 25:
            quality = 1.0
            reason = f"🟢 Strong trend (ADX: {current_adx:.1f})"
            pass_filter = True
        elif current_adx >= 20:
            quality = 0.7
            reason = f"🟡 Moderate trend (ADX: {current_adx:.1f})"
            pass_filter = True
        else:
            quality = 0.4
            reason = f"🔴 Weak/No trend (ADX: {current_adx:.1f}) - ranging market"
            pass_filter = False
        
        return {
            "pass": pass_filter,
            "reason": reason,
            "quality": quality,
            "adx": round(current_adx, 1)
        }
    
    def check_momentum_alignment(self, data: pd.DataFrame) -> Dict:
        """Check if multiple momentum indicators align"""
        ta = TechnicalAnalysis(data)
        
        # RSI
        rsi = ta.rsi().iloc[-1]
        rsi_bullish = rsi < 60 and rsi > 30  # Not overbought, not extremely oversold
        rsi_bearish = rsi > 40 and rsi < 70
        
        # MACD
        macd_line, signal_line, histogram = ta.macd()
        macd_bullish = histogram.iloc[-1] > 0
        macd_bearish = histogram.iloc[-1] < 0
        
        # Stochastic
        stoch_k, stoch_d = ta.stochastic()
        stoch_bullish = stoch_k.iloc[-1] > stoch_d.iloc[-1]
        stoch_bearish = stoch_k.iloc[-1] < stoch_d.iloc[-1]
        
        bullish_count = sum([rsi_bullish, macd_bullish, stoch_bullish])
        bearish_count = sum([rsi_bearish, macd_bearish, stoch_bearish])
        
        if bullish_count == 3:
            quality = 1.0
            reason = "🟢 All momentum indicators bullish"
            direction = "LONG"
            pass_filter = True
        elif bearish_count == 3:
            quality = 1.0
            reason = "🟢 All momentum indicators bearish"
            direction = "SHORT"
            pass_filter = True
        elif bullish_count >= 2:
            quality = 0.7
            reason = f"🟡 Momentum mostly bullish ({bullish_count}/3)"
            direction = "LONG"
            pass_filter = True
        elif bearish_count >= 2:
            quality = 0.7
            reason = f"🟡 Momentum mostly bearish ({bearish_count}/3)"
            direction = "SHORT"
            pass_filter = True
        else:
            quality = 0.3
            reason = "🔴 Mixed momentum signals"
            direction = "NEUTRAL"
            pass_filter = False
        
        return {
            "pass": pass_filter,
            "reason": reason,
            "quality": quality,
            "direction": direction,
            "bullish_count": bullish_count,
            "bearish_count": bearish_count
        }
    
    def check_price_structure(self, data: pd.DataFrame) -> Dict:
        """Check market structure (higher highs/lows or lower highs/lows)"""
        ta = TechnicalAnalysis(data)
        
        # Get recent swing points (last 50 candles)
        lookback = min(50, len(data) - 5)
        recent_data = data.iloc[-lookback:]
        
        # Find swing highs and lows
        highs = []
        lows = []
        
        for i in range(2, len(recent_data) - 2):
            if recent_data['High'].iloc[i] > recent_data['High'].iloc[i-1] and \
               recent_data['High'].iloc[i] > recent_data['High'].iloc[i+1] and \
               recent_data['High'].iloc[i] > recent_data['High'].iloc[i-2] and \
               recent_data['High'].iloc[i] > recent_data['High'].iloc[i+2]:
                highs.append(recent_data['High'].iloc[i])
            
            if recent_data['Low'].iloc[i] < recent_data['Low'].iloc[i-1] and \
               recent_data['Low'].iloc[i] < recent_data['Low'].iloc[i+1] and \
               recent_data['Low'].iloc[i] < recent_data['Low'].iloc[i-2] and \
               recent_data['Low'].iloc[i] < recent_data['Low'].iloc[i+2]:
                lows.append(recent_data['Low'].iloc[i])
        
        if len(highs) >= 2 and len(lows) >= 2:
            higher_highs = highs[-1] > highs[-2]
            higher_lows = lows[-1] > lows[-2]
            lower_highs = highs[-1] < highs[-2]
            lower_lows = lows[-1] < lows[-2]
            
            if higher_highs and higher_lows:
                quality = 1.0
                reason = "🟢 Uptrend structure (HH + HL)"
                direction = "LONG"
                pass_filter = True
            elif lower_highs and lower_lows:
                quality = 1.0
                reason = "🟢 Downtrend structure (LH + LL)"
                direction = "SHORT"
                pass_filter = True
            else:
                quality = 0.5
                reason = "🟡 Mixed structure - potential reversal"
                direction = "NEUTRAL"
                pass_filter = False
        else:
            quality = 0.5
            reason = "🟡 Insufficient swing points"
            direction = "NEUTRAL"
            pass_filter = False
        
        return {
            "pass": pass_filter,
            "reason": reason,
            "quality": quality,
            "direction": direction
        }
    
    def run_all_filters(self, data: pd.DataFrame, asset_name: str, asset_config: Dict) -> Dict:
        """Run all filters and return composite result"""
        results = {
            "session": self.check_session(asset_name, asset_config),
            "volatility": self.check_volatility(data, asset_config),
            "trend": self.check_trend_strength(data),
            "momentum": self.check_momentum_alignment(data),
            "structure": self.check_price_structure(data)
        }
        
        # Calculate composite score
        weights = {
            "session": 0.15,
            "volatility": 0.15,
            "trend": 0.25,
            "momentum": 0.25,
            "structure": 0.20
        }
        
        composite_score = sum(results[k]["quality"] * weights[k] for k in weights)
        pass_count = sum(1 for r in results.values() if r["pass"])
        
        # Determine if we should trade
        if pass_count >= 4 and composite_score >= 0.7:
            overall_pass = True
            overall_reason = "✅ All major filters passed - HIGH QUALITY setup"
        elif pass_count >= 3 and composite_score >= 0.5:
            overall_pass = True
            overall_reason = "⚠️ Most filters passed - MODERATE QUALITY setup"
        else:
            overall_pass = False
            overall_reason = "❌ Too many filters failed - SKIP this trade"
        
        # Determine direction consensus
        directions = [results["momentum"]["direction"], results["structure"].get("direction", "NEUTRAL")]
        if directions.count("LONG") >= 2:
            consensus_direction = "LONG"
        elif directions.count("SHORT") >= 2:
            consensus_direction = "SHORT"
        else:
            consensus_direction = "NEUTRAL"
        
        return {
            "filters": results,
            "composite_score": round(composite_score, 2),
            "pass_count": pass_count,
            "total_filters": len(results),
            "overall_pass": overall_pass,
            "overall_reason": overall_reason,
            "consensus_direction": consensus_direction
        }


# ============== CORRELATION ANALYZER ==============

class CorrelationAnalyzer:
    """Analyze correlations between assets for risk management"""
    
    def __init__(self):
        self.correlation_matrix = None
        self.last_update = None
    
    @st.cache_data(ttl=3600)
    def calculate_correlations(_self, period: int = 30) -> pd.DataFrame:
        """Calculate correlation matrix for all assets"""
        prices = {}
        
        all_assets = {}
        for asset_type, assets in ASSETS.items():
            for name, config in assets.items():
                all_assets[name] = config['symbol']
        
        for name, symbol in all_assets.items():
            try:
                data = yf.Ticker(symbol).history(period=f"{period}d")
                if len(data) > 10:
                    prices[name] = data['Close']
            except:
                continue
        
        if len(prices) < 2:
            return pd.DataFrame()
        
        df = pd.DataFrame(prices)
        returns = df.pct_change().dropna()
        correlation_matrix = returns.corr()
        
        return correlation_matrix
    
    def get_correlated_positions(self, positions: List[str], threshold: float = 0.7) -> List[Dict]:
        """Find highly correlated positions (risk warning)"""
        corr_matrix = self.calculate_correlations()
        
        if corr_matrix.empty:
            return []
        
        warnings = []
        checked = set()
        
        for pos1 in positions:
            for pos2 in positions:
                if pos1 != pos2 and (pos2, pos1) not in checked and pos1 in corr_matrix.columns and pos2 in corr_matrix.columns:
                    corr = corr_matrix.loc[pos1, pos2]
                    if abs(corr) >= threshold:
                        warnings.append({
                            "pair": (pos1, pos2),
                            "correlation": round(corr, 2),
                            "warning": f"⚠️ {pos1} and {pos2} are {('positively' if corr > 0 else 'negatively')} correlated ({corr:.2f})"
                        })
                    checked.add((pos1, pos2))
        
        return warnings
    
    def get_portfolio_risk(self, positions: Dict[str, str]) -> Dict:
        """Analyze portfolio risk based on correlations"""
        corr_matrix = self.calculate_correlations()
        
        if corr_matrix.empty or not positions:
            return {"risk_level": "UNKNOWN", "warnings": []}
        
        assets = list(positions.keys())
        
        # Count long/short
        longs = [a for a, d in positions.items() if d == "LONG"]
        shorts = [a for a, d in positions.items() if d == "SHORT"]
        
        warnings = []
        
        # Check for same-direction correlated positions
        for pos_list, direction in [(longs, "LONG"), (shorts, "SHORT")]:
            for i, pos1 in enumerate(pos_list):
                for pos2 in pos_list[i+1:]:
                    if pos1 in corr_matrix.columns and pos2 in corr_matrix.columns:
                        corr = corr_matrix.loc[pos1, pos2]
                        if corr > 0.7:
                            warnings.append(f"⚠️ Both {pos1} and {pos2} are {direction} with {corr:.0%} correlation - DOUBLE EXPOSURE")
        
        # Check for hedged positions
        for long_pos in longs:
            for short_pos in shorts:
                if long_pos in corr_matrix.columns and short_pos in corr_matrix.columns:
                    corr = corr_matrix.loc[long_pos, short_pos]
                    if corr > 0.7:
                        warnings.append(f"ℹ️ {long_pos} (LONG) and {short_pos} (SHORT) hedge each other ({corr:.0%} corr)")
        
        # Calculate overall risk
        if len(warnings) > 3:
            risk_level = "HIGH"
        elif len(warnings) > 1:
            risk_level = "MEDIUM"
        else:
            risk_level = "LOW"
        
        return {
            "risk_level": risk_level,
            "warnings": warnings,
            "long_count": len(longs),
            "short_count": len(shorts),
            "total_positions": len(positions)
        }


# ============== POSITION SIZER ==============

class PositionSizer:
    """Advanced position sizing calculations"""
    
    def __init__(self, account_size: float, risk_percent: float = 2.0):
        self.account_size = account_size
        self.risk_percent = risk_percent
    
    def calculate_position_size(self, entry: float, stop_loss: float, pip_value: float = 0.0001) -> Dict:
        """Calculate position size based on risk"""
        risk_amount = self.account_size * (self.risk_percent / 100)
        stop_distance = abs(entry - stop_loss)
        
        if stop_distance == 0:
            return {"error": "Invalid stop distance"}
        
        # Position size in units
        position_size = risk_amount / stop_distance
        
        # For forex, calculate lots
        if pip_value == 0.0001 or pip_value == 0.01:
            pip_distance = stop_distance / pip_value
            lot_size = risk_amount / (pip_distance * 10)  # Standard lot = $10/pip
            mini_lots = lot_size * 10
            micro_lots = lot_size * 100
        else:
            lot_size = position_size
            mini_lots = micro_lots = 0
        
        return {
            "risk_amount": round(risk_amount, 2),
            "stop_distance": stop_distance,
            "position_size": position_size,
            "lot_size": round(lot_size, 2) if lot_size else 0,
            "mini_lots": round(mini_lots, 2) if mini_lots else 0,
            "micro_lots": round(micro_lots, 2) if micro_lots else 0
        }
    
    def kelly_criterion(self, win_rate: float, avg_win: float, avg_loss: float) -> float:
        """Calculate Kelly Criterion for optimal position sizing"""
        if avg_loss == 0:
            return 0
        
        win_loss_ratio = avg_win / avg_loss
        kelly = (win_rate * win_loss_ratio - (1 - win_rate)) / win_loss_ratio
        
        # Use half-Kelly for safety
        return max(0, min(kelly * 0.5, 0.25))  # Cap at 25%
    
    def calculate_risk_of_ruin(self, win_rate: float, risk_per_trade: float, num_trades: int = 100) -> float:
        """Calculate probability of account ruin"""
        if win_rate >= 1 or risk_per_trade >= 1:
            return 0
        
        # Simplified risk of ruin formula
        edge = win_rate - (1 - win_rate)
        if edge <= 0:
            return 1.0
        
        ror = ((1 - edge) / (1 + edge)) ** (1 / risk_per_trade)
        return min(ror, 1.0)


# ============== TRADE JOURNAL ==============

class TradeJournal:
    """Trade logging and performance tracking"""
    
    def __init__(self):
        self.conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    
    def log_trade(self, trade: Dict) -> int:
        """Log a new trade"""
        c = self.conn.cursor()
        c.execute('''
            INSERT INTO trades (timestamp, asset, direction, entry_price, stop_loss, take_profit, 
                               position_size, confidence, ml_score, sentiment_score, filters_passed, notes)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            datetime.now().isoformat(),
            trade.get('asset'),
            trade.get('direction'),
            trade.get('entry'),
            trade.get('stop_loss'),
            trade.get('take_profit'),
            trade.get('position_size', 0),
            trade.get('confidence', 0),
            trade.get('ml_score', 0),
            trade.get('sentiment_score', 0),
            json.dumps(trade.get('filters', {})),
            trade.get('notes', '')
        ))
        self.conn.commit()
        return c.lastrowid
    
    def close_trade(self, trade_id: int, exit_price: float, notes: str = "") -> Dict:
        """Close an existing trade"""
        c = self.conn.cursor()
        
        # Get original trade
        c.execute('SELECT * FROM trades WHERE id = ?', (trade_id,))
        trade = c.fetchone()
        
        if not trade:
            return {"error": "Trade not found"}
        
        entry_price = trade[4]
        stop_loss = trade[5]
        direction = trade[3]
        
        # Calculate P&L
        if direction == "LONG":
            pnl = exit_price - entry_price
        else:
            pnl = entry_price - exit_price
        
        # Calculate R-multiple
        risk = abs(entry_price - stop_loss)
        r_multiple = pnl / risk if risk > 0 else 0
        
        # Update trade
        c.execute('''
            UPDATE trades 
            SET status = 'CLOSED', exit_price = ?, exit_timestamp = ?, pnl = ?, r_multiple = ?, notes = notes || ?
            WHERE id = ?
        ''', (exit_price, datetime.now().isoformat(), pnl, r_multiple, f"\n{notes}", trade_id))
        self.conn.commit()
        
        return {"pnl": pnl, "r_multiple": r_multiple}
    
    def get_open_trades(self) -> List[Dict]:
        """Get all open trades"""
        c = self.conn.cursor()
        c.execute('SELECT * FROM trades WHERE status = "OPEN"')
        columns = [description[0] for description in c.description]
        return [dict(zip(columns, row)) for row in c.fetchall()]
    
    def get_trade_history(self, limit: int = 50) -> List[Dict]:
        """Get recent trade history"""
        c = self.conn.cursor()
        c.execute('SELECT * FROM trades WHERE status = "CLOSED" ORDER BY exit_timestamp DESC LIMIT ?', (limit,))
        columns = [description[0] for description in c.description]
        return [dict(zip(columns, row)) for row in c.fetchall()]
    
    def get_performance_stats(self) -> Dict:
        """Calculate overall performance statistics"""
        c = self.conn.cursor()
        c.execute('SELECT * FROM trades WHERE status = "CLOSED"')
        columns = [description[0] for description in c.description]
        trades = [dict(zip(columns, row)) for row in c.fetchall()]
        
        if not trades:
            return {"total_trades": 0}
        
        wins = [t for t in trades if t['pnl'] > 0]
        losses = [t for t in trades if t['pnl'] < 0]
        
        total_pnl = sum(t['pnl'] for t in trades)
        win_rate = len(wins) / len(trades) if trades else 0
        
        avg_win = sum(t['pnl'] for t in wins) / len(wins) if wins else 0
        avg_loss = abs(sum(t['pnl'] for t in losses) / len(losses)) if losses else 0
        
        profit_factor = sum(t['pnl'] for t in wins) / abs(sum(t['pnl'] for t in losses)) if losses and sum(t['pnl'] for t in losses) != 0 else 0
        
        avg_r = sum(t['r_multiple'] for t in trades) / len(trades) if trades else 0
        
        # Expectancy
        expectancy = (win_rate * avg_win) - ((1 - win_rate) * avg_loss)
        
        return {
            "total_trades": len(trades),
            "wins": len(wins),
            "losses": len(losses),
            "win_rate": round(win_rate * 100, 1),
            "total_pnl": round(total_pnl, 4),
            "avg_win": round(avg_win, 4),
            "avg_loss": round(avg_loss, 4),
            "profit_factor": round(profit_factor, 2),
            "avg_r_multiple": round(avg_r, 2),
            "expectancy": round(expectancy, 4)
        }
    
    def get_performance_by_asset(self) -> Dict:
        """Get performance breakdown by asset"""
        c = self.conn.cursor()
        c.execute('''
            SELECT asset, 
                   COUNT(*) as trades,
                   SUM(CASE WHEN pnl > 0 THEN 1 ELSE 0 END) as wins,
                   SUM(pnl) as total_pnl,
                   AVG(r_multiple) as avg_r
            FROM trades 
            WHERE status = "CLOSED"
            GROUP BY asset
        ''')
        
        results = {}
        for row in c.fetchall():
            results[row[0]] = {
                "trades": row[1],
                "wins": row[2],
                "win_rate": round(row[2] / row[1] * 100, 1) if row[1] > 0 else 0,
                "total_pnl": round(row[3], 4) if row[3] else 0,
                "avg_r": round(row[4], 2) if row[4] else 0
            }
        
        return results


# ============== STRATEGY BUILDER ==============

class StrategyBuilder:
    """Custom strategy configuration"""
    
    def __init__(self):
        self.conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    
    def save_strategy(self, name: str, config: Dict) -> bool:
        """Save a strategy configuration"""
        c = self.conn.cursor()
        try:
            c.execute('''
                INSERT OR REPLACE INTO strategies (name, config, created_at, win_rate, total_trades)
                VALUES (?, ?, ?, 0, 0)
            ''', (name, json.dumps(config), datetime.now().isoformat()))
            self.conn.commit()
            return True
        except:
            return False
    
    def load_strategy(self, name: str) -> Optional[Dict]:
        """Load a strategy configuration"""
        c = self.conn.cursor()
        c.execute('SELECT config FROM strategies WHERE name = ?', (name,))
        row = c.fetchone()
        return json.loads(row[0]) if row else None
    
    def list_strategies(self) -> List[str]:
        """List all saved strategies"""
        c = self.conn.cursor()
        c.execute('SELECT name FROM strategies')
        return [row[0] for row in c.fetchall()]
    
    def delete_strategy(self, name: str) -> bool:
        """Delete a strategy"""
        c = self.conn.cursor()
        c.execute('DELETE FROM strategies WHERE name = ?', (name,))
        self.conn.commit()
        return c.rowcount > 0
    
    def get_default_strategy(self) -> Dict:
        """Get default strategy configuration"""
        return {
            "name": "Default",
            "min_confidence": 60,
            "min_ml_score": 55,
            "require_filter_pass": True,
            "min_filters_passed": 4,
            "require_mtf_alignment": False,
            "indicators": {
                "use_rsi": True,
                "rsi_oversold": 30,
                "rsi_overbought": 70,
                "use_macd": True,
                "use_bollinger": True,
                "use_ema_cross": True,
                "ema_fast": 8,
                "ema_slow": 21
            },
            "risk_management": {
                "risk_percent": 2.0,
                "max_positions": 3,
                "require_correlation_check": True,
                "max_correlation": 0.7
            },
            "filters": {
                "check_session": True,
                "check_volatility": True,
                "check_trend": True,
                "min_adx": 20
            }
        }


# ============== DATA FETCHING ==============

@st.cache_data(ttl=60)
def fetch_data(symbol: str, interval: str, days: int) -> pd.DataFrame:
    """Fetch OHLCV data"""
    try:
        ticker = yf.Ticker(symbol)
        data = ticker.history(period=f"{days}d", interval=interval)
        return data if not data.empty else None
    except:
        return None


# ============== MAIN SIGNAL GENERATOR ==============

class SignalGenerator:
    """Master signal generator combining all analysis"""
    
    def __init__(self, strategy: Dict = None, scan_mode: Dict = None):
        self.ml_engine = MLEngine()
        self.sentiment = SentimentAnalyzer()
        self.filters = SmartFilters()
        self.strategy = strategy or StrategyBuilder().get_default_strategy()
        self.scan_mode = scan_mode or SCAN_MODES["📊 Standard Mode"]
    
    def generate_signal(self, data: pd.DataFrame, asset_name: str, asset_config: Dict, asset_type: str) -> Dict:
        """Generate comprehensive trading signal"""
        
        # 1. Technical Analysis
        ta = TechnicalAnalysis(data)
        
        # 2. ML Prediction (with fallback)
        try:
            ml_result = self.ml_engine.predict(data, asset_name)
        except:
            ml_result = {"direction": "NEUTRAL", "confidence": 50, "agreement": True, "probabilities": {"long": 0.33, "short": 0.33, "neutral": 0.34}}
        
        # 3. Sentiment Analysis
        try:
            market_sentiment = self.sentiment.get_market_sentiment(asset_type)
            asset_sentiment = self.sentiment.get_asset_sentiment(data, asset_name)
        except:
            market_sentiment = {"bias": "NEUTRAL", "strength": 0.5}
            asset_sentiment = {"bias": "NEUTRAL", "composite_score": 0, "rsi": 50, "macd_bullish": False, "bb_position": 0.5, "trend_strength": 20, "trend_bullish": False}
        
        # 4. Smart Filters
        try:
            filter_result = self.filters.run_all_filters(data, asset_name, asset_config)
        except:
            filter_result = {
                "filters": {
                    "session": {"pass": True, "reason": "Default", "quality": 0.5},
                    "volatility": {"pass": True, "reason": "Default", "quality": 0.5, "atr_ratio": 1.0},
                    "trend": {"pass": True, "reason": "Default", "quality": 0.5, "adx": 20},
                    "momentum": {"pass": True, "reason": "Default", "quality": 0.5, "direction": "NEUTRAL", "bullish_count": 0, "bearish_count": 0},
                    "structure": {"pass": True, "reason": "Default", "quality": 0.5, "direction": "NEUTRAL"}
                },
                "composite_score": 0.5,
                "pass_count": 3,
                "total_filters": 5,
                "overall_pass": True,
                "overall_reason": "Default",
                "consensus_direction": "NEUTRAL"
            }
        
        # 5. Pattern Detection
        try:
            patterns = ta.detect_patterns()
        except:
            patterns = {}
        
        # 6. Key Levels
        try:
            pivots = ta.pivot_points()
        except:
            pivots = {}
        
        # 7. Calculate Trade Levels
        close = data['Close'].iloc[-1]
        try:
            atr = ta.atr().iloc[-1]
            if np.isnan(atr) or atr == 0:
                atr = close * 0.02  # Fallback to 2% of price
        except:
            atr = close * 0.02
        
        # Combine signals with simpler logic
        direction_votes = {
            "LONG": 0,
            "SHORT": 0,
            "NEUTRAL": 0
        }
        
        # ML vote (weight: 2)
        if ml_result.get('direction') == 'LONG' and ml_result.get('confidence', 0) > 45:
            direction_votes["LONG"] += 2
        elif ml_result.get('direction') == 'SHORT' and ml_result.get('confidence', 0) > 45:
            direction_votes["SHORT"] += 2
        
        # Filter consensus vote (weight: 2)
        if filter_result.get('consensus_direction') == 'LONG':
            direction_votes["LONG"] += 2
        elif filter_result.get('consensus_direction') == 'SHORT':
            direction_votes["SHORT"] += 2
        
        # Sentiment vote (weight: 1)
        if asset_sentiment.get('bias') == "BULLISH":
            direction_votes["LONG"] += 1
        elif asset_sentiment.get('bias') == "BEARISH":
            direction_votes["SHORT"] += 1
        
        # Pattern vote (weight: 1)
        bullish_patterns = sum(1 for p, d in patterns.items() if d == "BULLISH")
        bearish_patterns = sum(1 for p, d in patterns.items() if d == "BEARISH")
        if bullish_patterns > bearish_patterns:
            direction_votes["LONG"] += 1
        elif bearish_patterns > bullish_patterns:
            direction_votes["SHORT"] += 1
        
        # Technical indicators vote (weight: 2) - NEW fallback
        try:
            rsi = ta.rsi().iloc[-1]
            macd_line, signal_line, _ = ta.macd()
            macd_bullish = macd_line.iloc[-1] > signal_line.iloc[-1]
            
            if rsi < 40 and macd_bullish:
                direction_votes["LONG"] += 2
            elif rsi > 60 and not macd_bullish:
                direction_votes["SHORT"] += 2
            elif rsi < 50 and macd_bullish:
                direction_votes["LONG"] += 1
            elif rsi > 50 and not macd_bullish:
                direction_votes["SHORT"] += 1
        except:
            pass
        
        # Determine final direction - only need 2+ votes for a direction
        max_votes = max(direction_votes.values())
        if max_votes >= 2:
            final_direction = max(direction_votes, key=direction_votes.get)
        else:
            final_direction = "NEUTRAL"
        
        # Calculate confidence
        total_votes = sum(direction_votes.values())
        if total_votes > 0 and final_direction != "NEUTRAL":
            vote_confidence = (direction_votes[final_direction] / 8) * 100  # Max ~8 votes now
        else:
            vote_confidence = 30  # Base confidence even for weak signals
        
        # Combined confidence (ML + Vote + Filter) - more lenient
        ml_conf = ml_result.get('confidence', 50)
        filter_score = filter_result.get('composite_score', 0.5)
        
        combined_confidence = (
            ml_conf * 0.35 +
            vote_confidence * 0.35 +
            filter_score * 100 * 0.30
        )
        
        # Ensure minimum confidence for non-neutral
        if final_direction != "NEUTRAL":
            combined_confidence = max(combined_confidence, 35)
        
        # Calculate trade levels using scan mode multipliers
        sl_mult = self.scan_mode.get('atr_sl_multiplier', 1.5)
        tp1_mult = self.scan_mode.get('atr_tp1_multiplier', 1.5)
        tp2_mult = self.scan_mode.get('atr_tp2_multiplier', 3.0)
        tp3_mult = self.scan_mode.get('atr_tp3_multiplier', 4.5)
        
        if final_direction == "LONG":
            stop_loss = close - (atr * sl_mult)
            tp1 = close + (atr * tp1_mult)
            tp2 = close + (atr * tp2_mult)
            tp3 = close + (atr * tp3_mult)
        elif final_direction == "SHORT":
            stop_loss = close + (atr * sl_mult)
            tp1 = close - (atr * tp1_mult)
            tp2 = close - (atr * tp2_mult)
            tp3 = close - (atr * tp3_mult)
        else:
            stop_loss = tp1 = tp2 = tp3 = close
        
        # Quality assessment - more lenient thresholds
        ml_agreement = ml_result.get('agreement', True)
        filter_pass = filter_result.get('overall_pass', True)
        pass_count = filter_result.get('pass_count', 3)
        
        if combined_confidence >= 70 and filter_pass and ml_agreement:
            quality = "A+"
            quality_desc = "Exceptional setup - all systems aligned"
        elif combined_confidence >= 60 and pass_count >= 4:
            quality = "A"
            quality_desc = "High quality setup"
        elif combined_confidence >= 50 and pass_count >= 3:
            quality = "B"
            quality_desc = "Good setup with minor concerns"
        elif combined_confidence >= 40:
            quality = "C"
            quality_desc = "Average setup - consider reducing size"
        else:
            quality = "D"
            quality_desc = "Low quality - high risk trade"
        
        # Calculate risk reward safely
        risk = abs(close - stop_loss)
        reward = abs(tp2 - close)
        risk_reward = round(reward / risk, 1) if risk > 0 else 2.0
        
        return {
            "asset": asset_name,
            "direction": final_direction,
            "confidence": round(combined_confidence, 1),
            "quality": quality,
            "quality_desc": quality_desc,
            
            # Trade levels
            "entry": close,
            "stop_loss": stop_loss,
            "tp1": tp1,
            "tp2": tp2,
            "tp3": tp3,
            "atr": atr,
            "risk_reward": risk_reward,
            
            # ML Analysis
            "ml": ml_result,
            
            # Sentiment
            "market_sentiment": market_sentiment,
            "asset_sentiment": asset_sentiment,
            
            # Filters
            "filters": filter_result,
            
            # Patterns
            "patterns": patterns,
            
            # Levels
            "pivots": pivots,
            
            # Voting breakdown
            "votes": direction_votes
        }


# ============== VISUALIZATION ==============

def create_signal_chart(data: pd.DataFrame, signal: Dict, asset_name: str) -> go.Figure:
    """Create trading chart with signals"""
    ta = TechnicalAnalysis(data)
    
    fig = make_subplots(
        rows=4, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.03,
        subplot_titles=(f'{asset_name} - {signal["quality"]} Setup', 'MACD', 'RSI', 'Volume'),
        row_heights=[0.45, 0.2, 0.2, 0.15]
    )
    
    # Candlesticks
    fig.add_trace(go.Candlestick(
        x=data.index, open=data['Open'], high=data['High'],
        low=data['Low'], close=data['Close'], name='Price'
    ), row=1, col=1)
    
    # EMAs
    fig.add_trace(go.Scatter(x=data.index, y=ta.ema(8), name='EMA 8', line=dict(color='yellow', width=1)), row=1, col=1)
    fig.add_trace(go.Scatter(x=data.index, y=ta.ema(21), name='EMA 21', line=dict(color='orange', width=1)), row=1, col=1)
    fig.add_trace(go.Scatter(x=data.index, y=ta.ema(50), name='EMA 50', line=dict(color='blue', width=1)), row=1, col=1)
    
    # Trade levels
    if signal['direction'] != 'NEUTRAL':
        fig.add_hline(y=signal['entry'], line_dash="solid", line_color="yellow", annotation_text="Entry", row=1, col=1)
        fig.add_hline(y=signal['stop_loss'], line_dash="dash", line_color="red", annotation_text="Stop Loss", row=1, col=1)
        fig.add_hline(y=signal['tp1'], line_dash="dash", line_color="lime", annotation_text="TP1", row=1, col=1)
        fig.add_hline(y=signal['tp2'], line_dash="dash", line_color="green", annotation_text="TP2", row=1, col=1)
    
    # MACD
    macd_line, signal_line, histogram = ta.macd()
    colors = ['green' if h >= 0 else 'red' for h in histogram]
    fig.add_trace(go.Bar(x=data.index, y=histogram, marker_color=colors, name='MACD Hist'), row=2, col=1)
    fig.add_trace(go.Scatter(x=data.index, y=macd_line, name='MACD', line=dict(color='blue', width=1)), row=2, col=1)
    fig.add_trace(go.Scatter(x=data.index, y=signal_line, name='Signal', line=dict(color='orange', width=1)), row=2, col=1)
    
    # RSI
    rsi = ta.rsi()
    fig.add_trace(go.Scatter(x=data.index, y=rsi, name='RSI', line=dict(color='purple', width=1)), row=3, col=1)
    fig.add_hline(y=70, line_dash="dash", line_color="red", row=3, col=1)
    fig.add_hline(y=30, line_dash="dash", line_color="green", row=3, col=1)
    
    # Volume
    colors = ['green' if data['Close'].iloc[i] >= data['Open'].iloc[i] else 'red' for i in range(len(data))]
    fig.add_trace(go.Bar(x=data.index, y=data['Volume'], marker_color=colors, name='Volume'), row=4, col=1)
    
    fig.update_layout(
        height=800,
        showlegend=False,
        template='plotly_dark',
        xaxis_rangeslider_visible=False
    )
    
    return fig


# ============== MAIN APP ==============

# --- Scan History Tracker ---
class ScanHistory:
    def __init__(self):
        self.conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    def log_scan(self, mode, timeframe, signals):
        c = self.conn.cursor()
        top = signals[0] if signals else None
        c.execute('''INSERT INTO scan_history (timestamp,mode,timeframe,total_signals,
            top_signal_asset,top_signal_direction,top_signal_win_prob,top_signal_quality,signals_json)
            VALUES (?,?,?,?,?,?,?,?,?)''', (
            datetime.now().isoformat(), mode, timeframe, len(signals),
            top['asset'] if top else None, top['direction'] if top else None,
            top.get('win_probability',0) if top else 0, top.get('quality','D') if top else None,
            json.dumps([{'asset':s['asset'],'direction':s['direction'],
                'win_probability':s.get('win_probability',0),'quality':s['quality'],
                'confidence':s['confidence']} for s in signals[:10]])))
        self.conn.commit()
    def get_recent_scans(self, limit=20):
        c = self.conn.cursor()
        c.execute('SELECT * FROM scan_history ORDER BY timestamp DESC LIMIT ?', (limit,))
        columns = [d[0] for d in c.description]
        return [dict(zip(columns, row)) for row in c.fetchall()]

# --- Run full market scan ---
def run_scan(tf_config, scan_mode, account_size, risk_percent):
    all_signals, errors = [], []
    all_assets = [(t,n,c) for t,assets in ASSETS.items() for n,c in assets.items()]
    for asset_type, name, config in all_assets:
        try:
            data = fetch_data(config['symbol'], tf_config['interval'], tf_config['days'])
            if data is None or len(data) < 50:
                errors.append(f"{name}: Insufficient data"); continue
            generator = SignalGenerator(scan_mode=scan_mode)
            signal = generator.generate_signal(data, name, config, asset_type)
            signal['asset_type'] = asset_type
            # Win probability
            base_prob = 50
            ml_conf = signal['ml'].get('confidence',50)
            ml_agree = signal['ml'].get('agreement',True)
            ml_boost = (ml_conf-50)*0.3 if ml_agree else (ml_conf-50)*0.15
            pass_count = signal['filters'].get('pass_count',3)
            filter_boost = (pass_count/5 - 0.5)*20
            sent_bias = signal['asset_sentiment'].get('bias','NEUTRAL')
            if (signal['direction']=='LONG' and sent_bias=='BULLISH') or \
               (signal['direction']=='SHORT' and sent_bias=='BEARISH'):
                sentiment_boost = 5
            elif sent_bias == 'NEUTRAL': sentiment_boost = 0
            else: sentiment_boost = -5
            win_prob = max(25, min(85, base_prob + ml_boost + filter_boost + sentiment_boost))
            signal['win_probability'] = round(win_prob, 1)
            # Risk level
            if win_prob >= 65: signal['risk_level']="LOW"; signal['risk_emoji']="🟢"
            elif win_prob >= 50: signal['risk_level']="MEDIUM"; signal['risk_emoji']="🟡"
            elif win_prob >= 40: signal['risk_level']="HIGH"; signal['risk_emoji']="🟠"
            else: signal['risk_level']="VERY HIGH"; signal['risk_emoji']="🔴"
            # Suggested size
            sizes = {"LOW":"100%","MEDIUM":"75%","HIGH":"50%","VERY HIGH":"25%"}
            signal['suggested_size'] = sizes[signal['risk_level']]
            if signal['direction'] != 'NEUTRAL':
                all_signals.append(signal)
        except Exception as e:
            errors.append(f"{name}: {str(e)[:50]}"); continue
    return all_signals, errors

def apply_mode_filters(signals, scan_mode):
    risk_order = {"LOW":0,"MEDIUM":1,"HIGH":2,"VERY HIGH":3}
    max_risk = risk_order.get(scan_mode.get('max_risk_level','VERY HIGH'), 3)
    filtered = []
    for s in signals:
        if s.get('win_probability',0) < scan_mode.get('min_win_prob',0): continue
        if s.get('confidence',0) < scan_mode.get('min_confidence',0): continue
        if s.get('quality','D') not in scan_mode.get('show_grades',["A+","A","B","C","D"]): continue
        if risk_order.get(s.get('risk_level','VERY HIGH'),3) > max_risk: continue
        if scan_mode.get('require_ml_agreement',False) and not s['ml'].get('agreement',True): continue
        if s['filters'].get('pass_count',0) < scan_mode.get('min_filters_passed',0): continue
        filtered.append(s)
    return filtered

def main():
    st.title("🤖 Trade Finder Pro v4.0")
    st.markdown("*Auto-Scan • Sniper Mode • Mobile-Ready*")
    
    # Initialize components
    strategy_builder = StrategyBuilder()
    journal = TradeJournal()
    correlation = CorrelationAnalyzer()
    scan_history = ScanHistory()
    
    # Session state for auto-scan
    if 'auto_scan_active' not in st.session_state:
        st.session_state.auto_scan_active = False
    if 'last_scan_time' not in st.session_state:
        st.session_state.last_scan_time = None
    if 'last_signals' not in st.session_state:
        st.session_state.last_signals = []
    if 'scan_count' not in st.session_state:
        st.session_state.scan_count = 0
    
    # Sidebar
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        page = st.radio("Navigation", [
            "🎯 Signal Scanner",
            "📊 Single Analysis", 
            "📈 Trade Journal",
            "🔧 Strategy Builder",
            "⚠️ Risk Tools",
            "📜 Scan History"
        ])
        
        st.markdown("---")
        
        # Scan Mode selector
        st.subheader("🎮 Scan Mode")
        selected_mode = st.selectbox("Mode", list(SCAN_MODES.keys()), index=0)
        scan_mode = SCAN_MODES[selected_mode]
        st.caption(scan_mode['description'])
        
        st.markdown("---")
        
        # Common settings
        timeframe = st.selectbox("Timeframe", list(TIMEFRAMES.keys()))
        tf_config = TIMEFRAMES[timeframe]
        
        st.markdown("---")
        st.subheader("💰 Account")
        account_size = st.number_input("Account Size ($)", 100, 1000000, 10000, 100)
        risk_percent = st.slider("Risk per Trade (%)", 0.5, 5.0, 1.0, 0.5)
        
        st.markdown("---")
        refresh_interval = st.selectbox("Auto-Refresh Interval", [30, 60, 120, 300], index=1,
            format_func=lambda x: f"{x}s ({x//60}m)" if x >= 60 else f"{x}s")
        
        st.markdown("---")
        st.caption(f"Hold Time: {tf_config['hold_time']}")
        st.caption(f"Mode: {selected_mode}")
        st.caption("⚠️ Mock trading only")
    
    # ============== SIGNAL SCANNER (v4 with auto-scan) ==============
    if page == "🎯 Signal Scanner":
        st.header("🎯 AI Signal Scanner")
        
        # Auto-scan toggle row
        col_toggle, col_status, col_info = st.columns([1, 1, 2])
        with col_toggle:
            auto_scan = st.toggle("🔄 Auto-Scan", value=st.session_state.auto_scan_active, key="auto_toggle")
            st.session_state.auto_scan_active = auto_scan
        with col_status:
            if st.session_state.auto_scan_active:
                st.markdown('<p class="scan-active">● LIVE SCANNING</p>', unsafe_allow_html=True)
            else:
                st.markdown('<p class="scan-inactive">○ Paused</p>', unsafe_allow_html=True)
        with col_info:
            if st.session_state.last_scan_time:
                elapsed = (datetime.now() - st.session_state.last_scan_time).seconds
                next_scan = max(0, refresh_interval - elapsed)
                st.caption(f"Last: {st.session_state.last_scan_time.strftime('%H:%M:%S')} | Next: {next_scan}s | Scans: {st.session_state.scan_count}")
            else:
                st.caption("No scans yet")
        
        st.markdown(f"**{selected_mode}** — {scan_mode['description']}")
        
        # Manual scan button
        manual_scan = st.button("🔍 Scan Now", type="primary", use_container_width=True)
        
        # Auto-scan trigger
        should_scan = manual_scan
        if st.session_state.auto_scan_active:
            if st.session_state.last_scan_time is None:
                should_scan = True
            elif (datetime.now() - st.session_state.last_scan_time).seconds >= refresh_interval:
                should_scan = True
        
        if should_scan:
            with st.spinner(f"🔍 Scanning all markets ({selected_mode})..."):
                all_signals, errors = run_scan(tf_config, scan_mode, account_size, risk_percent)
            filtered_signals = apply_mode_filters(all_signals, scan_mode)
            filtered_signals.sort(key=lambda x: -x.get('win_probability', 0))
            st.session_state.last_scan_time = datetime.now()
            st.session_state.last_signals = filtered_signals
            st.session_state.scan_count += 1
            scan_history.log_scan(selected_mode, timeframe, filtered_signals)
            if errors:
                with st.expander(f"⚠️ {len(errors)} issues"):
                    for err in errors:
                        st.text(err)
        
        # Display results
        signals_to_show = st.session_state.last_signals
        
        if not signals_to_show:
            if st.session_state.last_scan_time:
                st.info("No signals match current mode filters. Try Standard Mode for all signals.")
            else:
                st.info("Click 'Scan Now' or enable Auto-Scan to start.")
        else:
            st.markdown("---")
            col1, col2, col3, col4, col5 = st.columns(5)
            with col1:
                st.metric("Setups", len(signals_to_show))
            with col2:
                st.metric("🟢 Low Risk", len([s for s in signals_to_show if s['risk_level']=="LOW"]))
            with col3:
                st.metric("🟡 Medium", len([s for s in signals_to_show if s['risk_level']=="MEDIUM"]))
            with col4:
                st.metric("🟠 High", len([s for s in signals_to_show if s['risk_level'] in ["HIGH","VERY HIGH"]]))
            with col5:
                avg_prob = sum(s['win_probability'] for s in signals_to_show) / len(signals_to_show)
                st.metric("Avg Win %", f"{avg_prob:.0f}%")
            
            st.markdown("---")
            
            for i, sig in enumerate(signals_to_show):
                quality_colors = {'A+': '🟢', 'A': '🔵', 'B': '🟡', 'C': '🟠', 'D': '🔴'}
                quality_color = quality_colors.get(sig['quality'], '⚪')
                direction_emoji = "📈" if sig['direction'] == 'LONG' else "📉"
                
                header = f"{quality_color} **{sig['quality']}** | {sig['asset']} | {direction_emoji} {sig['direction']} | " \
                         f"Win: **{sig['win_probability']:.0f}%** {sig['risk_emoji']} | R:R 1:{sig['risk_reward']}"
                
                with st.expander(header):
                    if sig['risk_level'] in ["HIGH", "VERY HIGH"]:
                        st.warning(f"⚠️ **{sig['risk_level']} RISK** - Reduce size to {sig['suggested_size']}")
                    
                    col1, col2, col3, col4 = st.columns(4)
                    with col1:
                        st.markdown("**📍 Trade Levels**")
                        st.code(f"Entry:     {sig['entry']:.5f}\nStop Loss: {sig['stop_loss']:.5f}\nTP1:       {sig['tp1']:.5f}\nTP2:       {sig['tp2']:.5f}\nTP3:       {sig['tp3']:.5f}\nR:R:       1:{sig['risk_reward']}")
                    with col2:
                        st.markdown("**🎲 Probability**")
                        st.write(f"**Win: {sig['win_probability']:.0f}%**")
                        st.progress(sig['win_probability'] / 100)
                        st.write(f"Risk: {sig['risk_emoji']} {sig['risk_level']}")
                        st.write(f"Size: {sig['suggested_size']}")
                    with col3:
                        st.markdown("**🤖 AI Analysis**")
                        ml_agree = '✅' if sig['ml']['agreement'] else '❌'
                        st.write(f"ML: {sig['ml']['direction']} ({sig['ml']['confidence']:.0f}%)")
                        st.write(f"Agree: {ml_agree}")
                        st.write(f"Sentiment: {sig['asset_sentiment']['bias']}")
                    with col4:
                        st.markdown("**🔍 Filters**")
                        st.write(f"Passed: {sig['filters']['pass_count']}/{sig['filters']['total_filters']}")
                        for fname, fdata in sig['filters']['filters'].items():
                            icon = "✅" if fdata['pass'] else "❌"
                            st.write(f"{icon} {fname}")
                    
                    st.markdown("---")
                    sizer = PositionSizer(account_size, risk_percent)
                    pos = sizer.calculate_position_size(sig['entry'], sig['stop_loss'])
                    size_multiplier = {'100%':1.0,'75%':0.75,'50%':0.5,'25%':0.25}[sig['suggested_size']]
                    adjusted_risk = pos['risk_amount'] * size_multiplier
                    col1, col2 = st.columns(2)
                    with col1:
                        st.markdown(f"**💰 Full:** ${pos['risk_amount']:.2f} risk ({risk_percent}%)")
                    with col2:
                        st.markdown(f"**🎯 Adjusted:** ${adjusted_risk:.2f} risk ({risk_percent * size_multiplier:.1f}%)")
                    
                    if st.button(f"📝 Log Trade: {sig['asset']}", key=f"log_{sig['asset']}_{i}_{st.session_state.scan_count}"):
                        trade_id = journal.log_trade({
                            'asset': sig['asset'], 'direction': sig['direction'],
                            'entry': sig['entry'], 'stop_loss': sig['stop_loss'],
                            'take_profit': sig['tp2'], 'confidence': sig['confidence'],
                            'ml_score': sig['ml']['confidence'],
                            'sentiment_score': sig['asset_sentiment']['composite_score'],
                            'filters': sig['filters'],
                        })
                        st.success(f"✅ Trade logged (ID: {trade_id})")
        
        # Auto-refresh trigger
        if st.session_state.auto_scan_active:
            time.sleep(min(refresh_interval, 5))
            st.rerun()
    
    # ============== SINGLE ANALYSIS ==============
    elif page == "📊 Single Analysis":
        st.header("📊 Deep Analysis")
        
        col1, col2 = st.columns(2)
        with col1:
            asset_type = st.selectbox("Type", ["Crypto", "Forex"])
        with col2:
            asset_name = st.selectbox("Asset", list(ASSETS[asset_type].keys()))
        
        asset_config = ASSETS[asset_type][asset_name]
        
        if st.button("🔍 Analyze", type="primary"):
            with st.spinner("Running AI analysis..."):
                data = fetch_data(asset_config['symbol'], tf_config['interval'], tf_config['days'])
                
                if data is None or len(data) < 50:
                    st.error("Insufficient data")
                    return
                
                generator = SignalGenerator(scan_mode=scan_mode)
                signal = generator.generate_signal(data, asset_name, asset_config, asset_type)
            
            # Quality badge
            quality_colors = {'A+': '🟢', 'A': '🔵', 'B': '🟡', 'C': '🟠', 'D': '🔴'}
            
            col1, col2, col3, col4, col5 = st.columns(5)
            with col1:
                direction_emoji = "📈" if signal['direction'] == 'LONG' else "📉" if signal['direction'] == 'SHORT' else "⏸️"
                st.metric("Direction", f"{direction_emoji} {signal['direction']}")
            with col2:
                st.metric("Quality", f"{quality_colors.get(signal['quality'], '⚪')} {signal['quality']}")
            with col3:
                st.metric("Confidence", f"{signal['confidence']:.0f}%")
            with col4:
                st.metric("ML Score", f"{signal['ml']['confidence']:.0f}%")
            with col5:
                st.metric("R:R", f"1:{signal['risk_reward']}")
            
            # Chart
            st.plotly_chart(create_signal_chart(data, signal, asset_name), use_container_width=True)
            
            # Detailed breakdown
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("🤖 ML Analysis")
                st.write(f"**Direction:** {signal['ml']['direction']}")
                st.write(f"**Confidence:** {signal['ml']['confidence']:.1f}%")
                st.write(f"**RF & GB Agree:** {'✅ Yes' if signal['ml']['agreement'] else '❌ No'}")
                
                st.markdown("**Probabilities:**")
                probs = signal['ml']['probabilities']
                st.progress(probs['long'], text=f"Long: {probs['long']:.0%}")
                st.progress(probs['short'], text=f"Short: {probs['short']:.0%}")
                
                st.subheader("📊 Sentiment")
                st.write(f"**Asset Bias:** {signal['asset_sentiment']['bias']} ({signal['asset_sentiment']['composite_score']:.0f})")
                st.write(f"**RSI:** {signal['asset_sentiment']['rsi']:.1f}")
                st.write(f"**Market:** {signal['market_sentiment'].get('bias', 'N/A')}")
            
            with col2:
                st.subheader("🔍 Filter Results")
                st.write(f"**Passed:** {signal['filters']['pass_count']}/{signal['filters']['total_filters']}")
                st.write(f"**Composite Score:** {signal['filters']['composite_score']:.0%}")
                st.write(f"**Overall:** {signal['filters']['overall_reason']}")
                
                for fname, fdata in signal['filters']['filters'].items():
                    icon = "✅" if fdata['pass'] else "❌"
                    st.write(f"{icon} **{fname}:** {fdata['reason']}")
                
                if signal['patterns']:
                    st.subheader("🕯️ Patterns")
                    for pattern, direction in signal['patterns'].items():
                        st.write(f"• {pattern}: {direction}")
            
            # Trade setup
            if signal['direction'] != 'NEUTRAL':
                st.markdown("---")
                st.subheader("🎯 Trade Setup")
                
                st.code(f"""
{signal['direction']} {asset_name}
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Entry:      {signal['entry']:.5f}
Stop Loss:  {signal['stop_loss']:.5f}
TP1 (1R):   {signal['tp1']:.5f}
TP2 (2R):   {signal['tp2']:.5f}
TP3 (3R):   {signal['tp3']:.5f}
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Quality:    {signal['quality']} - {signal['quality_desc']}
Confidence: {signal['confidence']:.0f}%
Hold Time:  {tf_config['hold_time']}
                """)
    
    # ============== TRADE JOURNAL ==============
    elif page == "📈 Trade Journal":
        st.header("📈 Trade Journal")
        
        tab1, tab2, tab3 = st.tabs(["📊 Performance", "📝 Open Trades", "📜 History"])
        
        with tab1:
            stats = journal.get_performance_stats()
            
            if stats['total_trades'] == 0:
                st.info("No closed trades yet. Start logging trades from the scanner!")
            else:
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("Total Trades", stats['total_trades'])
                with col2:
                    st.metric("Win Rate", f"{stats['win_rate']}%")
                with col3:
                    st.metric("Profit Factor", stats['profit_factor'])
                with col4:
                    st.metric("Avg R-Multiple", f"{stats['avg_r_multiple']}R")
                
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("Wins / Losses", f"{stats['wins']} / {stats['losses']}")
                with col2:
                    st.metric("Expectancy", f"{stats['expectancy']:.4f}")
                
                # By asset
                st.subheader("Performance by Asset")
                by_asset = journal.get_performance_by_asset()
                if by_asset:
                    df = pd.DataFrame(by_asset).T
                    st.dataframe(df, use_container_width=True)
        
        with tab2:
            open_trades = journal.get_open_trades()
            
            if not open_trades:
                st.info("No open trades")
            else:
                for trade in open_trades:
                    with st.expander(f"{trade['direction']} {trade['asset']} @ {trade['entry_price']:.5f}"):
                        st.write(f"Entry: {trade['entry_price']:.5f}")
                        st.write(f"Stop Loss: {trade['stop_loss']:.5f}")
                        st.write(f"Take Profit: {trade['take_profit']:.5f}")
                        st.write(f"Confidence: {trade['confidence']:.0f}%")
                        
                        exit_price = st.number_input(f"Exit Price", key=f"exit_{trade['id']}", value=trade['entry_price'])
                        if st.button(f"Close Trade", key=f"close_{trade['id']}"):
                            result = journal.close_trade(trade['id'], exit_price)
                            st.success(f"Trade closed! P&L: {result['pnl']:.5f} ({result['r_multiple']:.1f}R)")
                            st.rerun()
        
        with tab3:
            history = journal.get_trade_history()
            
            if not history:
                st.info("No trade history")
            else:
                for trade in history:
                    pnl_color = "🟢" if trade['pnl'] > 0 else "🔴"
                    st.write(f"{pnl_color} {trade['asset']} {trade['direction']} | P&L: {trade['pnl']:.5f} | {trade['r_multiple']:.1f}R")
    
    # ============== STRATEGY BUILDER ==============
    elif page == "🔧 Strategy Builder":
        st.header("🔧 Strategy Builder")
        
        strategy = strategy_builder.get_default_strategy()
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("📊 Signal Thresholds")
            strategy['min_confidence'] = st.slider("Min Confidence %", 40, 90, 60)
            strategy['min_ml_score'] = st.slider("Min ML Score %", 40, 90, 55)
            strategy['min_filters_passed'] = st.slider("Min Filters Passed", 2, 5, 4)
            strategy['require_mtf_alignment'] = st.checkbox("Require MTF Alignment", False)
        
        with col2:
            st.subheader("⚠️ Risk Management")
            strategy['risk_management']['risk_percent'] = st.slider("Risk per Trade %", 0.5, 5.0, 2.0, 0.5)
            strategy['risk_management']['max_positions'] = st.slider("Max Open Positions", 1, 10, 3)
            strategy['risk_management']['max_correlation'] = st.slider("Max Correlation", 0.5, 0.9, 0.7, 0.1)
        
        st.subheader("📈 Indicators")
        col1, col2, col3 = st.columns(3)
        with col1:
            strategy['indicators']['use_rsi'] = st.checkbox("Use RSI", True)
            strategy['indicators']['rsi_oversold'] = st.number_input("RSI Oversold", 10, 40, 30)
            strategy['indicators']['rsi_overbought'] = st.number_input("RSI Overbought", 60, 90, 70)
        with col2:
            strategy['indicators']['use_macd'] = st.checkbox("Use MACD", True)
            strategy['indicators']['use_bollinger'] = st.checkbox("Use Bollinger", True)
        with col3:
            strategy['indicators']['use_ema_cross'] = st.checkbox("Use EMA Cross", True)
            strategy['indicators']['ema_fast'] = st.number_input("Fast EMA", 5, 20, 8)
            strategy['indicators']['ema_slow'] = st.number_input("Slow EMA", 15, 50, 21)
        
        st.subheader("🔍 Filters")
        col1, col2 = st.columns(2)
        with col1:
            strategy['filters']['check_session'] = st.checkbox("Check Trading Session", True)
            strategy['filters']['check_volatility'] = st.checkbox("Check Volatility", True)
        with col2:
            strategy['filters']['check_trend'] = st.checkbox("Check Trend Strength", True)
            strategy['filters']['min_adx'] = st.number_input("Min ADX", 15, 30, 20)
        
        st.markdown("---")
        
        col1, col2 = st.columns(2)
        with col1:
            strategy_name = st.text_input("Strategy Name", "My Strategy")
            if st.button("💾 Save Strategy", type="primary"):
                strategy['name'] = strategy_name
                if strategy_builder.save_strategy(strategy_name, strategy):
                    st.success(f"Strategy '{strategy_name}' saved!")
        
        with col2:
            saved_strategies = strategy_builder.list_strategies()
            if saved_strategies:
                load_name = st.selectbox("Load Strategy", saved_strategies)
                if st.button("📂 Load"):
                    loaded = strategy_builder.load_strategy(load_name)
                    if loaded:
                        st.success(f"Loaded '{load_name}'")
                        st.json(loaded)
    
    # ============== RISK TOOLS ==============
    elif page == "⚠️ Risk Tools":
        st.header("⚠️ Risk Management Tools")
        
        tab1, tab2, tab3 = st.tabs(["📊 Correlation Matrix", "💰 Position Sizer", "📉 Risk Calculator"])
        
        with tab1:
            st.subheader("Asset Correlation Matrix")
            
            if st.button("Calculate Correlations"):
                with st.spinner("Calculating..."):
                    corr_matrix = correlation.calculate_correlations()
                    
                    if not corr_matrix.empty:
                        fig = go.Figure(data=go.Heatmap(
                            z=corr_matrix.values,
                            x=corr_matrix.columns,
                            y=corr_matrix.index,
                            colorscale='RdYlGn',
                            zmid=0
                        ))
                        fig.update_layout(height=600, title="30-Day Return Correlation")
                        st.plotly_chart(fig, use_container_width=True)
                        
                        st.markdown("**⚠️ High correlations (>0.7):** Avoid same-direction trades")
                        st.markdown("**ℹ️ Negative correlations:** Natural hedges")
        
        with tab2:
            st.subheader("Position Size Calculator")
            
            col1, col2 = st.columns(2)
            with col1:
                entry = st.number_input("Entry Price", value=1.0850, format="%.5f")
                stop_loss = st.number_input("Stop Loss", value=1.0820, format="%.5f")
            with col2:
                acc_size = st.number_input("Account Size ($)", value=10000)
                risk_pct = st.number_input("Risk %", value=2.0, format="%.1f")
            
            if st.button("Calculate"):
                sizer = PositionSizer(acc_size, risk_pct)
                result = sizer.calculate_position_size(entry, stop_loss)
                
                st.success(f"""
                **Risk Amount:** ${result['risk_amount']:.2f}
                **Stop Distance:** {result['stop_distance']:.5f}
                **Standard Lots:** {result['lot_size']:.2f}
                **Mini Lots:** {result['mini_lots']:.2f}
                **Micro Lots:** {result['micro_lots']:.2f}
                """)
        
        with tab3:
            st.subheader("Risk of Ruin Calculator")
            
            col1, col2 = st.columns(2)
            with col1:
                win_rate = st.slider("Win Rate %", 30, 80, 55) / 100
                risk_per_trade = st.slider("Risk per Trade %", 1, 10, 2) / 100
            with col2:
                avg_win = st.number_input("Avg Win (R)", value=2.0)
                avg_loss = st.number_input("Avg Loss (R)", value=1.0)
            
            sizer = PositionSizer(10000, 2)
            kelly = sizer.kelly_criterion(win_rate, avg_win, avg_loss)
            ror = sizer.calculate_risk_of_ruin(win_rate, risk_per_trade)
            
            st.markdown(f"""
            **Kelly Criterion (Half):** {kelly:.1%} of account per trade
            **Risk of Ruin:** {ror:.2%}
            **Expectancy:** {(win_rate * avg_win) - ((1-win_rate) * avg_loss):.2f}R per trade
            """)
            
            if ror > 0.1:
                st.warning("⚠️ Risk of ruin is high! Consider reducing position size.")
            elif kelly < risk_per_trade:
                st.warning(f"⚠️ You're risking more than Kelly suggests ({kelly:.1%})")
    
    # ============== SCAN HISTORY ==============
    elif page == "📜 Scan History":
        st.header("📜 Scan History")
        st.markdown("Track what the auto-scanner has found over time")
        
        recent_scans = scan_history.get_recent_scans(50)
        
        if not recent_scans:
            st.info("No scan history yet. Run the scanner to start building history.")
        else:
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Total Scans", len(recent_scans))
            with col2:
                avg_signals = sum(s['total_signals'] for s in recent_scans) / len(recent_scans)
                st.metric("Avg Signals/Scan", f"{avg_signals:.1f}")
            with col3:
                best = max(recent_scans, key=lambda x: x.get('top_signal_win_prob', 0))
                st.metric("Best Win Prob", f"{best.get('top_signal_win_prob', 0):.0f}%")
            
            st.markdown("---")
            for scan in recent_scans[:20]:
                ts = scan['timestamp'][:19].replace('T', ' ')
                top_asset = scan.get('top_signal_asset', 'None')
                top_dir = scan.get('top_signal_direction', '-')
                top_prob = scan.get('top_signal_win_prob', 0)
                top_quality = scan.get('top_signal_quality', '-')
                total = scan.get('total_signals', 0)
                mode = scan.get('mode', '-')
                
                if total > 0:
                    st.write(f"**{ts}** | {mode} | {total} signals | Top: {top_quality} {top_asset} {top_dir} ({top_prob:.0f}%)")
                else:
                    st.write(f"**{ts}** | {mode} | No signals found")


if __name__ == "__main__":
    main()
