# 🤖 Trade Finder Pro v4.0 - Auto-Scan Edition

**Auto-Refresh • Sniper Mode • Mobile-Ready • ML-Powered**

A professional-grade trading analysis tool with auto-scanning, multiple risk modes, and mobile-optimised design. For mock/paper trading to test AI capabilities.

## 🚀 Quick Start

```bash
pip3 install -r requirements.txt
streamlit run app.py
```

Opens at `http://localhost:8501`

---

## 🆕 What's New in V4

### 🔄 Auto-Scan Toggle
- **ON/OFF switch** in the Signal Scanner page
- Configurable refresh interval: 30s, 60s, 2min, 5min
- Live scanning indicator with pulse animation
- Scan counter and next-scan countdown
- Results persist between refreshes via session state
- Scan history logged to database for trend tracking

### 🎮 Three Scan Modes

| Mode | Focus | Filters | Best For |
|------|-------|---------|----------|
| **🎯 Sniper** | Low risk, high win prob | A+/A only, ML agreement required, 4+ filters, 60%+ win prob | Consistent small gains |
| **⚡ Scalp** | Quick trades | A+/A/B, 3+ filters, 55%+ win prob, tight stops | Fast in-and-out |
| **📊 Standard** | All signals | All grades, no minimum filters | Full market view |

### 🎯 Sniper Mode Details
- **Tighter stop losses** (1x ATR instead of 1.5x)
- **Conservative take profits** (TP1 at 1:1 R:R, TP2 at 1:1.5)
- **Requires ML model agreement** (both Random Forest + Gradient Boosting)
- **Minimum 4/5 filters must pass**
- **Only shows A+ and A grade setups**
- **Minimum 60% estimated win probability**

### 📱 Mobile Optimisations
- Responsive CSS that adapts to phone screens
- Compact signal cards on smaller viewports
- Touch-friendly toggle and buttons
- Reduced padding for mobile browsers

### 📜 Scan History
- New page tracking all auto-scan results over time
- See which signals appeared repeatedly (conviction)
- Track best win probability across scans
- Average signals per scan metrics

---

## 📱 Running on iPhone

### Option 1: Streamlit Community Cloud (Recommended - FREE)

1. Push your code to a **GitHub repository**:
   ```
   your-repo/
   ├── app.py
   ├── requirements.txt
   └── trade_journal.db  (optional, will be created)
   ```

2. Go to [share.streamlit.io](https://share.streamlit.io)

3. Sign in with GitHub, select your repo

4. Deploy — you'll get a URL like `https://your-app.streamlit.app`

5. **Open that URL in Safari on your iPhone** — bookmark it or add to Home Screen

6. To add to Home Screen: Share → Add to Home Screen (acts like a native app)

### Option 2: Run Locally + Access via Phone

1. Run on your Mac/PC:
   ```bash
   streamlit run app.py --server.address 0.0.0.0
   ```

2. Find your computer's local IP (e.g. `192.168.1.50`)

3. On iPhone (same WiFi), open Safari: `http://192.168.1.50:8501`

### Option 3: Cloud VM (Always-On)

Deploy on a cheap cloud VM (DigitalOcean $6/mo, AWS Lightsail $3.50/mo):

```bash
# On the VM
sudo apt update && sudo apt install python3-pip -y
pip3 install -r requirements.txt
nohup streamlit run app.py --server.port 8501 --server.address 0.0.0.0 &
```

Access from anywhere via the VM's public IP.

---

## 🎯 Quality Grading System

| Grade | Requirements | Action |
|-------|-------------|--------|
| **A+** | 70%+ confidence, all filters pass, ML models agree | ✅ High conviction |
| **A** | 60%+ confidence, 4+ filters pass | ✅ Good trade |
| **B** | 50%+ confidence, 3+ filters pass | ⚠️ Caution |
| **C** | 40%+ confidence | ⚠️ Reduce size |
| **D** | Below thresholds | ❌ Skip |

---

## 🤖 How the ML Engine Works

### Feature Engineering (25+ features)
- **Price**: Returns (1, 5, 10, 20 period), volatility, ATR
- **Trend**: EMA distances (8, 21, 50), EMA cross
- **Momentum**: RSI, MACD, Stochastic, CCI, Williams %R
- **Volatility**: Bollinger position/width
- **Volume**: Volume ratio, OBV change, MFI

### Dual Model Ensemble
- Random Forest (100 trees, depth 10)
- Gradient Boosting (100 estimators, depth 5)
- 5-fold cross-validation
- Agreement detection: both must predict same direction

---

## 💰 Risk Management

### Position Sizing
```
Risk Amount = Account Size × Risk %
Stop Distance = |Entry - Stop Loss|
Position Size = Risk Amount / Stop Distance
```

### Sniper Mode Sizing
- Tighter stops (1x ATR) = larger position per dollar risked
- Conservative targets = higher win rate
- Default risk: 1% per trade (vs 2% standard)

---

## ⚙️ Configuration

### Timeframes
| Timeframe | ML Lookback | Hold Time |
|-----------|-------------|-----------|
| 15 Minutes | 500 candles | 1-4 hours |
| 1 Hour | 500 candles | 4-24 hours |
| 4 Hours | 500 candles | 1-5 days |
| Daily | 500 candles | 1-4 weeks |

### Assets
- **Crypto (8)**: BTC, ETH, SOL, XRP, ADA, DOGE, AVAX, LINK
- **Forex (8)**: EUR/USD, GBP/USD, USD/JPY, AUD/USD, USD/CAD, NZD/USD, EUR/GBP, GBP/JPY

---

## 🛡️ Important Notes

- ML models typically achieve 55-65% accuracy
- **No system is 100% accurate** — always use stop losses
- Paper trade for at least 50 trades before real money
- Auto-scan uses yfinance free data (may have delays)
- Sniper mode may show 0 signals in quiet markets — that's by design

---

## 📄 License

MIT License - For educational/mock trading only.

---

Built with Python, Streamlit, Scikit-learn, and Plotly
