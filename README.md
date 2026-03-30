#  Market Regime Detection using Gaussian HMM (Nifty 50)

Detect hidden market regimes — **Bull, Bear, and Sideways** — in the Nifty 50 index using a **Gaussian Hidden Markov Model implemented from scratch** with NumPy and SciPy (no hmmlearn).

Built on **28 years of real market data (1995–2023)**, this project goes beyond modeling:

-  Regime classification with probabilistic inference  
-  Strategy backtesting across different market phases  
-  Performance comparison vs Buy & Hold  
-  Equity curves, regime overlays, and analytics  

 Includes a **one-click execution pipeline** that:
- sets up the environment  
- trains the model  
- generates all visualizations  
- pushes results to GitHub  

Perfect for **quantitative finance, algorithmic trading, and ML in markets**.

---

##  Results at a Glance

### Detected Regimes (K = 3)

| Regime | % of Days | Mean Daily Return | Volatility | Avg Duration |
|---|---|---|---|---|
|  Bear / Crisis | ~15% | −0.143% | 2.86% | 12 days |
|  Sideways / Transition | ~43% | +0.046% | 1.29% | 14 days |
|  Bull / Rally | ~42% | +0.110% | 0.70% | 22 days |

### Strategy Benchmark (Rs 1,00,000 invested in 1996)

| Strategy | CAGR | Sharpe | Max Drawdown | Rs 1L → Final Value |
|---|---|---|---|---|
|  **HMM Strategy** | **11.75%** | **0.994** | **−17.9%** | **Rs 18.7L** |
|  Buy & Hold | 12.57% | 0.506 | −59.9% | Rs 22.7L |
|  MA Crossover | 8.78% | 0.511 | −44.0% | Rs 9.2L |
|  RSI Mean-Revert | 1.54% | 0.087 | −50.3% | Rs 1.5L |

> **Key insight:** HMM nearly matches Buy & Hold in raw returns (11.75% vs 12.57% CAGR)
> but with dramatically better risk — **Sharpe 0.994 vs 0.506** and max drawdown of only
> **−18% vs −60%**. During 2008 and COVID crashes the model correctly shifted to cash.

### Profit Simulation (28-year period)

| Investment | HMM Strategy | Buy & Hold | MA Crossover |
|---|---|---|---|
| Rs 10,000 | Rs 1.87L (+Rs 1.77L) | Rs 2.27L (+Rs 2.17L) | Rs 0.92L (+Rs 0.82L) |
| Rs 1,00,000 | Rs 18.7L (+Rs 17.7L) | Rs 22.7L (+Rs 21.7L) | Rs 9.2L (+Rs 8.2L) |
| Rs 10,00,000 | Rs 1.87Cr (+Rs 1.77Cr) | Rs 2.27Cr (+Rs 2.17Cr) | Rs 92L (+Rs 82L) |

---

##  Project Structure

```
nifty-hmm-regime-detection/
│
├── gaussian_hmm_nifty.py          # Full model + strategies + all figures
├── requirements.txt               # Python dependencies
├── run_and_push.bat               # Windows one-click: run + push to GitHub
├── run_and_push.sh                # Linux/Mac one-click: run + push to GitHub
├── .gitignore
├── README.md
│
├── data/
│   └── Nifty_50_Historical_Data.csv   # Raw OHLCV data (1995–2023)
│
└── outputs/                           # Auto-generated on first run
    ├── fig1_regime_overview.png       # HMM regime overview
    ├── fig2_deep_analytics.png        # Deep regime analytics
    ├── fig3_equity_curves.png         # Strategy equity + drawdown
    ├── fig4_profit_dashboard.png      # Profit benchmark dashboard
    ├── fig5_price_behaviour.png       # Price & indicator analysis
    ├── fig6_metrics_table.png         # Full metrics + radar chart
    └── nifty_full_analysis.csv        # Labelled dataset with equity curves
```

---

##  Quickstart

### Step 1 — Clone
```bash
git clone https://github.com/<your-username>/nifty-hmm-regime-detection.git
cd nifty-hmm-regime-detection
```

### Step 2 — Install dependencies
```bash
pip install -r requirements.txt
```

### Step 3 — Run
```bash
python gaussian_hmm_nifty.py
```

All 6 figures and the labelled CSV are saved to `outputs/`.

---

##  Implementation Details

### Gaussian HMM (from scratch)
- **No `hmmlearn`** — entirely custom NumPy/SciPy implementation
- **Baum-Welch EM** (Forward-Backward in log-space) for parameter learning
- **Viterbi algorithm** for MAP state sequence decoding
- Diagonal Gaussian emissions per hidden state
- Z-score feature normalisation before fitting

### Features used for HMM training
| Feature | Description |
|---|---|
| `log_return` | Daily log return |
| `hl_range` | (High − Low) / Close — intraday volatility |
| `rolling_vol` | 10-day realised volatility |
| `rolling_mean` | 10-day momentum |

### Trading strategies
| Strategy | Logic |
|---|---|
| **HMM** | 100% long (Bull), 50% long (Sideways), 100% cash (Bear) |
| **Buy & Hold** | Buy day 1, hold forever |
| **MA Crossover** | Long when MA20 > MA50, else cash |
| **RSI Mean-Revert** | Buy RSI < 35, sell RSI > 65 |

---

##  Generated Figures

| Figure | Contents |
|---|---|
| `fig1_regime_overview.png` | Log-scale price with regime shading, log-returns, transition matrix, emission distributions |
| `fig2_deep_analytics.png` | Decade breakdown, monthly seasonality, volatility boxplots, violin plots, RSI distributions, stats table |
| `fig3_equity_curves.png` | Portfolio equity curves + drawdown comparison |
| `fig4_profit_dashboard.png` | Final values, CAGR bars, Sharpe vs drawdown scatter, monthly heatmap, rolling Sharpe, profit table |
| `fig5_price_behaviour.png` | Price + MA overlay, regime duration histogram, RSI timeline, annual returns by regime |
| `fig6_metrics_table.png` | Full 11-metric comparison table + radar chart |

---

##  Requirements

```
numpy>=1.24
pandas>=1.5
scipy>=1.10
matplotlib>=3.7
```

---

##  License

MIT
