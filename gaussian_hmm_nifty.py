"""
=================================================================
  Nifty 50 - Gaussian HMM Market Regime Detection
  Extended Analysis: Trading Strategies, Profit Benchmarks,
  Deep Financial Analytics on Real Dataset (1995-2023)
=================================================================
  Run:  python gaussian_hmm_nifty.py
  Outputs saved to:  outputs/
=================================================================
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from matplotlib.ticker import FuncFormatter
from scipy.stats import norm, skew, kurtosis
import warnings
warnings.filterwarnings('ignore')

# ══════════════════════════════════════════════════════
# 1. GAUSSIAN HMM (FROM SCRATCH — no hmmlearn needed)
# ══════════════════════════════════════════════════════

class GaussianHMM:
    """
    Hidden Markov Model with diagonal Gaussian emissions.
    Implements Baum-Welch (EM) training + Viterbi decoding,
    all in log-space for numerical stability.
    """
    def __init__(self, n_states=3, n_iter=120, tol=1e-5, random_state=7):
        self.n_states = n_states
        self.n_iter   = n_iter
        self.tol      = tol
        self.rng      = np.random.default_rng(random_state)

    # ── log p(x | mu_k, sigma_k) ──────────────────────
    def _log_gaussian(self, X, mu, sigma):
        T, D  = X.shape
        log_p = np.zeros((T, self.n_states))
        for k in range(self.n_states):
            diff  = X - mu[k]
            sig_k = np.maximum(sigma[k], 1e-6)
            log_p[:, k] = -0.5 * np.sum(
                np.log(2 * np.pi * sig_k**2) + (diff / sig_k)**2, axis=1)
        return log_p

    # ── forward pass ──────────────────────────────────
    def _forward(self, log_emit):
        T, K      = log_emit.shape
        log_alpha = np.full((T, K), -np.inf)
        log_alpha[0] = np.log(self.pi_ + 1e-300) + log_emit[0]
        for t in range(1, T):
            for k in range(K):
                vals = log_alpha[t-1] + np.log(self.A_[:, k] + 1e-300)
                log_alpha[t, k] = np.logaddexp.reduce(vals) + log_emit[t, k]
        return log_alpha

    # ── backward pass ─────────────────────────────────
    def _backward(self, log_emit):
        T, K     = log_emit.shape
        log_beta = np.zeros((T, K))
        for t in range(T - 2, -1, -1):
            for k in range(K):
                vals = np.log(self.A_[k] + 1e-300) + log_emit[t+1] + log_beta[t+1]
                log_beta[t, k] = np.logaddexp.reduce(vals)
        return log_beta

    # ── Baum-Welch EM ──────────────────────────────────
    def fit(self, X):
        T, D  = X.shape
        K     = self.n_states
        order = np.argsort(X[:, 0])
        chunk = T // K
        # initialise parameters by splitting sorted data
        self.mu_    = np.array([X[order[i*chunk:(i+1)*chunk]].mean(axis=0) for i in range(K)])
        self.sigma_ = np.maximum(
            np.array([X[order[i*chunk:(i+1)*chunk]].std(axis=0) for i in range(K)]), 1e-3)
        self.A_  = np.full((K, K), 0.1 / (K - 1))
        np.fill_diagonal(self.A_, 0.9)
        self.pi_ = np.ones(K) / K
        prev_ll  = -np.inf

        for iteration in range(self.n_iter):
            log_emit  = self._log_gaussian(X, self.mu_, self.sigma_)
            log_alpha = self._forward(log_emit)
            log_beta  = self._backward(log_emit)
            log_ll    = np.logaddexp.reduce(log_alpha[-1])

            # gamma: P(z_t=k | X)
            log_gamma  = log_alpha + log_beta
            log_gamma -= np.logaddexp.reduce(log_gamma, axis=1, keepdims=True)
            gamma      = np.exp(log_gamma)

            # xi: P(z_t=k, z_{t+1}=j | X)
            xi = np.zeros((T - 1, K, K))
            for t in range(T - 1):
                for k in range(K):
                    for j in range(K):
                        xi[t, k, j] = (log_alpha[t, k]
                                       + np.log(self.A_[k, j] + 1e-300)
                                       + log_emit[t+1, j]
                                       + log_beta[t+1, j])
                xi[t] -= np.logaddexp.reduce(xi[t].ravel())
            xi = np.exp(xi)

            # M-step
            self.pi_ = gamma[0] / gamma[0].sum()
            for k in range(K):
                denom           = gamma[:, k].sum() + 1e-300
                self.A_[k]      = xi[:, k, :].sum(axis=0) / (xi[:, k, :].sum() + 1e-300)
                self.mu_[k]     = (gamma[:, k, np.newaxis] * X).sum(axis=0) / denom
                diff            = X - self.mu_[k]
                self.sigma_[k]  = np.maximum(
                    np.sqrt((gamma[:, k, np.newaxis] * diff**2).sum(axis=0) / denom), 1e-4)

            delta = log_ll - prev_ll
            if abs(delta) < self.tol:
                print(f"    Converged at iteration {iteration}  (delta={delta:.2e})")
                break
            prev_ll = log_ll

        self.log_likelihood_ = log_ll
        return self

    # ── Viterbi decoding ───────────────────────────────
    def predict(self, X):
        T, D     = X.shape
        K        = self.n_states
        log_emit = self._log_gaussian(X, self.mu_, self.sigma_)
        vit      = np.full((T, K), -np.inf)
        psi      = np.zeros((T, K), dtype=int)
        vit[0]   = np.log(self.pi_ + 1e-300) + log_emit[0]
        for t in range(1, T):
            for k in range(K):
                trans    = vit[t-1] + np.log(self.A_[:, k] + 1e-300)
                best     = np.argmax(trans)
                psi[t, k] = best
                vit[t, k] = trans[best] + log_emit[t, k]
        states      = np.zeros(T, dtype=int)
        states[-1]  = np.argmax(vit[-1])
        for t in range(T - 2, -1, -1):
            states[t] = psi[t+1, states[t+1]]
        return states


# ══════════════════════════════════════════════════════
# 2. DATA LOADING & FEATURE ENGINEERING
# ══════════════════════════════════════════════════════

def load_data(path):
    df = pd.read_csv(path)
    df['Date'] = pd.to_datetime(df['Date'], format='%m/%d/%Y')
    df = df.sort_values('Date').reset_index(drop=True)

    # Core returns / volatility features
    df['log_return']    = np.log(df['Price'] / df['Price'].shift(1))
    df['hl_range']      = (df['High'] - df['Low']) / df['Price']
    df['rolling_vol']   = df['log_return'].rolling(10).std()
    df['rolling_mean']  = df['log_return'].rolling(10).mean()

    # Technical indicators (analysis & strategy signals)
    df['ma20']          = df['Price'].rolling(20).mean()
    df['ma50']          = df['Price'].rolling(50).mean()
    df['ma200']         = df['Price'].rolling(200).mean()
    df['rsi']           = _compute_rsi(df['Price'], 14)
    df['upper_bb'], df['lower_bb'] = _compute_bollinger(df['Price'], 20)
    df['yearly_return'] = df['Price'].pct_change(252)
    df['drawdown']      = _compute_drawdown(df['Price'])

    return df.dropna().reset_index(drop=True)


def _compute_rsi(series, period=14):
    delta = series.diff()
    gain  = delta.clip(lower=0).rolling(period).mean()
    loss  = (-delta.clip(upper=0)).rolling(period).mean()
    rs    = gain / (loss + 1e-9)
    return 100 - 100 / (1 + rs)


def _compute_bollinger(series, period=20, n_std=2):
    ma = series.rolling(period).mean()
    sd = series.rolling(period).std()
    return ma + n_std * sd, ma - n_std * sd


def _compute_drawdown(prices):
    peak = prices.cummax()
    return (prices - peak) / peak * 100


# ══════════════════════════════════════════════════════
# 3. TRADING STRATEGIES
# ══════════════════════════════════════════════════════

INITIAL_CAPITAL = 100_000   # Rs 1,00,000


def strategy_buy_and_hold(df):
    """Baseline: buy on day 1, never sell."""
    shares = INITIAL_CAPITAL / df['Price'].iloc[0]
    equity = (shares * df['Price']).values
    daily_ret = df['log_return'].values
    return equity, daily_ret


def strategy_hmm_regime(df, states, bull_state, bear_state):
    """
    Regime-aware allocation:
      Bull   -> 100% invested
      Sideways -> 50% invested
      Bear   -> 100% cash
    """
    equity = np.zeros(len(df))
    cash, shares = INITIAL_CAPITAL, 0.0
    prices = df['Price'].values

    for i, (price, s) in enumerate(zip(prices, states)):
        if s == bull_state:
            if cash > 0:
                shares += cash / price; cash = 0.0
        elif s == bear_state:
            if shares > 0:
                cash += shares * price; shares = 0.0
        else:                                    # sideways -> 50%
            total  = cash + shares * price
            target = (total * 0.5) / price
            if target > shares:
                buy = (target - shares) * price
                if buy <= cash:
                    shares = target; cash -= buy
            else:
                cash  += (shares - target) * price; shares = target
        equity[i] = cash + shares * price

    daily_ret = np.diff(np.log(np.maximum(equity, 1e-9)))
    return equity, np.insert(daily_ret, 0, 0)


def strategy_ma_crossover(df):
    """Golden / Death cross: long when MA20 > MA50."""
    equity = np.zeros(len(df))
    cash, shares = INITIAL_CAPITAL, 0.0
    for i, (price, m20, m50) in enumerate(
            zip(df['Price'].values, df['ma20'].values, df['ma50'].values)):
        if m20 > m50:
            if cash > 0:
                shares += cash / price; cash = 0.0
        else:
            if shares > 0:
                cash += shares * price; shares = 0.0
        equity[i] = cash + shares * price

    daily_ret = np.diff(np.log(np.maximum(equity, 1e-9)))
    return equity, np.insert(daily_ret, 0, 0)


def strategy_rsi_mean_reversion(df):
    """Buy when RSI < 35 (oversold), sell when RSI > 65 (overbought)."""
    equity = np.zeros(len(df))
    cash, shares = INITIAL_CAPITAL, 0.0
    for i, (price, rsi) in enumerate(zip(df['Price'].values, df['rsi'].values)):
        if rsi < 35:
            if cash > 0:
                shares += cash / price; cash = 0.0
        elif rsi > 65:
            if shares > 0:
                cash += shares * price; shares = 0.0
        equity[i] = cash + shares * price

    daily_ret = np.diff(np.log(np.maximum(equity, 1e-9)))
    return equity, np.insert(daily_ret, 0, 0)


# ══════════════════════════════════════════════════════
# 4. PERFORMANCE METRICS
# ══════════════════════════════════════════════════════

def perf_metrics(equity, daily_ret, name, df):
    n_years   = len(df) / 252
    cagr      = ((equity[-1] / equity[0]) ** (1 / n_years) - 1) * 100
    vol       = daily_ret.std() * np.sqrt(252) * 100
    sharpe    = (daily_ret.mean() / (daily_ret.std() + 1e-9)) * np.sqrt(252)
    peak      = np.maximum.accumulate(equity)
    max_dd    = ((equity - peak) / peak * 100).min()
    calmar    = cagr / (abs(max_dd) + 1e-9)
    neg       = daily_ret[daily_ret < 0]
    sortino   = (daily_ret.mean() / (neg.std() + 1e-9)) * np.sqrt(252)
    win_rate  = (daily_ret > 0).mean() * 100
    profit    = equity[-1] - INITIAL_CAPITAL

    return {
        'Strategy'     : name,
        'Final Value'  : f"Rs{equity[-1]:,.0f}",
        'Profit'       : f"Rs{profit:,.0f}",
        'Total Return' : f"{(equity[-1]/equity[0]-1)*100:.1f}%",
        'CAGR %'       : f"{cagr:.2f}%",
        'Volatility %' : f"{vol:.2f}%",
        'Sharpe Ratio' : f"{sharpe:.3f}",
        'Sortino Ratio': f"{sortino:.3f}",
        'Max Drawdown' : f"{max_dd:.2f}%",
        'Calmar Ratio' : f"{calmar:.3f}",
        'Win Rate %'   : f"{win_rate:.1f}%",
    }


# ══════════════════════════════════════════════════════
# 5. REGIME LABELLING
# ══════════════════════════════════════════════════════

def label_regimes(model, feature_cols):
    ret_i    = feature_cols.index('log_return')
    sorted_k = sorted(range(model.n_states), key=lambda k: model.mu_[k, ret_i])
    return {sorted_k[0]: 'Bear/Crisis',
            sorted_k[1]: 'Sideways',
            sorted_k[2]: 'Bull/Rally'}


# ══════════════════════════════════════════════════════
# 6. COLOUR PALETTE & AXIS HELPER
# ══════════════════════════════════════════════════════

DARK   = '#0d1117'
CARD   = '#161b22'
BORDER = '#30363d'
TEXT   = '#c9d1d9'
MUTED  = '#8b949e'
BULL   = '#27ae60'
BEAR   = '#e74c3c'
SIDE   = '#f39c12'
BLUE   = '#58a6ff'
PURP   = '#bc8cff'

REGIME_COLORS   = [BEAR, SIDE, BULL]
STRATEGY_COLORS = {
    'HMM Strategy'   : '#58a6ff',
    'Buy & Hold'     : '#27ae60',
    'MA Crossover'   : '#f39c12',
    'RSI Mean-Revert': '#bc8cff',
}


def sa(ax, title='', xlabel='', ylabel=''):
    ax.set_facecolor(CARD)
    for sp in ax.spines.values(): sp.set_edgecolor(BORDER)
    ax.tick_params(colors=MUTED, labelsize=8)
    if title:  ax.set_title(title,   color=TEXT,  fontsize=10, pad=6, fontweight='bold')
    if xlabel: ax.set_xlabel(xlabel, color=MUTED, fontsize=8)
    if ylabel: ax.set_ylabel(ylabel, color=MUTED, fontsize=8)


def money_fmt(x, _):
    return f'Rs{x/1e5:.1f}L' if x >= 1e5 else f'Rs{x:,.0f}'


# ══════════════════════════════════════════════════════
# 7. FIGURES
# ══════════════════════════════════════════════════════

def fig1_regime_overview(df, states, labels, model, feature_cols, out):
    n      = model.n_states
    colors = REGIME_COLORS

    fig = plt.figure(figsize=(22, 18), facecolor=DARK)
    fig.suptitle('Nifty 50 - HMM Regime Detection Overview (1995-2023)',
                 color=TEXT, fontsize=16, fontweight='bold', y=0.99)
    gs = gridspec.GridSpec(3, 2, figure=fig, hspace=0.42, wspace=0.28,
                           left=0.06, right=0.96, top=0.96, bottom=0.04)

    # Price + regime shading
    ax = fig.add_subplot(gs[0, :])
    ax.semilogy(df['Date'], df['Price'], color=BLUE, lw=0.8)
    for k in range(n):
        ax.fill_between(df['Date'], df['Price'].min(), df['Price'].max(),
                        where=(states == k), alpha=0.15, color=colors[k])
    ax.legend(handles=[mpatches.Patch(color=colors[k], label=labels[k], alpha=0.9)
                        for k in range(n)],
              loc='upper left', fontsize=9, framealpha=0.3, labelcolor=TEXT)
    sa(ax, 'Nifty 50 Log-Scale Price with Detected Regimes', ylabel='Price (log scale)')

    # Log returns
    ax2 = fig.add_subplot(gs[1, :])
    for k in range(n):
        ax2.scatter(df['Date'][states == k], df['log_return'][states == k],
                    s=1.5, alpha=0.4, color=colors[k])
    ax2.axhline(0, color=MUTED, lw=0.5, ls='--')
    sa(ax2, 'Daily Log-Returns by Regime', ylabel='Log Return')

    # Transition matrix
    ax3 = fig.add_subplot(gs[2, 0])
    im  = ax3.imshow(model.A_, cmap='YlOrRd', vmin=0, vmax=1)
    lbl = [labels[k] for k in range(n)]
    ax3.set_xticks(range(n)); ax3.set_xticklabels(lbl, rotation=25, ha='right', color=TEXT, fontsize=8)
    ax3.set_yticks(range(n)); ax3.set_yticklabels(lbl, color=TEXT, fontsize=8)
    for i in range(n):
        for j in range(n):
            ax3.text(j, i, f'{model.A_[i,j]:.3f}', ha='center', va='center',
                     color='black' if model.A_[i,j] > 0.5 else 'white', fontsize=9)
    plt.colorbar(im, ax=ax3, fraction=0.046, pad=0.04)
    sa(ax3, 'Transition Probability Matrix', xlabel='To', ylabel='From')

    # Emission distributions
    ax4    = fig.add_subplot(gs[2, 1])
    ret_i  = feature_cols.index('log_return')
    x_grid = np.linspace(df['log_return'].min(), df['log_return'].max(), 400)
    ax4.hist(df['log_return'], bins=120, density=True, color=MUTED, alpha=0.2, edgecolor='none')
    for k in range(n):
        ax4.plot(x_grid, norm.pdf(x_grid, model.mu_[k, ret_i], model.sigma_[k, ret_i]),
                 color=colors[k], lw=2, label=labels[k])
        ax4.axvline(model.mu_[k, ret_i], color=colors[k], lw=0.8, ls=':')
    ax4.legend(fontsize=8, framealpha=0.3, labelcolor=TEXT)
    sa(ax4, 'Gaussian Emission Distributions', xlabel='Log Return', ylabel='Density')

    plt.savefig(out, dpi=150, bbox_inches='tight', facecolor=DARK)
    plt.close(); print(f"  Saved: {out}")


def fig2_deep_analytics(df, states, labels, out):
    colors = REGIME_COLORS
    fig = plt.figure(figsize=(22, 20), facecolor=DARK)
    fig.suptitle('Nifty 50 - Deep Regime Analytics',
                 color=TEXT, fontsize=16, fontweight='bold', y=0.99)
    gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.35,
                           left=0.06, right=0.96, top=0.96, bottom=0.04)

    df2 = df.copy()
    df2['state'] = states

    # Regime share by decade
    ax = fig.add_subplot(gs[0, :])
    df2['decade'] = (df2['Date'].dt.year // 10) * 10
    decades = sorted(df2['decade'].unique())
    x, w = np.arange(len(decades)), 0.25
    for ki, k in enumerate(range(3)):
        pcts = [(states[df2[df2['decade']==d].index] == k).mean() * 100 for d in decades]
        ax.bar(x + ki*w, pcts, w, label=labels[k], color=colors[k], edgecolor=BORDER, alpha=0.85)
    ax.set_xticks(x + w); ax.set_xticklabels([f"{d}s" for d in decades], color=TEXT, fontsize=9)
    ax.legend(fontsize=9, framealpha=0.3, labelcolor=TEXT)
    sa(ax, 'Regime Distribution by Decade (%)', ylabel='% of Trading Days')

    # Monthly seasonality
    ax2 = fig.add_subplot(gs[1, 0])
    df2['month'] = df2['Date'].dt.month
    sorted_k     = sorted(range(3), key=lambda k: labels[k])
    bull_k       = [k for k, v in labels.items() if v == 'Bull/Rally'][0]
    bear_k       = [k for k, v in labels.items() if v == 'Bear/Crisis'][0]
    x_m = np.arange(12)
    bull_pct = [(states[df2[df2['month']==m].index] == bull_k).mean()*100 for m in range(1,13)]
    bear_pct = [(states[df2[df2['month']==m].index] == bear_k).mean()*100 for m in range(1,13)]
    ax2.bar(x_m, bull_pct, label='Bull%', color=BULL, alpha=0.75, edgecolor=BORDER)
    ax2.bar(x_m, [-b for b in bear_pct], label='Bear%', color=BEAR, alpha=0.75, edgecolor=BORDER)
    ax2.set_xticks(x_m); ax2.set_xticklabels(list('JFMAMJJASOND'), color=TEXT, fontsize=9)
    ax2.axhline(0, color=MUTED, lw=0.6)
    ax2.legend(fontsize=8, framealpha=0.3, labelcolor=TEXT)
    sa(ax2, 'Monthly Seasonality', ylabel='% Days (up=Bull, down=Bear)')

    # Volatility boxplot
    ax3 = fig.add_subplot(gs[1, 1])
    bp  = ax3.boxplot([df['rolling_vol'][states==k].values*100 for k in range(3)],
                      patch_artist=True, medianprops=dict(color='white', lw=2),
                      whiskerprops=dict(color=MUTED), capprops=dict(color=MUTED),
                      flierprops=dict(marker='.', color=MUTED, markersize=2))
    for patch, c in zip(bp['boxes'], colors): patch.set_facecolor(c); patch.set_alpha(0.7)
    ax3.set_xticklabels([labels[k] for k in range(3)], color=TEXT, fontsize=8, rotation=15)
    sa(ax3, 'Rolling Volatility Distribution', ylabel='10-Day Vol %')

    # Return violin
    ax4 = fig.add_subplot(gs[1, 2])
    vp  = ax4.violinplot([df['log_return'][states==k].values*100 for k in range(3)],
                         positions=[0,1,2], showmedians=True, showextrema=False)
    for pc, c in zip(vp['bodies'], colors): pc.set_facecolor(c); pc.set_alpha(0.6)
    vp['cmedians'].set_color('white')
    ax4.set_xticks([0,1,2])
    ax4.set_xticklabels([labels[k] for k in range(3)], color=TEXT, fontsize=8, rotation=15)
    sa(ax4, 'Return Distribution (Violin)', ylabel='Daily Return %')

    # RSI histogram
    ax5 = fig.add_subplot(gs[2, 0])
    for k in range(3):
        ax5.hist(df['rsi'][states==k], bins=40, density=True,
                 color=colors[k], alpha=0.55, label=labels[k], edgecolor='none')
    ax5.axvline(30, color=BEAR, lw=1, ls='--', alpha=0.8)
    ax5.axvline(70, color=BULL, lw=1, ls='--', alpha=0.8)
    ax5.legend(fontsize=8, framealpha=0.3, labelcolor=TEXT)
    sa(ax5, 'RSI Distribution per Regime', xlabel='RSI', ylabel='Density')

    # Drawdown scatter
    ax6 = fig.add_subplot(gs[2, 1])
    for k in range(3):
        ax6.scatter(df['Date'][states==k], df['drawdown'][states==k],
                    s=1.5, alpha=0.4, color=colors[k])
    sa(ax6, 'Drawdown (%) per Regime', ylabel='Drawdown %')

    # Statistical moments table
    ax7 = fig.add_subplot(gs[2, 2])
    ax7.axis('off')
    tbl_data = []
    for k in range(3):
        r = df['log_return'][states==k].values
        tbl_data.append([labels[k], f"{r.mean()*100:.3f}%", f"{r.std()*100:.3f}%",
                         f"{skew(r):.2f}", f"{kurtosis(r):.2f}", f"{np.percentile(r,5)*100:.3f}%"])
    tbl = ax7.table(cellText=tbl_data,
                    colLabels=['Regime','Mean Ret','Std','Skew','Kurt','VaR 95%'],
                    cellLoc='center', loc='center', bbox=[0,0,1,1])
    tbl.auto_set_font_size(False); tbl.set_fontsize(9)
    for (r,c), cell in tbl.get_celld().items():
        cell.set_facecolor(CARD if r==0 else DARK); cell.set_edgecolor(BORDER)
        cell.set_text_props(color=TEXT)
        if r > 0 and c == 0:
            cell.set_facecolor(colors[r-1]); cell.set_text_props(color='white', fontweight='bold')
    sa(ax7, 'Statistical Moments per Regime')

    plt.savefig(out, dpi=150, bbox_inches='tight', facecolor=DARK)
    plt.close(); print(f"  Saved: {out}")


def fig3_equity_curves(df, strategies, out):
    fig, axes = plt.subplots(2, 1, figsize=(22, 14), facecolor=DARK)
    fig.suptitle('Trading Strategy Equity Curves - Rs1,00,000 Initial Capital',
                 color=TEXT, fontsize=16, fontweight='bold')

    for name, (eq, _) in strategies.items():
        axes[0].plot(df['Date'], eq, lw=1.5, label=name, color=STRATEGY_COLORS[name])
    axes[0].yaxis.set_major_formatter(FuncFormatter(money_fmt))
    axes[0].legend(fontsize=10, framealpha=0.3, labelcolor=TEXT)
    sa(axes[0], 'Portfolio Value Over Time', ylabel='Portfolio Value')

    for name, (eq, _) in strategies.items():
        peak = np.maximum.accumulate(eq)
        dd   = (eq - peak) / peak * 100
        axes[1].fill_between(df['Date'], dd, 0, alpha=0.3, color=STRATEGY_COLORS[name], label=name)
        axes[1].plot(df['Date'], dd, lw=0.7, color=STRATEGY_COLORS[name])
    axes[1].legend(fontsize=10, framealpha=0.3, labelcolor=TEXT)
    sa(axes[1], 'Strategy Drawdown (%)', ylabel='Drawdown %')

    plt.tight_layout(rect=[0,0,1,0.97])
    plt.savefig(out, dpi=150, bbox_inches='tight', facecolor=DARK)
    plt.close(); print(f"  Saved: {out}")


def fig4_profit_dashboard(df, strategies, metrics_list, out):
    fig = plt.figure(figsize=(22, 22), facecolor=DARK)
    fig.suptitle('Profit & Performance Benchmark Dashboard',
                 color=TEXT, fontsize=16, fontweight='bold', y=0.99)
    gs = gridspec.GridSpec(3, 2, figure=fig, hspace=0.50, wspace=0.30,
                           left=0.06, right=0.96, top=0.96, bottom=0.04)

    names  = list(strategies.keys())
    colors = [STRATEGY_COLORS[n] for n in names]

    # Final value bars
    ax1   = fig.add_subplot(gs[0, 0])
    finals = [strategies[n][0][-1] for n in names]
    bars  = ax1.bar(names, finals, color=colors, edgecolor=BORDER)
    for bar, val in zip(bars, finals):
        ax1.text(bar.get_x()+bar.get_width()/2, bar.get_height()+5000,
                 f'Rs{val/1e5:.2f}L', ha='center', color=TEXT, fontsize=9, fontweight='bold')
    ax1.axhline(INITIAL_CAPITAL, color=MUTED, lw=1, ls='--', label='Initial Rs1L')
    ax1.yaxis.set_major_formatter(FuncFormatter(money_fmt))
    ax1.legend(fontsize=8, framealpha=0.3, labelcolor=TEXT)
    ax1.tick_params(axis='x', labelrotation=15)
    sa(ax1, 'Final Portfolio Value (Rs1L invested)', ylabel='Final Value')

    # CAGR bars
    ax2   = fig.add_subplot(gs[0, 1])
    cagrs = [float(m['CAGR %'].replace('%','')) for m in metrics_list]
    bars2 = ax2.bar(names, cagrs, color=colors, edgecolor=BORDER)
    for bar, v in zip(bars2, cagrs):
        ax2.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.1,
                 f'{v:.2f}%', ha='center', color=TEXT, fontsize=9, fontweight='bold')
    ax2.tick_params(axis='x', labelrotation=15)
    sa(ax2, 'CAGR Comparison (%)', ylabel='CAGR %')

    # Sharpe vs Max DD scatter
    ax3     = fig.add_subplot(gs[1, 0])
    sharpes = [float(m['Sharpe Ratio']) for m in metrics_list]
    max_dds = [abs(float(m['Max Drawdown'].replace('%',''))) for m in metrics_list]
    ax3.scatter(max_dds, sharpes, s=200, c=colors, edgecolors='white', lw=1.5, zorder=5)
    for i, name in enumerate(names):
        ax3.annotate(name, (max_dds[i], sharpes[i]),
                     textcoords='offset points', xytext=(8,5), color=TEXT, fontsize=8)
    ax3.axhline(1.0, color=MUTED, lw=0.8, ls='--', alpha=0.6)
    sa(ax3, 'Risk-Return: Sharpe vs Max Drawdown',
       xlabel='Max Drawdown % (lower=better)', ylabel='Sharpe Ratio (higher=better)')

    # HMM monthly heatmap
    ax4      = fig.add_subplot(gs[1, 1])
    df2      = df.copy()
    df2['hmm_equity'] = strategies['HMM Strategy'][0]
    df2['hmm_ret']    = df2['hmm_equity'].pct_change()
    df2['year']       = df2['Date'].dt.year
    df2['month']      = df2['Date'].dt.month
    pivot   = df2.groupby(['year','month'])['hmm_ret'].sum().unstack(fill_value=0) * 100
    recent  = pivot.tail(15)
    im = ax4.imshow(recent.values, cmap='RdYlGn', aspect='auto', vmin=-10, vmax=10)
    ax4.set_yticks(range(len(recent.index)))
    ax4.set_yticklabels(recent.index, color=TEXT, fontsize=7)
    ax4.set_xticks(range(recent.values.shape[1]))
    ax4.set_xticklabels(list('JFMAMJJASOND')[:recent.values.shape[1]], color=TEXT, fontsize=8)
    for i in range(len(recent.index)):
        for j in range(recent.values.shape[1]):
            v = recent.values[i, j]
            ax4.text(j, i, f'{v:.1f}', ha='center', va='center',
                     color='black' if abs(v)<6 else 'white', fontsize=6)
    plt.colorbar(im, ax=ax4, fraction=0.046, pad=0.04)
    sa(ax4, 'HMM Strategy: Monthly Returns Heatmap (%)')

    # Rolling 1-Year Sharpe
    ax5 = fig.add_subplot(gs[2, 0])
    for name, (eq, dr) in strategies.items():
        roll_sharpe = pd.Series(dr).rolling(252).apply(
            lambda x: x.mean()/(x.std()+1e-9)*np.sqrt(252), raw=True)
        ax5.plot(df['Date'], roll_sharpe, lw=1, label=name,
                 color=STRATEGY_COLORS[name], alpha=0.85)
    ax5.axhline(0, color=MUTED, lw=0.5, ls='--')
    ax5.axhline(1, color=MUTED, lw=0.5, ls=':')
    ax5.legend(fontsize=8, framealpha=0.3, labelcolor=TEXT)
    sa(ax5, '1-Year Rolling Sharpe Ratio', ylabel='Sharpe')

    # Profit simulation table
    ax6 = fig.add_subplot(gs[2, 1])
    ax6.axis('off')
    investments = [10_000, 50_000, 1_00_000, 5_00_000, 10_00_000]
    inv_labels  = ['Rs10K','Rs50K','Rs1L','Rs5L','Rs10L']
    tbl_data    = []
    for name in names:
        ratio = strategies[name][0][-1] / strategies[name][0][0]
        row   = [name]
        for inv in investments:
            final  = inv * ratio
            profit = final - inv
            row.append(f'Rs{final/1000:.0f}K\n(+{profit/1000:.0f}K)')
        tbl_data.append(row)
    tbl = ax6.table(cellText=tbl_data, colLabels=['Strategy']+inv_labels,
                    cellLoc='center', loc='center', bbox=[0,0,1,1])
    tbl.auto_set_font_size(False); tbl.set_fontsize(8)
    for (r,c), cell in tbl.get_celld().items():
        cell.set_facecolor(CARD if r==0 else DARK); cell.set_edgecolor(BORDER)
        cell.set_text_props(color=TEXT)
        if r > 0 and c == 0:
            cell.set_facecolor(colors[r-1]); cell.set_text_props(color='white', fontweight='bold')
    sa(ax6, 'Profit Simulation: Investment x Strategy (28-Year Period)')

    plt.savefig(out, dpi=150, bbox_inches='tight', facecolor=DARK)
    plt.close(); print(f"  Saved: {out}")


def fig5_regime_price_behaviour(df, states, labels, out):
    colors = REGIME_COLORS
    fig = plt.figure(figsize=(22, 16), facecolor=DARK)
    fig.suptitle('Nifty 50 - Regime-Specific Price & Indicator Behaviour',
                 color=TEXT, fontsize=16, fontweight='bold', y=0.99)
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.42, wspace=0.32,
                           left=0.06, right=0.96, top=0.96, bottom=0.04)

    # Price + MAs
    ax1 = fig.add_subplot(gs[0, :2])
    ax1.semilogy(df['Date'], df['Price'],  color=BLUE, lw=0.8, alpha=0.9, label='Price')
    ax1.semilogy(df['Date'], df['ma200'],  color=PURP, lw=1.2, alpha=0.8, label='MA200')
    ax1.semilogy(df['Date'], df['ma50'],   color=SIDE, lw=1.0, alpha=0.6, label='MA50')
    for k in range(3):
        ax1.fill_between(df['Date'], df['Price'].min(), df['Price'].max(),
                         where=(states==k), alpha=0.10, color=colors[k])
    ax1.legend(fontsize=8, framealpha=0.3, labelcolor=TEXT)
    sa(ax1, 'Price + Moving Averages with Regime Shading', ylabel='Price (log)')

    # Duration histogram
    ax2 = fig.add_subplot(gs[0, 2])
    durations = {k: [] for k in range(3)}
    count, cur = 1, states[0]
    for s in states[1:]:
        if s == cur: count += 1
        else: durations[cur].append(count); cur, count = s, 1
    durations[cur].append(count)
    for k in range(3):
        if durations[k]:
            ax2.hist(durations[k], bins=30, density=True, color=colors[k],
                     alpha=0.6, label=f'{labels[k]} (avg={np.mean(durations[k]):.1f}d)',
                     edgecolor='none')
    ax2.legend(fontsize=8, framealpha=0.3, labelcolor=TEXT)
    sa(ax2, 'Regime Duration Distribution', xlabel='Days', ylabel='Density')

    # RSI timeline
    ax3 = fig.add_subplot(gs[1, :2])
    for k in range(3):
        ax3.scatter(df['Date'][states==k], df['rsi'][states==k],
                    s=1.5, alpha=0.4, color=colors[k])
    ax3.axhline(70, color=BULL, lw=0.8, ls='--', alpha=0.8)
    ax3.axhline(30, color=BEAR, lw=0.8, ls='--', alpha=0.8)
    sa(ax3, 'RSI Over Time Coloured by Regime', ylabel='RSI')

    # Annual return per regime
    ax4   = fig.add_subplot(gs[1, 2])
    df2   = df.copy(); df2['year'] = df2['Date'].dt.year; df2['state'] = states
    years = sorted(df2['year'].unique())
    x_y, w = np.arange(len(years)), 0.28
    for ki, k in enumerate(range(3)):
        vals = [df2[(df2['year']==y)&(df2['state']==k)]['log_return'].mean()*252*100
                if ((df2['year']==y)&(df2['state']==k)).any() else 0 for y in years]
        ax4.bar(x_y + ki*w, vals, w, color=colors[k], alpha=0.8, edgecolor=BORDER, label=labels[k])
    ax4.set_xticks(x_y+w); ax4.set_xticklabels(years, rotation=90, color=TEXT, fontsize=6)
    ax4.axhline(0, color=MUTED, lw=0.5)
    ax4.legend(fontsize=8, framealpha=0.3, labelcolor=TEXT)
    sa(ax4, 'Annualised Return per Regime per Year', ylabel='Ann. Return %')

    plt.savefig(out, dpi=150, bbox_inches='tight', facecolor=DARK)
    plt.close(); print(f"  Saved: {out}")


def fig6_metrics_table(metrics_list, strategies, out):
    fig, axes = plt.subplots(1, 2, figsize=(24, 8), facecolor=DARK)
    fig.suptitle('Complete Strategy Performance Metrics - Real Dataset Benchmark',
                 color=TEXT, fontsize=15, fontweight='bold')

    # Metrics table
    ax = axes[0]; ax.axis('off')
    keys     = list(metrics_list[0].keys())
    tbl_data = [[m[k] for k in keys] for m in metrics_list]
    s_colors = list(STRATEGY_COLORS.values())
    tbl = ax.table(cellText=tbl_data, colLabels=keys,
                   rowLabels=[m['Strategy'] for m in metrics_list],
                   cellLoc='center', loc='center', bbox=[0,0,1,1])
    tbl.auto_set_font_size(False); tbl.set_fontsize(7)
    for (r,c), cell in tbl.get_celld().items():
        cell.set_facecolor(CARD if r==0 else DARK); cell.set_edgecolor(BORDER)
        cell.set_text_props(color=TEXT)
        if r > 0 and c == -1:
            cell.set_facecolor(s_colors[r-1]); cell.set_text_props(color='white', fontweight='bold')
    ax.set_title('Strategy Performance Metrics', color=TEXT, fontsize=11, fontweight='bold', pad=10)

    # Radar chart
    cats   = ['CAGR','Sharpe','Sortino','Win Rate','Calmar']
    angles = np.linspace(0, 2*np.pi, len(cats), endpoint=False).tolist() + [0]

    def norm_list(vals):
        mn, mx = min(vals), max(vals)
        return [(v-mn)/(mx-mn+1e-9) for v in vals]

    raw = {
        'CAGR'    : [float(m['CAGR %'].replace('%',''))     for m in metrics_list],
        'Sharpe'  : [float(m['Sharpe Ratio'])               for m in metrics_list],
        'Sortino' : [float(m['Sortino Ratio'])              for m in metrics_list],
        'Win Rate': [float(m['Win Rate %'].replace('%',''))  for m in metrics_list],
        'Calmar'  : [float(m['Calmar Ratio'])               for m in metrics_list],
    }
    normed = {k: norm_list(raw[k]) for k in cats}

    ax2 = fig.add_subplot(1, 2, 2, polar=True)
    ax2.set_facecolor(CARD)
    for i, name in enumerate(strategies.keys()):
        vals = [normed[c][i] for c in cats] + [normed[cats[0]][i]]
        ax2.plot(angles, vals, lw=2, color=STRATEGY_COLORS[name], label=name)
        ax2.fill(angles, vals, alpha=0.12, color=STRATEGY_COLORS[name])
    ax2.set_xticks(angles[:-1]); ax2.set_xticklabels(cats, color=TEXT, fontsize=10)
    ax2.set_yticklabels([]); ax2.grid(color=BORDER, lw=0.5)
    ax2.spines['polar'].set_edgecolor(BORDER)
    ax2.legend(loc='upper right', bbox_to_anchor=(1.35, 1.1),
               fontsize=9, framealpha=0.3, labelcolor=TEXT)
    ax2.set_title('Strategy Radar Chart (Normalised)', color=TEXT,
                  fontsize=11, fontweight='bold', pad=20)

    plt.tight_layout(rect=[0,0,1,0.95])
    plt.savefig(out, dpi=150, bbox_inches='tight', facecolor=DARK)
    plt.close(); print(f"  Saved: {out}")


# ══════════════════════════════════════════════════════
# 8. MAIN
# ══════════════════════════════════════════════════════

if __name__ == '__main__':
    import os
    DATA_PATH = os.path.join('data', 'Nifty_50_Historical_Data.csv')
    OUT_DIR   = 'outputs'
    os.makedirs(OUT_DIR, exist_ok=True)

    print("=" * 65)
    print("  Nifty 50 - Gaussian HMM Extended Analysis + Profit Benchmark")
    print("=" * 65)

    # 1. Load data
    print("\n[1] Loading & engineering features ...")
    df = load_data(DATA_PATH)
    print(f"    {len(df)} trading days | {df['Date'].iloc[0].date()} to {df['Date'].iloc[-1].date()}")

    # 2. Build feature matrix & normalise
    feature_cols = ['log_return', 'hl_range', 'rolling_vol', 'rolling_mean']
    X     = df[feature_cols].values
    X_mu  = X.mean(axis=0); X_sd = X.std(axis=0) + 1e-9
    X_norm = (X - X_mu) / X_sd

    # 3. Train HMM
    print("\n[2] Training Gaussian HMM (K=3 states, Baum-Welch EM) ...")
    model  = GaussianHMM(n_states=3, n_iter=120, tol=1e-5, random_state=7)
    model.fit(X_norm)
    states = model.predict(X_norm)
    labels = label_regimes(model, feature_cols)
    print(f"    Log-likelihood : {model.log_likelihood_:.4f}")
    for k, lbl in labels.items():
        print(f"    State {k} -> {lbl}")

    sorted_k   = sorted(range(3), key=lambda k: model.mu_[k, feature_cols.index('log_return')])
    bear_state, bull_state = sorted_k[0], sorted_k[2]

    # 4. Trading strategies
    print("\n[3] Running 4 trading strategies ...")
    strategies = {
        'HMM Strategy'   : strategy_hmm_regime(df, states, bull_state, bear_state),
        'Buy & Hold'     : strategy_buy_and_hold(df),
        'MA Crossover'   : strategy_ma_crossover(df),
        'RSI Mean-Revert': strategy_rsi_mean_reversion(df),
    }

    # 5. Performance metrics
    print("\n[4] Computing performance metrics ...")
    metrics_list = [perf_metrics(eq, dr, name, df) for name, (eq, dr) in strategies.items()]

    print(f"\n  {'Strategy':<22} {'CAGR':>8} {'Sharpe':>8} {'MaxDD':>10} {'Final Value':>16}")
    print("  " + "-"*66)
    for m in metrics_list:
        print(f"  {m['Strategy']:<22} {m['CAGR %']:>8} {m['Sharpe Ratio']:>8} "
              f"{m['Max Drawdown']:>10} {m['Final Value']:>16}")

    # 6. Profit simulation printout
    print("\n[5] Profit Simulation (Rs1,00,000 invested across 28 years):")
    investments = [10_000, 50_000, 1_00_000, 5_00_000, 10_00_000]
    print(f"\n  {'Investment':<14}", end='')
    for n in strategies: print(f"  {n:<22}", end='')
    print("\n  " + "-" * 106)
    for inv in investments:
        print(f"  Rs{inv:<12,}", end='')
        for name, (eq, _) in strategies.items():
            ratio  = eq[-1] / eq[0]
            final  = inv * ratio
            profit = final - inv
            print(f"  Rs{final/1000:>6.0f}K (+{profit/1000:.0f}K)        ", end='')
        print()

    # 7. Save labelled CSV
    df_out = df.copy()
    df_out['state']      = states
    df_out['regime']     = [labels[s] for s in states]
    df_out['hmm_equity'] = strategies['HMM Strategy'][0]
    df_out['bh_equity']  = strategies['Buy & Hold'][0]
    df_out['ma_equity']  = strategies['MA Crossover'][0]
    df_out['rsi_equity'] = strategies['RSI Mean-Revert'][0]
    df_out.to_csv(f'{OUT_DIR}/nifty_full_analysis.csv', index=False)
    print(f"\n  Saved: {OUT_DIR}/nifty_full_analysis.csv")

    # 8. Generate all figures
    print("\n[6] Generating 6 analysis figures ...")
    fig1_regime_overview       (df, states, labels, model, feature_cols, f'{OUT_DIR}/fig1_regime_overview.png')
    fig2_deep_analytics        (df, states, labels,                       f'{OUT_DIR}/fig2_deep_analytics.png')
    fig3_equity_curves         (df, strategies,                           f'{OUT_DIR}/fig3_equity_curves.png')
    fig4_profit_dashboard      (df, strategies, metrics_list,             f'{OUT_DIR}/fig4_profit_dashboard.png')
    fig5_regime_price_behaviour(df, states, labels,                       f'{OUT_DIR}/fig5_price_behaviour.png')
    fig6_metrics_table         (metrics_list, strategies,                 f'{OUT_DIR}/fig6_metrics_table.png')

    print("\nAll done! Check the outputs/ folder.")
