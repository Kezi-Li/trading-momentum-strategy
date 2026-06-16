# Momentum Trading Backtest

This project is organized around a reusable `momentum_strategy` package and two
small scripts:

- `backtest_momentum_strategy.py`: runs tuning, walk-forward diagnostics, final
  backtest, plots, and CSV exports.
- `live_trading_signals.py`: creates live trading order suggestions from the
  same strategy logic.
- `strategy_settings.py`: edit dates, universe, risk settings, and tuning mode.

## Run

Install packages:

```bash
pip install -r requirements.txt
```

Run the backtest:

```bash
python backtest_momentum_strategy.py
```

Backtest tuning saves diagnostics and final-test outputs, but it does not update
`outputs/selected_parameters.csv`.

Tune the parameter file used for actual live trading from the latest live
training window. This also saves a live tuning return plot against the
benchmark and comparison benchmarks such as SPY, plus the selected strategy's
live tuning trades:

```bash
python tune_live_parameters.py
```

Plot walk-forward validation returns by fold:

```bash
python plot_walk_forward_folds.py
```

Run live signal generation:

```bash
python live_trading_signals.py
```

Preview or submit live orders through IBKR:

```bash
python ibkr_submit_orders.py preview
python ibkr_submit_orders.py connect-preview
python ibkr_submit_orders.py what-if
python ibkr_submit_orders.py submit --confirm-submit
```

For IBKR, run TWS or IB Gateway first and enable API access. The default script
port is `7497`, which is commonly used for paper TWS. Use `--port 7496` only if
you intentionally want to connect to a live TWS port.

Record real trades and cash movements:

```bash
python record_live_trade.py deposit 5000
python record_live_trade.py buy AAPL 10 190.50
python record_live_trade.py sell AAPL 5 205.25
python record_live_trade.py summary
```

The summary prints suggested `SELL STP` levels for current holdings. Use
`--download-prices` after the close to refresh last prices and tracked highest
closes before reviewing stop orders:

```bash
python record_live_trade.py summary --download-prices
```

`CONFIG.COOLDOWN_DAYS` controls how many trading sessions a ticker must wait
after a SELL before the strategy can buy it again. Live signals use
`live_trading/trade_ledger.csv` to apply the same cooldown to real orders.
`CONFIG.AUTO_FILL_COOLDOWN_SLOTS` controls whether the strategy may use lower
ranked stocks to fill slots blocked by cooldown.
When `CONFIG.USE_ATR_STOPS` is enabled, stop-loss and trailing-stop prices use
ATR-based stop calculations. New live buys can record the entry ATR with:

```bash
python record_live_trade.py buy AAPL 10 190.50 --entry-atr 4.25
```

Before the first live run, record your actual starting cash once:

```bash
python record_live_trade.py deposit YOUR_CASH_AMOUNT
```

Run tests:

```bash
python -m unittest discover -s tests
```

## Project Layout

- `strategy_settings.py`: user-editable settings shared by backtest and live runs.
- `live_trading/current_holdings.csv`: account holdings input for live trading.
- `record_live_trade.py`: updates live holdings, cash, trade ledger, and P&L.
- `ibkr_submit_orders.py`: previews or submits generated live orders to IBKR.
- `momentum_strategy/config.py`: strategy settings and tunable parameters.
- `momentum_strategy/data.py`: Yahoo Finance data download.
- `momentum_strategy/indicators.py`: RSI, ATR, moving averages, returns, volume.
- `momentum_strategy/signals.py`: ranking, exposure, rebalance, stop logic.
- `momentum_strategy/backtest.py`: portfolio simulation engine.
- `momentum_strategy/performance.py`: strategy and benchmark metrics.
- `momentum_strategy/tuning.py`: walk-forward tuning and diagnostics.
- `momentum_strategy/live.py`: live holdings, rankings, and order generation.
- `momentum_strategy/runner.py`: end-to-end backtest workflow.

Generated CSV and PNG files are written to `outputs/`. Live account input/state
is stored in `live_trading/`.

Live trading state files:

- `live_trading/current_holdings.csv`: current positions used by live signals.
- `live_trading/account_state.csv`: tracked cash, deposits, withdrawals, and realized P&L.
- `live_trading/trade_ledger.csv`: every buy, sell, deposit, and withdrawal.
- `live_trading/account_summary.csv`: latest account-level P&L summary.

IBKR safety workflow:

1. Run `python live_trading_signals.py` to create `outputs/live_orders.csv`.
2. Run `python ibkr_submit_orders.py preview` to inspect local order instructions.
3. Run `python ibkr_submit_orders.py connect-preview` to check IBKR cash.
4. Run `python ibkr_submit_orders.py what-if` for IBKR what-if order checks.
5. Only when ready, run `python ibkr_submit_orders.py submit --confirm-submit`.
