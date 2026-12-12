# APEX

APEX is a rules-based trading bot I built to test whether simple strategies hold up once you check them on data they haven't seen. It has been backtested and paper traded. It has never traded real money.

I built it with Claude Code, which helped me write and debug the Python. APEX itself doesn't use AI when it runs, and no AI makes its trading decisions.

## How the daily strategy works

1. **Momentum** looks at the last 20 days of returns.
2. **Mean reversion** looks at how far the price is from its 20-day average.
3. The two forecasts are combined, with more weight on the one that had less error in training.
4. **A market regime filter** allows trades only when the market is in a "Bull / Low Vol" state.
5. Position size targets 5% annual volatility, with leverage capped at 0.5x.

It trades a fixed list of eight ETFs: VEA, XLF, SPY, IWM, TLT, IEF, SHY and AGG. Backtests charge a cost on every position change.

## What I found

My first sweep of 36 tests seemed to show an edge in 7 of 9 funds. That turned out to be a problem with the test itself, which didn't have enough permutations to survive a correction for running so many of them.

After fixing it and testing on 2021 to 2024 data, only VEA held up. TLT reversed completely. A second test on VEA from 2025 to August 2026 was only a partial pass, because 67% of the return came from one quarter.

So I don't claim APEX has a proven edge. The full record, including what failed, is in [`research/research_log.md`](research/research_log.md).

## What's in the repo

| Folder | Contents |
|---|---|
| `apex/models`, `apex/ensemble`, `apex/regime` | The signals, how they're combined, and the regime detectors |
| `apex/research` | Backtesting and validation |
| `apex/execution` | Paper orders through Alpaca and daily reports |
| `apex/intraday`, `apex/ops` | An intraday paper engine with risk limits and recovery after crashes |
| `apex/research_lab`, `apex/quant` | Tools for testing new versions without changing the active one |
| `research` | Test plans written in advance, results and operating notes |
| `tests` | The test suite |

## Running it

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python scripts/apex_paper.py run --simulated   # rehearsal on made-up market data
python -m pytest tests -q
```

To connect an Alpaca **paper** account, copy `.env.example` to `.env` and add your own keys.

## Disclaimer

This is a student research project. It is not financial advice.
