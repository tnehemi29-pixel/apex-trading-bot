"""Phase 1 end-to-end smoke test: real data in, real regime vote out.

Not a strategy backtest — just proof the Data -> Features -> Regime pipeline
runs on real market data without errors and produces sane output.
"""

import sys

from apex.data.loader import load_ohlcv
from apex.data.providers.yfinance_provider import YFinanceProvider
from apex.features.engineering import build_normalized_features
from apex.regime.pipeline import run_regime_detection


def main(ticker: str = "SPY", start: str = "2015-01-01", end: str = "2025-01-01") -> None:
    print(f"Fetching {ticker} {start}..{end} from Yahoo Finance...")
    try:
        df, report = load_ohlcv(YFinanceProvider(), ticker, start, end)
    except Exception as exc:
        print(f"DATA FETCH FAILED: {type(exc).__name__}: {exc}")
        sys.exit(1)

    print(f"Rows: {len(df)}  |  Range: {df.index[0].date()} -> {df.index[-1].date()}")
    if report.warnings:
        print(f"Validation warnings: {report.warnings}")
    else:
        print("Validation: clean, no warnings.")

    print("\nBuilding features...")
    features = build_normalized_features(df)
    print(f"Feature matrix shape: {features.shape}")
    print(f"NaN rows at head (expected, warm-up period): {features.isna().any(axis=1).sum()} of {len(features)}")

    print("\nRunning regime detection (Markov chain + HMM + clustering vote)...")
    result = run_regime_detection(df["close"], stride=20, random_state=0)

    print("\n=== REGIME DETECTION RESULT ===")
    print(f"Consensus regime : {result.current_regime}")
    print(f"Agreement        : {result.agreement:.0%}  (votes: {result.votes})")
    print(f"HMM states chosen (BIC): {result.hmm_n_states}  |  BIC by n: { {k: round(v) for k, v in result.hmm_bic_by_n.items()} }")
    print(f"GMM states chosen (BIC): {result.gmm_n_states}  |  BIC by k: { {k: round(v) for k, v in result.gmm_bic_by_k.items()} }")
    print(f"HMM vs threshold-regime agreement: {result.hmm_vs_threshold_agreement:.1%}")

    print("\n--- Legacy (stride=1, overlapping) transition matrix ---")
    print(result.legacy_transition_matrix.round(3))

    print("\n--- Stride-sampled (stride=20, tradable) transition matrix ---")
    print(result.stride_transition_matrix.round(3))

    print("\nStride-sampled stationary distribution:")
    print(result.stride_stationary_distribution.round(3))

    print(f"\nStride-sampled entropy (bits): {result.stride_entropy:.3f}")
    print("\nStride-sampled expected duration (steps of `stride` days):")
    print(result.stride_expected_duration.round(2))

    diag_legacy = {s: round(result.legacy_transition_matrix.loc[s, s], 3) for s in result.legacy_transition_matrix.index}
    diag_stride = {s: round(result.stride_transition_matrix.loc[s, s], 3) for s in result.stride_transition_matrix.index}
    print("\n--- Legacy vs stride self-transition probability (the bias this fixes) ---")
    print(f"Legacy  diagonal: {diag_legacy}")
    print(f"Stride  diagonal: {diag_stride}")


if __name__ == "__main__":
    ticker = sys.argv[1] if len(sys.argv) > 1 else "SPY"
    main(ticker=ticker)
