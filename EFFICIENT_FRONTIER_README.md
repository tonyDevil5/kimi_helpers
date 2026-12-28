# Fixed-income efficient frontier monitor

Run from the workspace root with Bloomberg Desktop API available on local port 8194.

```powershell
.venv/Scripts/python.exe kimi_helpers/efficient_frontier_monitor.py
```

The output directory contains the interactive HTML report, instrument snapshot, daily mark-to-market moves in percentage points (`common_daily_moves_pct.csv`), and frontier points with portfolio weights as fractions. Bloomberg data refresh when the script runs. The JPM workbook refreshes separately.

Use `--offline` for local history, `--agency G2` to switch from FN 6.0, or `--as-of YYYY-MM-DD` to run a dated snapshot. The latest JPM marks come from the first worksheet of `mbs_data/mbs_rv.xlsx`. Use `--jpm-workbook` to point to an updated copy.

## Market history import

Use `--offline --market-csv path/to/history.csv` when Bloomberg is unavailable. Use a wide CSV with `date` as the first column, one row per date, and headers as listed below. Enter yield and funding columns in percentage points, such as 4.20, and dealer swap spread columns in basis points, such as -36. The monitor combines the import with the existing UST history and its own last successful Bloomberg refresh. Imported quotes take precedence over local caches. Live Bloomberg quotes take precedence when live mode is enabled.

| Instruments | Market columns |
|---|---|
| UST spreads | `USSFCT02 BGN Curncy`, `USSFCT05 BGN Curncy`, `USSFCT07 BGN Curncy`, `USSFCT10 BGN Curncy`. If a quoted series is unavailable, the monitor uses `USOSFR{n} Curncy` less the matched UST yield. |
| UST benchmark yields | `GT2 Govt`, `GT5 Govt`, `GT7 Govt`, `GT10 Govt`. These also supply duration estimates for UST spreads. |
| OAT spreads | `EESWE{n} Curncy` less `GTFRF{n}Y Govt`, for 2, 5, 7 and 10 years. |
| JGB, Bund and AUD | `GTJPY10Y Govt`, `GTDEM10Y Govt`, `GACGB10 Index`, with funding proxies `MUTKCALM Index`, `ESTRON Index` and `RBACOR Index`, respectively. |
| GNR 2025-188 FC CMO | `GNR 2025-188 FC Mtge` for daily `PX_LAST` in price points per $100 face, and `GNR 2025-188 FC Mtge \| YLD_YTM_MID` for historical Bloomberg mid yield in percent. The report uses the latest dated yield through its as-of date and uses daily price changes to estimate risk. Both daily series are saved to `market_history.csv`. |

The frontier uses a trailing window of 252 weekdays and requires at least 126 valid daily moves across all eligible instruments. Both consecutive weekday marks must be present. Covariance is multiplied by 252 to annualize it. A quote more than seven calendar days old is excluded. Use `--lookback-days`, `--min-days` and `--max-age-days` to change those thresholds. See the report for the carry assumptions and the limitations of mark-based returns.
