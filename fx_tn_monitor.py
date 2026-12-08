r"""
FX Tom-Next (T/N) Forward Points Comparison
============================================
Interactive comparison of tom-next forward points vs USD across six
currencies: HKD, CNH, JPY, EUR, GBP, SGD. Built from Bloomberg spot rates
and T/N forward points; follows fx_forward_monitor.py conventions and reuses
its helpers (tables with DoD-in-parentheses cells, dropdown history charts
with rolling 250d bands, CSV cache with delta fetch).

Data (probed live on Bloomberg; all confirmed working):
    Spot:      USDHKD / USDCNH / USDJPY / EURUSD / GBPUSD / USDSGD Curncy
               (EUR and GBP quoted cable per market convention)
    T/N points: {CCY}TN BGN Curncy, CCY = HKD / CNH / JPY / EUR / GBP / SGD
    Pip scale: 0.0001 for HKD / CNH / EUR / GBP / SGD, 0.01 for JPY.

Carry convention: same fwd-buyer roll-down as the pair monitors,
annualized from the 1-day TN roll: carry = -points * pip_scale / spot * 365.

Roll-span normalization (calendar-based): every observation is divided by
its actual roll span in calendar days - tom value date = next good
business day after the quote date, spot value date = next good business
day after tom, on the pair's JOINT holiday calendar (US+HK, US+CN+HK,
US+JP, US+TARGET, US+UK, US+SG). Weekend rolls get span 3 automatically;
holiday-spanning rolls get 4+.

History is cached in fx_tn_output/history/fx_tn_history.csv; reruns only
fetch the delta (7-day overlap).

Report content:
    - Summary table: one row per pair: spot, TN points (pips, with DoD),
      annualized carry, vol 20d, 250d min/median/max, pctile, z250d.
    - Overlay chart: all six TN series z-scored (250d) for comparison.
    - History dropdown per pair: TN points with rolling 250d mean
      +/-1/2 sigma bands and latest sigma/band levels in the legend.

Run:
    python fx_tn_monitor.py

Output:
    ./fx_tn_output/FX_TN_Comparison_<latest data date>.html
"""

from __future__ import annotations

import html
import os
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.offline import get_plotlyjs

from fx_forward_monitor import (
    HIST_DAYS, MIN_OBS, Z_WINDOW,
    _CSS, _JS, _ReportBuilder,
    _apply_layout, _atomic_csv, _dod, _fmt, _is_biz_day, _joint_calendar,
    _pct_rank, _vol20d,
    _with_dod, _z_color, _zscore, fig_history,
)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
OUTPUT_DIR = Path(__file__).parent / "fx_tn_output"
CACHE_CSV = OUTPUT_DIR / "history" / "fx_tn_history.csv"

REPORT_TITLE = "FX Tom-Next Forward Points Comparison"

# pair label, spot ticker, TN points ticker, pip scale
PAIRS: Dict[str, Dict[str, object]] = {
    "USD/HKD": dict(spot="USDHKD Curncy", tn="HKDTN BGN Curncy", pip=1e-4),
    "USD/CNH": dict(spot="USDCNH Curncy", tn="CNHTN BGN Curncy", pip=1e-4),
    "USD/JPY": dict(spot="USDJPY Curncy", tn="JPYTN BGN Curncy", pip=1e-2),
    "EUR/USD": dict(spot="EURUSD Curncy", tn="EURTN BGN Curncy", pip=1e-4),
    "GBP/USD": dict(spot="GBPUSD Curncy", tn="GBPTN BGN Curncy", pip=1e-4),
    "USD/SGD": dict(spot="USDSGD Curncy", tn="SGDTN BGN Curncy", pip=1e-4),
}
PAIR_LABELS = list(PAIRS)
ALL_TICKERS = [t for p in PAIRS.values() for t in (p["spot"], p["tn"])]

PAIR_COLORS = {
    "USD/HKD": "#2563eb", "USD/CNH": "#dc2626", "USD/JPY": "#0891b2",
    "EUR/USD": "#d97706", "GBP/USD": "#7c3aed", "USD/SGD": "#059669",
}

# Joint holiday-calendar legs per pair (same machinery as fx_forward_monitor:
# QuantLib joint calendar + explicit future-holiday backstops there).
CAL_CODES: Dict[str, tuple] = {
    "USD/HKD": ("US", "HK"),
    "USD/CNH": ("US", "CN", "HK"),
    "USD/JPY": ("US", "JP"),
    "EUR/USD": ("US", "TARGET"),
    "GBP/USD": ("US", "UK"),
    "USD/SGD": ("US", "SG"),
}


# ---------------------------------------------------------------------------
# Bloomberg fetch + cache
# ---------------------------------------------------------------------------
def _to_wide(frame) -> pd.DataFrame:
    if not isinstance(frame, pd.DataFrame):
        frame = frame.to_pandas()
    if {"ticker", "date", "value"}.issubset(frame.columns):
        frame = frame.pivot(index="date", columns="ticker", values="value")
    elif isinstance(frame.columns, pd.MultiIndex):
        frame.columns = frame.columns.get_level_values(0)
    frame.index = pd.to_datetime(frame.index)
    frame = frame.reindex(columns=ALL_TICKERS)
    return frame.apply(pd.to_numeric, errors="coerce").sort_index()


def _fetch_bdh(start: str, end: str) -> pd.DataFrame:
    from xbbg import blp
    print(f"Bloomberg history request: {start} to {end} ({len(ALL_TICKERS)} tickers)", flush=True)
    frame = blp.bdh(tickers=ALL_TICKERS, flds=["PX_LAST"], start_date=start, end_date=end)
    frame = _to_wide(frame)
    if frame.dropna(how="all").empty:
        raise RuntimeError("Bloomberg returned no history; local cache was not modified.")
    return frame


def load_history(offline: bool = False) -> pd.DataFrame:
    CACHE_CSV.parent.mkdir(parents=True, exist_ok=True)
    cached = pd.DataFrame()
    if CACHE_CSV.exists():
        cached = pd.read_csv(CACHE_CSV, parse_dates=["date"]).set_index("date").sort_index()
        cached = cached.reindex(columns=ALL_TICKERS)

    if not offline:
        today = pd.Timestamp.today().normalize()
        cold_start = (today - pd.Timedelta(days=HIST_DAYS)).date().isoformat()
        if cached.empty or cached.index.min() > pd.Timestamp(cold_start) + pd.Timedelta(days=7):
            start = cold_start
        else:
            start = max(
                pd.Timestamp(cold_start),
                cached.index.max() - pd.Timedelta(days=7),
            ).date().isoformat()
        fresh = _fetch_bdh(start, today.date().isoformat())
        merged = fresh if cached.empty else fresh.combine_first(cached)
        merged = merged.sort_index()
        _atomic_csv(merged, CACHE_CSV)
        print(f"Cache updated: {merged.index[0].date()} to {merged.index[-1].date()} "
              f"({len(merged)} rows)", flush=True)
        return merged

    if cached.empty:
        raise RuntimeError("No local history cache; run once with Bloomberg connected.")
    return cached


# ---------------------------------------------------------------------------
# Roll-span normalization (calendar-based)
# ---------------------------------------------------------------------------
def _next_biz_day(d, joint, codes: tuple):
    """First day strictly after d that is a good business day on the joint
    calendar (including the future-holiday backstops in _is_biz_day)."""
    import QuantLib as ql
    d = joint.advance(d, ql.Period(1, ql.Days), ql.Following)
    while not _is_biz_day(d, joint, codes):
        d = joint.advance(d, ql.Period(1, ql.Days), ql.Following)
    return d


def roll_spans(dates: pd.DatetimeIndex, pair: str) -> pd.Series:
    """Calendar-day span of each observation's tom-next roll on the pair's
    joint holiday calendar: tom = next good business day after the quote
    date, spot value = next good business day after tom; span = spot - tom
    in calendar days (1 normally, 3 on weekend rolls, 4+ across holidays
    such as the 2027-10-08 Chung Yeung closure)."""
    import QuantLib as ql
    codes = CAL_CODES[pair]
    joint = _joint_calendar(codes)
    spans = pd.Series(1, index=dates, dtype=int)
    for dt in dates:
        d = ql.Date(dt.day, dt.month, dt.year)
        tom = _next_biz_day(d, joint, codes)
        spot = _next_biz_day(tom, joint, codes)
        spans[dt] = int(spot - tom)
    return spans


def normalize_tn(hist: pd.DataFrame) -> pd.DataFrame:
    """Per-day TN points: each observation is divided by its actual roll span
    (calendar days from the tom value date to the spot value date on the
    pair's joint calendar). Weekend rolls (span 3, incl. the old hardcoded
    Thursday rule) and holiday-spanning rolls (4+) are handled uniformly.
    Spot columns untouched."""
    out = hist.copy()
    for label, p in PAIRS.items():
        spans = roll_spans(out.index, label)
        out[p["tn"]] = out[p["tn"]] / spans
    return out


# ---------------------------------------------------------------------------
# Stats
# ---------------------------------------------------------------------------
def build_stats(hist: pd.DataFrame, raw_hist: pd.DataFrame) -> Dict[str, Dict[str, float]]:
    """Per-pair stats on the NORMALIZED (per-day) TN points series: latest,
    DoD, carry, vol 20d, 250d min/median/max, pctile, z. raw_latest keeps the
    unadjusted quote for display when the latest date is a Thursday."""
    stats: Dict[str, Dict[str, float]] = {}
    for label, p in PAIRS.items():
        s = hist[p["tn"]].dropna()
        raw = raw_hist[p["tn"]].dropna()
        spot = hist[p["spot"]].dropna()
        recent = s.tail(Z_WINDOW)
        stats[label] = {
            "spot": float(spot.iloc[-1]),
            "latest": float(s.iloc[-1]),
            "raw_latest": float(raw.iloc[-1]),
            "latest_span": int(roll_spans(s.index[-1:], label).iloc[0]),
            "dod": _dod(s),
            "carry_ann": float(-s.iloc[-1] * p["pip"] / float(spot.iloc[-1]) * 365.0 * 100.0),
            "vol_20d": _vol20d(s),
            "min_250d": float(recent.min()),
            "median_250d": float(recent.median()),
            "max_250d": float(recent.max()),
            "pct_rank": _pct_rank(s, Z_WINDOW),
            "z_250d": _zscore(s, Z_WINDOW),
        }
    return stats


def _summary_table_html(stats: Dict[str, Dict[str, float]]) -> str:
    cols = ["Pair", "Spot", "TN Points (pips)", "Ann. Carry (%, fwd buyer)",
            "Vol 20d (pips)", f"Min {Z_WINDOW}d", f"Median {Z_WINDOW}d",
            f"Max {Z_WINDOW}d", "Pctile Rank (%)", f"z{Z_WINDOW}d"]
    parts = ['<div class="table-wrap"><table class="data-table sortable-table"><thead><tr>']
    parts += [f"<th>{html.escape(c)}</th>" for c in cols]
    parts.append("</tr></thead><tbody>")
    for label in PAIR_LABELS:
        row = stats[label]
        sub = (f"raw {row['raw_latest']:+.2f} ÷ {int(row['latest_span'])}"
               if row["latest_span"] > 1 else None)
        values = {
            "Pair": html.escape(label),
            "Spot": html.escape(_fmt(row["spot"])),
            "TN Points (pips)": _with_dod(row["latest"], row["dod"], "{:+.2f}", ".2f",
                                          sub=sub),
            "Ann. Carry (%, fwd buyer)": html.escape(_fmt(row["carry_ann"], "{:+.2f}")),
            "Vol 20d (pips)": html.escape(_fmt(row["vol_20d"], "{:.2f}")),
            f"Min {Z_WINDOW}d": html.escape(_fmt(row["min_250d"], "{:+.2f}")),
            f"Median {Z_WINDOW}d": html.escape(_fmt(row["median_250d"], "{:+.2f}")),
            f"Max {Z_WINDOW}d": html.escape(_fmt(row["max_250d"], "{:+.2f}")),
            "Pctile Rank (%)": html.escape(_fmt(row["pct_rank"], "{:.0f}")),
            f"z{Z_WINDOW}d": html.escape(_fmt(row["z_250d"], "{:+.2f}")),
        }
        parts.append("<tr>")
        for c in cols:
            style = ""
            if c == f"z{Z_WINDOW}d":
                color = _z_color(row["z_250d"])
                if color:
                    style = f' style="background:{color}"'
            elif c == "Pair":
                style = ' style="font-weight:bold"'
            parts.append(f"<td{style}>{values[c]}</td>")
        parts.append("</tr>")
    parts.append("</tbody></table></div>")
    return "".join(parts)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def _xs(index) -> List[str]:
    return [pd.Timestamp(d).strftime("%Y-%m-%d") for d in index]


def _ys(series) -> List[Optional[float]]:
    return [None if pd.isna(v) else float(v) for v in series]


def fig_zscore_overlay(hist: pd.DataFrame) -> go.Figure:
    """All six TN series z-scored vs their rolling 250d window, on one chart."""
    fig = go.Figure()
    for label, p in PAIRS.items():
        s = hist[p["tn"]].dropna()
        mean = s.rolling(window=Z_WINDOW, min_periods=MIN_OBS).mean()
        std = s.rolling(window=Z_WINDOW, min_periods=MIN_OBS).std(ddof=1)
        z = ((s - mean) / std.replace(0, np.nan)).dropna()
        if z.empty:
            continue
        fig.add_trace(go.Scatter(
            x=_xs(z.index), y=_ys(z), mode="lines", name=label,
            line=dict(color=PAIR_COLORS[label], width=1.3),
        ))
    x0 = hist.index[0].strftime("%Y-%m-%d")
    x1 = hist.index[-1].strftime("%Y-%m-%d")
    for level, color, dash in ((0, "#111827", "solid"), (2, "#b91c1c", "dash"), (-2, "#b91c1c", "dash")):
        fig.add_shape(type="line", x0=x0, x1=x1, y0=level, y1=level,
                      line=dict(color=color, width=0.9, dash=dash))
    fig.update_yaxes(title_text=f"Z-score (rolling {Z_WINDOW}d)")
    _apply_layout(
        fig, f"T/N Forward Points - Cross-Currency Z-Score Overlay ({Z_WINDOW}d)",
        subtitle="Each pair's TN points z-scored vs its own rolling 250d window; "
                 "positive = TN points rich vs recent history",
    )
    return fig


# ---------------------------------------------------------------------------
# HTML
# ---------------------------------------------------------------------------
def build_html(hist: pd.DataFrame, stats: Dict[str, Dict[str, float]],
               report_path: Path) -> Path:
    builder = _ReportBuilder()
    as_of = hist.index[-1].date()

    summary_section = (
        '<section class="section"><h2>Summary - T/N Forward Points vs USD (pips)</h2>'
        + _summary_table_html(stats)
        + '<p class="note">TN = tom-next forward points ({CCY}TN BGN Curncy), '
          "in pips (0.0001; 0.01 for JPY), per day: each observation is divided "
          "by its actual roll span in calendar days (tom value = next good "
          "business day after the quote date, spot value = next after tom, on "
          "the pair's joint US+terms holiday calendar; weekend rolls = span 3, "
          "holiday-spanning rolls = 4+). If the latest quote covers >1 day the "
          "table shows the normalized value with the raw quote beneath. "
          "Negative TN = terms-currency forward premium (pair's forward below "
          "spot). Ann. Carry (%, fwd buyer) = "
          "-points/spot annualized from the 1-day roll (x365): positive = buying "
          "the pair tom-next earns this annualized roll if spot is unchanged; it "
          "approximates the 1-day rate differential vs USD. Range stats, pctile "
          f"and z are on the TN points series vs the trailing {Z_WINDOW} trading "
          "days; Vol 20d = std of daily TN point changes over 20 days. EUR and "
          "GBP are quoted cable (EURUSD / GBPUSD) per market convention.</p></section>"
    )

    overlay_section = (
        '<section class="section"><h2>Cross-Currency Z-Score Overlay</h2>'
        + builder.fig_block(fig_zscore_overlay(hist), always=True)
        + "</section>"
    )

    options = "".join(
        f'<option value="{html.escape(lb)}"{" selected" if lb == PAIR_LABELS[0] else ""}>'
        f"{html.escape(lb)}</option>"
        for lb in PAIR_LABELS
    )
    block_parts = []
    for lb in PAIR_LABELS:
        hidden = "" if lb == PAIR_LABELS[0] else ' style="display:none"'
        fig = fig_history(lb, hist[PAIRS[lb]["tn"]], "TN points (pips)", "+.2f",
                          what=f"{lb} T/N Points", pair="FX T/N")
        block_parts.append(
            f'<div class="struct-block" data-group="tn" data-struct="{html.escape(lb)}"{hidden}>'
            f"{builder.fig_block(fig)}"
            f"</div>"
        )
    history_section = (
        '<section class="section"><h2>T/N Points History vs Rolling 250d Bands</h2>'
        f'<div class="dropdown-bar"><label>Pair: '
        f'<select class="struct-select" data-group="tn">{options}</select></label></div>'
        + "".join(block_parts)
        + f'<p class="note">TN points (pips, per-day: each quote divided by its calendar roll span) with rolling {Z_WINDOW}d mean '
          "±1σ/±2σ bands; latest sigma and band levels are in the legend.</p></section>"
    )

    document = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(REPORT_TITLE)}</title>
<script>{get_plotlyjs()}</script>
<style>{_CSS}</style>
</head>
<body>
<nav class="header"><div class="tb-title">{html.escape(REPORT_TITLE)}</div>
<div class="tb-sub">as of {as_of}  |  Bloomberg {"{CCY}TN BGN Curncy"} T/N forward points vs USD</div></nav>
<main>
{summary_section}
{overlay_section}
{history_section}
</main>
<script>{_JS}</script>
</body></html>"""
    report_path.write_text(document, encoding="utf-8")
    return report_path


# ---------------------------------------------------------------------------
# Console + entry point
# ---------------------------------------------------------------------------
def print_console_summary(stats: Dict[str, Dict[str, float]], report_path: Path) -> None:
    print("\n" + "=" * 88)
    print(f"{REPORT_TITLE} - summary")
    print("=" * 88)
    header = (f"{'Pair':<9}{'Spot':>9}{'TN pts':>9}{'Carry%':>8}{'Vol20':>7}"
              f"{'Min250':>9}{'Med250':>9}{'Max250':>9}{'Pctile':>7}{'z250':>7}")
    print(header)
    print("-" * len(header))
    for lb in PAIR_LABELS:
        r = stats[lb]
        print(
            f"{lb:<9}{_fmt(r['spot']):>9}"
            f"{_fmt(r['latest'], '{:+.2f}'):>9}"
            f"{_fmt(r['carry_ann'], '{:+.2f}'):>8}"
            f"{_fmt(r['vol_20d'], '{:.2f}'):>7}"
            f"{_fmt(r['min_250d'], '{:+.2f}'):>9}"
            f"{_fmt(r['median_250d'], '{:+.2f}'):>9}"
            f"{_fmt(r['max_250d'], '{:+.2f}'):>9}"
            f"{_fmt(r['pct_rank'], '{:.0f}'):>7}"
            f"{_fmt(r['z_250d'], '{:+.2f}'):>7}"
        )
    worst = max(PAIR_LABELS, key=lambda lb: abs(stats[lb]["z_250d"]))
    by_carry = sorted(PAIR_LABELS, key=lambda lb: stats[lb]["carry_ann"], reverse=True)
    print(f"\nMost extreme TN by |z|: {worst} (z {stats[worst]['z_250d']:+.2f})")
    print("Carry ranking (fwd buyer): " + " > ".join(
        f"{lb} {stats[lb]['carry_ann']:+.2f}%" for lb in by_carry))
    print(f"\nHTML report saved to: {report_path}")
    print("=" * 88)


def main() -> Path:
    raw_hist = load_history()
    tn = raw_hist[[p["tn"] for p in PAIRS.values()]].dropna(how="any")
    if len(tn) < MIN_OBS:
        raise RuntimeError(f"Only {len(tn)} fully populated rows; need {MIN_OBS}.")
    raw_hist = raw_hist.loc[tn.index]
    hist = normalize_tn(raw_hist)

    print("Computing summary statistics...")
    stats = build_stats(hist, raw_hist)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    as_of = hist.index[-1].strftime("%Y%m%d")
    report_path = OUTPUT_DIR / f"FX_TN_Comparison_{as_of}.html"

    print("Building interactive HTML report...")
    build_html(hist, stats, report_path)

    print_console_summary(stats, report_path)
    return report_path


if __name__ == "__main__":
    main()
