r"""
FX Forward Monitor (multi-pair)
===============================
Interactive monitor of an FX pair's forward curve across monthly tenors
(1M..12M), built from Bloomberg spot and forward points. Supported pairs:
USD/HKD, USD/CNH, USD/JPY, USD/SGD and EUR/USD (quoted as EURUSD per market
convention).

Data (probed live on Bloomberg; all confirmed working):
    Spot:            USDHKD / USDCNH / USDJPY / USDSGD / EURUSD Curncy
    Forward points:  {CCY}{n}M BGN Curncy (PX_LAST), n = 1..12
                     ({CCY} = HKD / CNH / JPY / SGD / EUR; "12M", not "1Y").
    Pip scale:       HKD 0.0001, CNH 0.0001, JPY 0.01, SGD 0.0001, EUR 0.0001
                     (outright = spot + points * pip scale).

History is cached per pair in fx_<pair>_output/history/<pair>_history.csv;
reruns only fetch the delta since the last cached date (7-day overlap).

Report content:
    - Summary table: one row per tenor (Spot, 1M..12M): current outright,
      forward points (pips), annualized carry for the forward buyer
      ((spot - outright)/spot, annualized), vol 20d, and 250d
      min/median/max, percentile rank, z-score computed on the POINTS series.
      The Spot row has no points series, so its range stats are dashed out.
    - Current forward-points curve vs 250d min/max band and median (pips).
    - History chart per tenor (dropdown): forward points with rolling 250d
      mean +/-1/2 sigma bands; Spot shows the spot outright.
    - "Forward Curve - Spreads" section: 1M leg (2M-1M..12M-11M) and 3M leg
      (4M-1M..12M-9M, including standard 6M-3M, 9M-6M, 12M-9M), with a
      Roll-down 1M column (spread now minus the value of the spread it ages
      into in 1M, on today's points).
    - "Forward Flies" section: 1M leg (1M2M3M..10M11M12M) and 3M leg
      (1M4M7M..6M9M12M, including standard 3M6M9M, 6M9M12M).

Run:
    python fx_forward_monitor.py USDHKD        (or USDCNH / USDJPY / EURUSD / ALL)

Output:
    ./fx_<pair>_output/<PAIR>_Forward_Monitor_<latest data date>.html
"""

from __future__ import annotations

import html
import json
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
from plotly.offline import get_plotlyjs

from ust_technical_monitor import (
    BOLL_NSTD, BOLL_WINDOW, FIB_COLOR, FIB_RATIOS, FIB_WINDOW, RSI_PERIOD,
    SMA_COLORS, SMA_WINDOWS,
    compute_bollinger, compute_fib_levels, compute_rsi, compute_smas,
    fib_zone_text, _last_valid,
)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class PairCfg:
    key: str            # e.g. "USDHKD"
    pair: str           # display label, e.g. "USD/HKD"
    base: str           # base currency of the quote (first)
    terms: str          # terms currency of the quote (second)
    spot_ticker: str
    points_ccy: str     # currency prefix of the forward-points tickers
    pip_scale: float    # points -> outright units
    output_dir: Path
    calendar_codes: tuple = ("US",)  # joint holiday calendar legs
    quote_note: str = ""
    extra_tickers: tuple = ()  # extra series fetched/cached alongside (e.g. fixing)

    @property
    def points_tickers(self) -> Dict[int, str]:
        return {n: f"{self.points_ccy}{n}M BGN Curncy" for n in TENOR_MONTHS}

    @property
    def all_tickers(self) -> List[str]:
        return ([self.spot_ticker] + [self.points_tickers[n] for n in TENOR_MONTHS]
                + list(self.extra_tickers))

    @property
    def title(self) -> str:
        return f"{self.pair} Forward Monitor"

    @property
    def methodology(self) -> str:
        return (
            f"Outright = spot + forward points * {self.pip_scale:g} ({self.points_ccy} pips), "
            f"Bloomberg {self.spot_ticker} + {self.points_ccy}{{n}}M BGN Curncy"
        )

    @property
    def cache_csv(self) -> Path:
        return self.output_dir / "history" / f"{self.key.lower()}_history.csv"

    @property
    def slug(self) -> str:
        return self.key.lower()


TENOR_MONTHS = list(range(1, 13))

_ROOT = Path(__file__).parent

PAIRS: Dict[str, PairCfg] = {
    "USDHKD": PairCfg("USDHKD", "USD/HKD", "USD", "HKD", "USDHKD Curncy", "HKD",
                      1e-4, _ROOT / "fx_usdhkd_output", calendar_codes=("US", "HK")),
    "USDCNH": PairCfg("USDCNH", "USD/CNH", "USD", "CNH", "USDCNH Curncy", "CNH",
                      1e-4, _ROOT / "fx_usdcnh_output", calendar_codes=("US", "CN", "HK"),
                      extra_tickers=("FCCNYFIX Index",)),
    "USDJPY": PairCfg("USDJPY", "USD/JPY", "USD", "JPY", "USDJPY Curncy", "JPY",
                      1e-2, _ROOT / "fx_usdjpy_output", calendar_codes=("US", "JP")),
    "USDSGD": PairCfg("USDSGD", "USD/SGD", "USD", "SGD", "USDSGD Curncy", "SGD",
                      1e-4, _ROOT / "fx_usdsgd_output", calendar_codes=("US", "SG")),
    "EURUSD": PairCfg("EURUSD", "EUR/USD", "EUR", "USD", "EURUSD Curncy", "EUR",
                      1e-4, _ROOT / "fx_eurusd_output", calendar_codes=("US", "TARGET"),
                      quote_note="EUR is quoted as EURUSD per market convention "
                                 "(the pair is EUR/USD, not USD/EUR)."),
}

Z_WINDOW = 250          # trailing window for min/median/max, percentile, z-score
HIST_DAYS = 3 * 365 + 30  # calendar days of history to pull on a cold start/backfill
MIN_OBS = 60            # minimum observations for stats

TENOR_COLORS = {
    1: "#2563eb", 2: "#0891b2", 3: "#059669", 4: "#d97706",
    5: "#dc2626", 6: "#7c3aed", 7: "#db2777", 8: "#475569",
    9: "#0d9488", 10: "#65a30d", 11: "#9333ea", 12: "#111827",
}


# ---------------------------------------------------------------------------
# Bloomberg fetch + cache
# ---------------------------------------------------------------------------
def _to_wide(frame, cfg: PairCfg) -> pd.DataFrame:
    """Normalize a bdh result (narwhals long or wide MultiIndex) to date x ticker."""
    if not isinstance(frame, pd.DataFrame):
        frame = frame.to_pandas()
    if {"ticker", "date", "value"}.issubset(frame.columns):
        frame = frame.pivot(index="date", columns="ticker", values="value")
    elif isinstance(frame.columns, pd.MultiIndex):
        frame.columns = frame.columns.get_level_values(0)
    frame.index = pd.to_datetime(frame.index)
    frame = frame.reindex(columns=cfg.all_tickers)
    return frame.apply(pd.to_numeric, errors="coerce").sort_index()


def _fetch_bdh(cfg: PairCfg, start: str, end: str) -> pd.DataFrame:
    from xbbg import blp
    print(f"[{cfg.key}] Bloomberg history request: {start} to {end} "
          f"({len(cfg.all_tickers)} tickers)", flush=True)
    frame = blp.bdh(tickers=cfg.all_tickers, flds=["PX_LAST"], start_date=start, end_date=end)
    frame = _to_wide(frame, cfg)
    if frame.dropna(how="all").empty:
        raise RuntimeError("Bloomberg returned no history; local cache was not modified.")
    return frame


def _atomic_csv(frame: pd.DataFrame, path: Path) -> None:
    tmp = path.with_suffix(".tmp.csv")
    frame.to_csv(tmp, index=True, index_label="date",
                 date_format="%Y-%m-%d", float_format="%.10g")
    os.replace(tmp, path)


def load_history(cfg: PairCfg, offline: bool = False) -> pd.DataFrame:
    """Load cached wide history (date x ticker), fetching only the delta."""
    cache_csv = cfg.cache_csv
    cache_csv.parent.mkdir(parents=True, exist_ok=True)
    cached = pd.DataFrame()
    if cache_csv.exists():
        cached = pd.read_csv(cache_csv, parse_dates=["date"]).set_index("date").sort_index()
        cached = cached.reindex(columns=cfg.all_tickers)

    if not offline:
        today = pd.Timestamp.today().normalize()
        cold_start = (today - pd.Timedelta(days=HIST_DAYS)).date().isoformat()
        new_columns = (not cached.empty
                       and any(cached[c].dropna().empty for c in cfg.all_tickers))
        if (cached.empty or new_columns
                or cached.index.min() > pd.Timestamp(cold_start) + pd.Timedelta(days=7)):
            # Cold start, a newly added ticker with no cached history, or the
            # cache begins after the desired history start: one-time full
            # backfill (merged into the cache below).
            start = cold_start
        else:
            start = max(
                pd.Timestamp(cold_start),
                cached.index.max() - pd.Timedelta(days=7),
            ).date().isoformat()
        fresh = _fetch_bdh(cfg, start, today.date().isoformat())
        if cached.empty:
            merged = fresh
        else:
            merged = fresh.combine_first(cached)
        merged = merged.sort_index()
        _atomic_csv(merged, cache_csv)
        print(f"[{cfg.key}] Cache updated: {merged.index[0].date()} to "
              f"{merged.index[-1].date()} ({len(merged)} rows)", flush=True)
        return merged

    if cached.empty:
        raise RuntimeError("No local history cache; run once with Bloomberg connected.")
    return cached


# ---------------------------------------------------------------------------
# Outrights and stats
# ---------------------------------------------------------------------------
def build_outrights(hist: pd.DataFrame, cfg: PairCfg) -> pd.DataFrame:
    """DataFrame of outright forwards (Spot + 1M..12M columns), fully populated rows."""
    out = pd.DataFrame(index=hist.index)
    out["Spot"] = hist[cfg.spot_ticker]
    for n in TENOR_MONTHS:
        out[f"{n}M"] = hist[cfg.spot_ticker] + hist[cfg.points_tickers[n]] * cfg.pip_scale
    return out.dropna(how="any")


def _zscore(s: pd.Series, window: int) -> float:
    recent = s.dropna().tail(window)
    if len(recent) < 2:
        return np.nan
    std = recent.std(ddof=1)
    if std == 0 or pd.isna(std):
        return np.nan
    return float((s.dropna().iloc[-1] - recent.mean()) / std)


def _pct_rank(s: pd.Series, window: int) -> float:
    recent = s.dropna().tail(window)
    if len(recent) < 2:
        return np.nan
    return float((recent <= recent.iloc[-1]).mean() * 100.0)


def _daily_change_vol(s: pd.Series, window: int) -> float:
    """Sample standard deviation of the latest daily changes."""
    diffs = s.dropna().diff().dropna().tail(window)
    if len(diffs) < 2:
        return np.nan
    return float(diffs.std(ddof=1))


def _dod(s: pd.Series) -> float:
    """Day-over-day change of the latest observation."""
    s = s.dropna()
    if len(s) < 2:
        return np.nan
    return float(s.iloc[-1] - s.iloc[-2])


def _beta_spot(s: pd.Series, spot: pd.Series, window: int = Z_WINDOW):
    """OLS beta (and R^2) of daily changes of s (pips) on daily changes of the
    spot outright (outright units) over the trailing window: how many pips the
    structure moves per one unit of spot move."""
    df = pd.concat([s.diff().rename("y"), spot.diff().rename("x")], axis=1).dropna().tail(window)
    if len(df) < 30:
        return np.nan, np.nan
    x, y = df["x"].to_numpy(), df["y"].to_numpy()
    xm, ym = x.mean(), y.mean()
    sxx = float(((x - xm) ** 2).sum())
    if sxx == 0:
        return np.nan, np.nan
    beta = float(((x - xm) * (y - ym)).sum() / sxx)
    resid = y - (ym + beta * (x - xm))
    sst = float(((y - ym) ** 2).sum())
    r2 = float(1.0 - (resid ** 2).sum() / sst) if sst > 0 else np.nan
    return beta, r2


def build_points(hist: pd.DataFrame, cfg: PairCfg) -> pd.DataFrame:
    """DataFrame of forward points in pips (1M..12M columns), fully populated rows."""
    out = pd.DataFrame(index=hist.index)
    for n in TENOR_MONTHS:
        out[f"{n}M"] = hist[cfg.points_tickers[n]]
    return out.dropna(how="any")


def build_stats(outrights: pd.DataFrame, points: pd.DataFrame,
                cfg: PairCfg) -> Dict[str, Dict[str, float]]:
    """Per-tenor stats. Range stats (min/median/max, pctile, z) are computed on the
    forward-points (pips) series; the Spot row has no points, so those are NaN."""
    stats: Dict[str, Dict[str, float]] = {}
    spot_now = float(outrights["Spot"].dropna().iloc[-1])
    for label in outrights.columns:
        s = outrights[label].dropna()
        row: Dict[str, float] = {
            "latest": float(s.iloc[-1]),
            "outright_dod": _dod(s),
            "min_250d": np.nan,
            "median_250d": np.nan,
            "max_250d": np.nan,
            "pct_rank": np.nan,
            "z_250d": np.nan,
            "obs": len(s),
            "points": np.nan,
            "points_dod": np.nan,
            "carry_ann": np.nan,
            "vol_20d": np.nan,
            "beta_spot": np.nan,
            "r2_spot": np.nan,
        }
        if label != "Spot":
            n = int(label[:-1])
            pts = points[label].dropna()
            recent = pts.tail(Z_WINDOW)
            beta, r2 = _beta_spot(pts, outrights["Spot"])
            row.update({
                "points": float(pts.iloc[-1]),
                "points_dod": _dod(pts),
                "min_250d": float(recent.min()),
                "median_250d": float(recent.median()),
                "max_250d": float(recent.max()),
                "pct_rank": _pct_rank(pts, Z_WINDOW),
                "z_250d": _zscore(pts, Z_WINDOW),
                # Forward buyer's roll-down carry: (spot - outright)/spot annualized;
                # equals the base-terms rate differential on the quoted pair.
                "carry_ann": float(-pts.iloc[-1] * cfg.pip_scale / spot_now * (12.0 / n) * 100.0),
                "vol_20d": _daily_change_vol(pts, 20),
                "beta_spot": beta,
                "r2_spot": r2,
            })
        stats[label] = row
    return stats


# ---------------------------------------------------------------------------
# Figure builders
# ---------------------------------------------------------------------------
def _xs(index) -> List[str]:
    return [pd.Timestamp(d).strftime("%Y-%m-%d") for d in index]


def _ys(series) -> List[Optional[float]]:
    return [None if pd.isna(v) else float(v) for v in series]


def _apply_layout(fig: go.Figure, title: str, height: int = 460,
                  subtitle: Optional[str] = None) -> go.Figure:
    title_text = title.replace("\n", "<br>")
    if subtitle:
        title_text += f'<br><span style="font-size:12px;color:#64748b">{subtitle}</span>'
    fig.update_layout(
        template="plotly_white",
        title=dict(text=title_text, x=0.02, xanchor="left", font=dict(size=15)),
        height=height,
        margin=dict(l=60, r=40, t=80, b=50),
        legend=dict(font=dict(size=11)),
    )
    return fig


def fig_forward_curve(points: pd.DataFrame, cfg: PairCfg) -> go.Figure:
    """Current forward-points curve vs 250d min/max band and median (all in pips)."""
    months = TENOR_MONTHS
    labels = [f"{n}M" for n in TENOR_MONTHS]
    recent = points.tail(Z_WINDOW)
    current = [float(points[c].iloc[-1]) for c in labels]
    lo = [float(recent[c].min()) for c in labels]
    hi = [float(recent[c].max()) for c in labels]
    med = [float(recent[c].median()) for c in labels]

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=months + months[::-1], y=hi + lo[::-1], fill="toself",
        fillcolor="rgba(148,163,184,0.25)", line=dict(width=0),
        name="250d min/max band", hoverinfo="skip",
    ))
    fig.add_trace(go.Scatter(
        x=months, y=med, mode="lines", name="250d median",
        line=dict(color="#94a3b8", width=1.4, dash="dash"),
    ))
    fig.add_trace(go.Scatter(
        x=months, y=current, mode="lines+markers", name="Current curve",
        line=dict(color="#dc2626", width=2.2), marker=dict(size=7),
        hovertemplate="%{text}: %{y:+.1f} pips<extra>Current</extra>", text=labels,
    ))
    fig.update_xaxes(title_text="Tenor (months)", dtick=1)
    fig.update_yaxes(title_text="Forward points (pips)")
    as_of = points.index[-1].date()
    _apply_layout(
        fig, f"{cfg.pair} Forward Points Curve vs 250d Range",
        subtitle=f"As of {as_of}  |  band = trailing {Z_WINDOW}d min/max of each tenor's points (pips)",
    )
    return fig


def _joint_calendar(codes: tuple):
    """QuantLib joint holiday calendar for the pair's currency centers."""
    import QuantLib as ql
    cal_map = {
        "US": ql.UnitedStates(ql.UnitedStates.Settlement),
        "HK": ql.HongKong(ql.HongKong.HKEx),
        "CN": ql.China(ql.China.IB),
        "JP": ql.Japan(),
        "SG": ql.Singapore(ql.Singapore.SGX),
        "UK": ql.UnitedKingdom(),
        "TARGET": ql.TARGET(),
    }
    return ql.JointCalendar(*[cal_map[c] for c in codes])


# Holidays beyond QuantLib's coverage. QuantLib only hardcodes officially
# announced holidays (published year by year); add known future closures here
# as they become known. Keyed by calendar code.
_CN_EXTRA_HOLIDAYS = {
    # 2027 Lunar New Year: CNY is Sat 2027-02-06, official holiday Feb 8-12
    *{(2027, 2, d) for d in range(8, 13)},
}
_HK_EXTRA_HOLIDAYS = {
    # 2027 Chung Yeung Festival (observed) - not yet in QuantLib's HKEx calendar
    (2027, 10, 8),
    # 2027 Mid-Autumn Festival (Sep 15) and the day after (Sep 16)
    (2027, 9, 15),
    (2027, 9, 16),
}
_EXTRA_HOLIDAYS = {"CN": _CN_EXTRA_HOLIDAYS, "HK": _HK_EXTRA_HOLIDAYS}


def _is_biz_day(d, joint, codes: tuple) -> bool:
    """Joint-calendar business day, plus backstops for holidays whose official
    schedule is not yet in QuantLib: China's Oct 1-7 National Day rule and any
    explicitly listed future holidays per calendar (_EXTRA_HOLIDAYS)."""
    if not joint.isBusinessDay(d):
        return False
    if "CN" in codes:
        if d.month() == 10 and 1 <= d.dayOfMonth() <= 7:
            return False
    ymd = (d.year(), d.month(), d.dayOfMonth())
    for code in codes:
        if ymd in _EXTRA_HOLIDAYS.get(code, ()):
            return False
    return True


def _adjust_hkd_date(day: pd.Timestamp, joint, modified_following: bool = True) -> pd.Timestamp:
    import QuantLib as ql

    def business_date(value: pd.Timestamp) -> bool:
        return _is_biz_day(ql.Date(value.day, value.month, value.year), joint, ("US", "HK"))

    adjusted = day
    while not business_date(adjusted):
        adjusted += pd.Timedelta(days=1)
    if modified_following and adjusted.month != day.month:
        adjusted = day
        while not business_date(adjusted):
            adjusted -= pd.Timedelta(days=1)
    return adjusted


def _forward_bucket_dates(as_of: pd.Timestamp, cfg: PairCfg, joint=None) -> List[pd.Timestamp]:
    """Return spot and 1M–12M settlement dates using the pair's conventions."""
    import QuantLib as ql
    if joint is None:
        joint = _joint_calendar(cfg.calendar_codes)
    codes = cfg.calendar_codes
    if cfg.key == "USDHKD":
        # Bloomberg BISL Table 1: HKD T+2, Spot Rule A, Month Rule A.
        spot = _adjust_hkd_date(as_of + pd.offsets.BDay(2), joint, modified_following=False)
        month_end = spot == _adjust_hkd_date(spot + pd.offsets.MonthEnd(0), joint)
        dates = [spot]
        for tenor in TENOR_MONTHS:
            target = spot + pd.DateOffset(months=tenor)
            if month_end:
                target += pd.offsets.MonthEnd(0)
            dates.append(_adjust_hkd_date(target, joint))
        return dates

    # Spot: count 2 good business days forward from as_of.
    d = ql.Date(as_of.day, as_of.month, as_of.year)
    good = 0
    while good < 2:
        d = joint.advance(d, ql.Period(1, ql.Days), ql.Following)
        if _is_biz_day(d, joint, codes):
            good += 1
    spot = d
    dates = [spot]
    for n in TENOR_MONTHS:
        end = joint.advance(spot, ql.Period(n, ql.Months), ql.ModifiedFollowing)
        while not _is_biz_day(end, joint, codes):
            end = joint.advance(end, ql.Period(1, ql.Days), ql.Following)
        dates.append(end)
    return [pd.Timestamp(d.year(), d.month(), d.dayOfMonth()) for d in dates]


def _hkd_backtest_payload(outrights: pd.DataFrame, cfg: PairCfg) -> dict:
    """Embed observed USDHKD curves with exact settlement dates and 1M exit dates."""
    joint = _joint_calendar(cfg.calendar_codes)
    rows = {}
    for day, curve in outrights[["Spot", *[f"{n}M" for n in TENOR_MONTHS]]].iterrows():
        if pd.isna(curve["Spot"]) or _adjust_hkd_date(day, joint) != day:
            continue
        dates = _forward_bucket_dates(day, cfg, joint)
        exit_day = _adjust_hkd_date(day + pd.DateOffset(months=1), joint)
        rows[day.strftime("%Y-%m-%d")] = {
            "dates": _xs(dates), "rates": _ys(curve), "exit": exit_day.strftime("%Y-%m-%d"),
        }
    return {"rows": rows, "pipScale": cfg.pip_scale, "asOf": outrights.index[-1].strftime("%Y-%m-%d")}


def _bucket_day_counts(dates: List[pd.Timestamp]) -> List[int]:
    return [(end - start).days for start, end in zip(dates, dates[1:])]


def _daily_point_steps(levels, day_counts: List[int]) -> np.ndarray:
    return np.diff(levels, prepend=0.0) / day_counts


def fig_daily_pips(points: pd.DataFrame, cfg: PairCfg) -> go.Figure:
    """Implied daily forward points (pips/day) per bucket, drawn as a step
    function over actual FX dates: spot = T+2 joint-calendar business days,
    bucket n = spot+nM (modified following); step height = (pts(nM) -
    pts((n-1)M)) / actual calendar days in the bucket."""
    as_of = points.index[-1]
    bucket_dates = _forward_bucket_dates(as_of, cfg)
    day_counts = _bucket_day_counts(bucket_dates)

    labels = [f"{n}M" for n in TENOR_MONTHS]
    ranges = [f"{bucket_dates[i]:%Y-%m-%d} to {bucket_dates[i + 1]:%Y-%m-%d} "
              f"({day_counts[i]}d)" for i in range(len(TENOR_MONTHS))]
    current = _daily_point_steps(points.loc[as_of, labels], day_counts)
    median = _daily_point_steps(points[labels].tail(Z_WINDOW).median(), day_counts)
    # Bucket n covers dates[i]..dates[i+1]; with shape="hv" the value at the
    # left edge holds across the bucket.
    xs = bucket_dates[:-1]
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=xs, y=median, mode="lines", name="250d median",
        line=dict(color="#94a3b8", width=1.4, dash="dash", shape="hv"),
        hovertemplate="%{text}: %{y:+.2f} pips/day<extra>250d median</extra>",
        text=ranges,
    ))
    fig.add_trace(go.Scatter(
        x=xs, y=current, mode="lines+markers", name="Current curve",
        line=dict(color="#dc2626", width=2.2, shape="hv"), marker=dict(size=7),
        hovertemplate="%{text}: %{y:+.2f} pips/day<extra>Current</extra>",
        text=ranges,
    ))
    # Day-count label above each segment, at the bucket midpoint.
    mid_x = [bucket_dates[i] + (bucket_dates[i + 1] - bucket_dates[i]) / 2
             for i in range(len(TENOR_MONTHS))]
    y_hi = max(max(current), max(median))
    y_lo = min(min(current), min(median))
    y_span = (y_hi - y_lo) or 1.0
    fig.add_trace(go.Scatter(
        x=mid_x, y=[max(c, m) + 0.05 * y_span for c, m in zip(current, median)],
        mode="text", text=[f"{lbl}<br>{d}d" for lbl, d in zip(labels, day_counts)],
        textposition="top center", textfont=dict(size=10, color="#64748b"),
        showlegend=False, hoverinfo="skip",
    ))
    fig.update_xaxes(
        title_text="Forward bucket (actual dates; spot = T+2, tenor ends modified-following)",
        tickformat="%b %d",
    )
    fig.update_yaxes(title_text="Implied forward points per calendar day (pips/day)",
                     zeroline=True, zerolinecolor="#64748b", zerolinewidth=1,
                     range=[y_lo - 0.10 * y_span, y_hi + 0.30 * y_span])
    spot_txt = f"{bucket_dates[0]:%Y-%m-%d}"
    _apply_layout(
        fig, f"{cfg.pair} Implied Daily Forward Points (Step Function)",
        subtitle=f"As of {as_of.date()}  |  spot date {spot_txt} (T+2, joint calendar)  |  "
                 "bucket n = (points(nM) − points((n−1)M)) / actual calendar days in bucket",
    )
    return fig


def _daily_step_history(points: pd.DataFrame, cfg: PairCfg) -> pd.DataFrame:
    labels = [f"{n}M" for n in TENOR_MONTHS]
    joint = _joint_calendar(cfg.calendar_codes)
    history = points[labels]
    return pd.DataFrame(
        [_daily_point_steps(levels, _bucket_day_counts(_forward_bucket_dates(day, cfg, joint)))
         for day, levels in history.iterrows()],
        index=history.index,
        columns=labels,
    )


def _adjacent_step_table(steps: pd.DataFrame, differences: pd.DataFrame) -> str:
    latest = steps.iloc[-1]
    max_abs = differences.iloc[-1].abs().max()
    rows = []
    for pair in differences:
        first, second = pair.split("×")
        diff = differences[pair]
        z = _zscore(diff, Z_WINDOW) if diff.count() >= Z_WINDOW else np.nan
        level_color = _z_color(3 * diff.iloc[-1] / max_abs) if max_abs > 0 else None
        vol_20d, vol_60d = (
            _daily_change_vol(diff, window) if diff.count() > window else np.nan
            for window in (20, 60)
        )
        values = [
            (pair, None),
            (_fmt(latest[first], "{:+.3f}"), None),
            (_fmt(latest[second], "{:+.3f}"), None),
            (_fmt(diff.iloc[-1], "{:+.3f}"), level_color),
            (_fmt(z, "{:+.2f}"), _z_color(z)),
            (_fmt(vol_20d, "{:.3f}"), None),
            (_fmt(vol_60d, "{:.3f}"), None),
        ]
        cells = [f'<td style="background:{color}">{value}</td>' if color else f"<td>{value}</td>"
                 for value, color in values]
        rows.append("<tr>" + "".join(cells) + "</tr>")
    return (
        '<h3>Adjacent step differences</h3><div class="table-wrap"><table class="data-table">'
        '<thead><tr><th>Steps</th><th>First (pips/day)</th><th>Second (pips/day)</th>'
        f'<th>First − second (pips/day)</th><th>{Z_WINDOW}d z-score</th>'
        '<th>20d vol (pips/day)</th><th>60d vol (pips/day)</th></tr></thead>'
        f'<tbody>{"".join(rows)}</tbody></table></div>'
        f'<p class="note">The z-score uses the last {Z_WINDOW} daily observations including today. '
        'Each historical step uses the settlement dates and calendar-day counts for its own quote date. '
        'Volatility is the unannualized standard deviation of the last 20 or 60 daily changes '
        'in the step difference. Green marks negative values and red marks positive values.</p>'
    )


def fig_history(label: str, s: pd.Series, unit: str, fmt: str,
                what: Optional[str] = None, pair: str = "",
                spot: Optional[pd.Series] = None) -> go.Figure:
    """History of a series (points in pips, or spot outright) with rolling
    250d mean +/-1/2 sigma bands. If spot is given, it is overlaid as a faint
    gray line on a secondary (right) y-axis in outright units."""
    s = s.dropna()
    mean = s.rolling(window=Z_WINDOW, min_periods=MIN_OBS).mean()
    std = s.rolling(window=Z_WINDOW, min_periods=MIN_OBS).std(ddof=1)
    m_now, sd_now = float(mean.dropna().iloc[-1]), float(std.dropna().iloc[-1])
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=_xs(s.index) + _xs(s.index[::-1]),
        y=_ys(mean + 2 * std) + _ys((mean - 2 * std).iloc[::-1]),
        fill="toself", fillcolor="rgba(37,99,235,0.10)", line=dict(width=0),
        name=f"±2σ: {m_now + 2 * sd_now:{fmt}} / {m_now - 2 * sd_now:{fmt}}",
        hoverinfo="skip",
    ))
    fig.add_trace(go.Scatter(
        x=_xs(s.index) + _xs(s.index[::-1]),
        y=_ys(mean + std) + _ys((mean - std).iloc[::-1]),
        fill="toself", fillcolor="rgba(37,99,235,0.18)", line=dict(width=0),
        name=f"±1σ: {m_now + sd_now:{fmt}} / {m_now - sd_now:{fmt}}",
        hoverinfo="skip",
    ))
    fig.add_trace(go.Scatter(
        x=_xs(s.index), y=_ys(mean), mode="lines",
        name=f"Rolling {Z_WINDOW}d mean: {m_now:{fmt}}",
        line=dict(color="#94a3b8", width=1.3, dash="dash"),
    ))
    try:
        color = TENOR_COLORS.get(int(label[:-1]), "#2563eb") if label != "Spot" else "#111827"
    except ValueError:
        color = "#2563eb"
    fig.add_trace(go.Scatter(
        x=_xs(s.index), y=_ys(s), mode="lines", name=label,
        line=dict(color=color, width=1.5),
    ))
    fig.add_trace(go.Scatter(
        x=_xs(s.index[-1:]), y=[float(s.iloc[-1])], mode="markers",
        marker=dict(color="#dc2626", size=8), showlegend=False, hoverinfo="skip",
    ))
    if spot is not None:
        sp = spot.dropna()
        fig.add_trace(go.Scatter(
            x=_xs(sp.index), y=_ys(sp), mode="lines", name="Spot (right)",
            line=dict(color="#9ca3af", width=1.0), opacity=0.6, yaxis="y2",
        ))
        fig.update_layout(yaxis2=dict(overlaying="y", side="right",
                                      showgrid=False, title_text=f"{pair} spot"))
    fig.update_yaxes(title_text=unit)
    if what is None:
        what = "Spot Outright" if label == "Spot" else f"{label} Forward Points"
    spot_note = "  |  gray line = spot (right axis)" if spot is not None else ""
    _apply_layout(
        fig, f"{pair} {what} - History vs Rolling {Z_WINDOW}d Bands",
        subtitle=f"Latest: {float(s.iloc[-1]):{fmt}}  |  "
                 f"σ = {sd_now:{fmt}}  |  "
                 f"+1σ/−1σ = {m_now + sd_now:{fmt}} / {m_now - sd_now:{fmt}}  |  "
                 f"+2σ/−2σ = {m_now + 2 * sd_now:{fmt}} / {m_now - 2 * sd_now:{fmt}}"
                 f"{spot_note}  |  "
                 f"{s.index[0].date()} to {s.index[-1].date()}",
    )
    return fig


# ---------------------------------------------------------------------------
# Spot technicals (mirrors ust_technical_monitor.py conventions, applied to
# the pair's spot series from the existing history cache)
# ---------------------------------------------------------------------------
def _spot_tech_stats(spot: pd.Series) -> Dict[str, object]:
    """SMAs, Bollinger bands, Wilder RSI(14), realized vol of daily % changes,
    Fibonacci retracements off the trailing 252d swing, plus latest snapshot."""
    s = spot.dropna()
    smas = compute_smas(s)
    boll_mid, boll_up, boll_lo, pct_b = compute_bollinger(s)
    rsi = compute_rsi(s)
    fib = compute_fib_levels(s)
    pct_chg = s.pct_change() * 100.0
    vols = {w: pct_chg.rolling(window=w, min_periods=w).std() * np.sqrt(252.0)
            for w in (20, 60)}
    latest = float(s.iloc[-1])
    st: Dict[str, object] = {
        "series": s, "smas": smas, "boll_mid": boll_mid, "boll_up": boll_up,
        "boll_lo": boll_lo, "pct_b": pct_b, "rsi": rsi, "vols": vols,
        "fib": fib, "latest": latest,
        "rsi_last": _last_valid(rsi),
        "pct_b_last": _last_valid(pct_b),
        "vol20_last": _last_valid(vols[20]),
        "vol60_last": _last_valid(vols[60]),
        "fib_zone": fib_zone_text(fib, latest),
        "fmt": ".2f" if latest > 50 else ".4f",
    }
    for w in SMA_WINDOWS:
        ma_last = smas[w].dropna()
        st[f"dist_sma{w}_pct"] = (
            np.nan if ma_last.empty else float((latest / ma_last.iloc[-1] - 1.0) * 100.0)
        )
    return st


def _fig_spot_tech_main(cfg: PairCfg, st: Dict[str, object]) -> go.Figure:
    """Spot price with SMA 20/50/100/200 (levels in legend), Bollinger bands
    (20d 2σ, U/M/L in legend), swing high/low markers and fib retracements."""
    s: pd.Series = st["series"]  # type: ignore[assignment]
    smas: Dict[int, pd.Series] = st["smas"]  # type: ignore[assignment]
    fib: Dict[str, object] = st["fib"]  # type: ignore[assignment]
    fmt: str = st["fmt"]  # type: ignore[assignment]
    boll_mid: pd.Series = st["boll_mid"]  # type: ignore[assignment]
    boll_up: pd.Series = st["boll_up"]  # type: ignore[assignment]
    boll_lo: pd.Series = st["boll_lo"]  # type: ignore[assignment]

    boll_legend = (
        f"Bollinger {BOLL_WINDOW}d ±{BOLL_NSTD:g}σ "
        f"(U {_last_valid(boll_up):{fmt}} / M {_last_valid(boll_mid):{fmt}} / "
        f"L {_last_valid(boll_lo):{fmt}})"
    )
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=_xs(boll_lo.index), y=_ys(boll_lo), mode="lines",
        line=dict(width=0), showlegend=False, hoverinfo="skip",
    ))
    fig.add_trace(go.Scatter(
        x=_xs(boll_up.index), y=_ys(boll_up), mode="lines",
        line=dict(width=0), fill="tonexty", fillcolor="rgba(148,163,184,0.18)",
        name=boll_legend, hoverinfo="skip",
    ))
    fig.add_trace(go.Scatter(
        x=_xs(s.index), y=_ys(s), mode="lines", name=f"{cfg.pair} spot",
        line=dict(color="#174a6e", width=1.4),
    ))
    for w in SMA_WINDOWS:
        ma_last = _last_valid(smas[w])
        fig.add_trace(go.Scatter(
            x=_xs(smas[w].index), y=_ys(smas[w]), mode="lines",
            name=f"SMA{w} ({ma_last:{fmt}})" if pd.notna(ma_last) else f"SMA{w}",
            line=dict(color=SMA_COLORS[w], width=1.1),
        ))
    fig.add_trace(go.Scatter(
        x=[pd.Timestamp(fib["high_date"]).strftime("%Y-%m-%d")], y=[float(fib["high"])],
        mode="markers", name=f"{FIB_WINDOW}d swing high ({fib['high']:{fmt}})",
        marker=dict(color="#dc2626", size=10, symbol="triangle-down",
                    line=dict(color="black", width=1)),
    ))
    fig.add_trace(go.Scatter(
        x=[pd.Timestamp(fib["low_date"]).strftime("%Y-%m-%d")], y=[float(fib["low"])],
        mode="markers", name=f"{FIB_WINDOW}d swing low ({fib['low']:{fmt}})",
        marker=dict(color="#059669", size=10, symbol="triangle-up",
                    line=dict(color="black", width=1)),
    ))
    fig.add_trace(go.Scatter(
        x=_xs(s.index[-1:]), y=[float(s.iloc[-1])], mode="markers",
        marker=dict(color="#111827", size=8), showlegend=False, hoverinfo="skip",
    ))
    x0 = pd.Timestamp(fib["window_start"]).strftime("%Y-%m-%d")
    x1 = pd.Timestamp(s.index[-1]).strftime("%Y-%m-%d")
    label_x = (pd.Timestamp(s.index[-1]) + pd.Timedelta(days=20)).strftime("%Y-%m-%d")
    levels: Dict[float, float] = fib["levels"]  # type: ignore[assignment]
    for ratio, value in levels.items():
        fig.add_shape(
            type="line", x0=x0, x1=x1, y0=value, y1=value,
            line=dict(color=FIB_COLOR, width=1, dash="dash"), opacity=0.65,
        )
        fig.add_annotation(
            x=label_x, y=value, text=f"{ratio * 100:.1f}%: {value:{fmt}}",
            showarrow=False, xanchor="left", yanchor="middle",
            font=dict(size=10, color=FIB_COLOR),
        )
    x_max = (pd.Timestamp(s.index[-1]) + pd.Timedelta(days=150)).strftime("%Y-%m-%d")
    fig.update_xaxes(range=[_xs(s.index[:1])[0], x_max])
    fig.update_yaxes(title_text=f"{cfg.pair} spot")
    _apply_layout(
        fig, f"{cfg.pair} Spot: Moving Averages, Bollinger Bands, Fibonacci",
        height=560,
        subtitle=(
            f"Fib levels off trailing {FIB_WINDOW}d swing "
            f"(low {fib['low']:{fmt}} on {pd.Timestamp(fib['low_date']).date()} / "
            f"high {fib['high']:{fmt}} on {pd.Timestamp(fib['high_date']).date()})"
        ),
    )
    return fig


def _fig_spot_tech_rsi(cfg: PairCfg, st: Dict[str, object]) -> go.Figure:
    rsi: pd.Series = st["rsi"]  # type: ignore[assignment]
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=_xs(rsi.index), y=_ys(rsi), mode="lines", name=f"RSI({RSI_PERIOD})",
        line=dict(color="#174a6e", width=1.3),
    ))
    end = pd.Timestamp(rsi.index[-1])
    start = end - pd.Timedelta(days=int(2 * 365.25))
    x0, x1 = start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d")
    for level, line_color in ((70, "#dc2626"), (50, "#64748b"), (30, "#059669")):
        fig.add_shape(
            type="line", x0=x0, x1=x1, y0=level, y1=level,
            line=dict(color=line_color, width=1, dash="dash"),
        )
    fig.add_annotation(x=x1, y=70, text="70", showarrow=False, xanchor="left",
                       font=dict(size=10, color="#dc2626"))
    fig.add_annotation(x=x1, y=30, text="30", showarrow=False, xanchor="left",
                       font=dict(size=10, color="#059669"))
    fig.update_xaxes(range=[x0, (end + pd.Timedelta(days=60)).strftime("%Y-%m-%d")])
    fig.update_yaxes(title_text=f"RSI({RSI_PERIOD})", range=[0, 100])
    _apply_layout(
        fig, f"{cfg.pair} Spot RSI({RSI_PERIOD}, Wilder)", height=340,
        subtitle=f"Last ~2 years  |  Latest: {st['rsi_last']:.1f}",
    )
    return fig


def _fig_spot_tech_vol(cfg: PairCfg, st: Dict[str, object]) -> go.Figure:
    vols: Dict[int, pd.Series] = st["vols"]  # type: ignore[assignment]
    s: pd.Series = st["series"]  # type: ignore[assignment]
    fig = go.Figure()
    colors = {20: "#dc2626", 60: "#2563eb"}
    for w, vol in vols.items():
        fig.add_trace(go.Scatter(
            x=_xs(vol.index), y=_ys(vol), mode="lines", name=f"{w}d vol",
            line=dict(color=colors[w], width=1.3),
        ))
    end = pd.Timestamp(s.index[-1])
    x0 = (end - pd.Timedelta(days=int(2 * 365.25))).strftime("%Y-%m-%d")
    x1 = end.strftime("%Y-%m-%d")
    fig.update_xaxes(range=[x0, x1])
    fig.update_yaxes(title_text="Realized vol (% ann.)")
    _apply_layout(
        fig, f"{cfg.pair} Spot Realized Vol of Daily % Changes", height=340,
        subtitle=(
            f"Last ~2 years  |  std of daily % change x sqrt(252)  |  "
            f"Latest 20d: {st['vol20_last']:.1f}%, 60d: {st['vol60_last']:.1f}%"
        ),
    )
    return fig


def _spot_tech_table_html(cfg: PairCfg, st: Dict[str, object]) -> str:
    fmt: str = st["fmt"]  # type: ignore[assignment]
    fib: Dict[str, object] = st["fib"]  # type: ignore[assignment]
    cols = ["Spot", f"RSI({RSI_PERIOD})", "%B (20d,2σ)",
            "Δ MA20 (%)", "Δ MA50 (%)", "Δ MA100 (%)", "Δ MA200 (%)",
            "Vol 20d (% ann.)", f"{FIB_WINDOW}d High", f"{FIB_WINDOW}d Low",
            "Fib zone"]
    values = {
        "Spot": f"{st['latest']:{fmt}}",
        f"RSI({RSI_PERIOD})": f"{st['rsi_last']:.1f}",
        "%B (20d,2σ)": f"{st['pct_b_last']:.2f}",
        "Δ MA20 (%)": _fmt(st["dist_sma20_pct"], "{:+.2f}"),
        "Δ MA50 (%)": _fmt(st["dist_sma50_pct"], "{:+.2f}"),
        "Δ MA100 (%)": _fmt(st["dist_sma100_pct"], "{:+.2f}"),
        "Δ MA200 (%)": _fmt(st["dist_sma200_pct"], "{:+.2f}"),
        "Vol 20d (% ann.)": f"{st['vol20_last']:.2f}",
        f"{FIB_WINDOW}d High": f"{fib['high']:{fmt}}",
        f"{FIB_WINDOW}d Low": f"{fib['low']:{fmt}}",
        "Fib zone": str(st["fib_zone"]),
    }
    parts = ['<div class="table-wrap"><table class="data-table sortable-table"><thead><tr>']
    parts += [f"<th>{html.escape(c)}</th>" for c in cols]
    parts.append("</tr></thead><tbody><tr>")
    for c in cols:
        parts.append(f"<td>{html.escape(values[c])}</td>")
    parts.append("</tr></tbody></table></div>")
    return "".join(parts)


def _spot_technicals_section(cfg: PairCfg, outrights: pd.DataFrame,
                             builder: "_ReportBuilder") -> str:
    st = _spot_tech_stats(outrights["Spot"])
    return (
        '<section class="section"><h2>Spot Technicals</h2>'
        + _spot_tech_table_html(cfg, st)
        + builder.fig_block(_fig_spot_tech_main(cfg, st), always=True)
        + builder.fig_block(_fig_spot_tech_rsi(cfg, st), always=True)
        + builder.fig_block(_fig_spot_tech_vol(cfg, st), always=True)
        + '<p class="note">Indicators on the spot series (Wilder RSI, Bollinger '
          f"{BOLL_WINDOW}d ±{BOLL_NSTD:g}σ, SMAs, Fibonacci off the trailing "
          f"{FIB_WINDOW}d swing) per ust_technical_monitor.py conventions; "
          "vol = std of daily % changes × √252. Δ MA = spot vs MA in %.</p></section>"
    )


# ---------------------------------------------------------------------------
# Summary table
# ---------------------------------------------------------------------------
def _z_color(z: float) -> Optional[str]:
    """Diverging green-white-red shading for z-scores, capped at +/-3."""
    if pd.isna(z):
        return None
    t = max(-1.0, min(1.0, float(z) / 3.0))
    if t >= 0:
        # white -> red
        r, g, b = 255, int(255 - 150 * t), int(255 - 150 * t)
    else:
        # white -> green
        r, g, b = int(255 + 150 * t), 255, int(255 + 150 * t)
    return f"#{r:02x}{g:02x}{b:02x}"


def _fmt(x: float, fmt: str = "{:.4f}", na: str = "n/a") -> str:
    return fmt.format(x) if pd.notna(x) else na


def _beta_cell(beta: float, r2: float, max_abs: float) -> tuple:
    """(html, style) for a β vs Spot cell: leading beta plus muted R^2 span,
    diverging green/red background scaled to the table's max |beta|."""
    if pd.isna(beta):
        return "—", ""
    txt = f"{beta:+.2f}"
    if pd.notna(r2):
        txt += (f' <span style="color:#94a3b8;font-size:10px">'
                f'(R² {r2:.2f})</span>')
    style = ""
    if max_abs > 0:
        t = min(1.0, abs(beta) / max_abs)
        if beta >= 0:
            r, g, b = int(255 - 150 * t), 255, int(255 - 150 * t)
        else:
            r, g, b = 255, int(255 - 150 * t), int(255 - 150 * t)
        style = f' style="background:#{r:02x}{g:02x}{b:02x}"'
    return txt, style


def _with_dod(value: float, dod: float, fmt: str, dod_fmt: str, na: str = "—",
              sub: Optional[str] = None) -> str:
    """Leading value plus a small colored day-over-day change in parentheses,
    optionally with a muted second line (e.g. a maturity date) beneath.
    Returns raw HTML (the leading numeric text stays first so the table
    sorter's leading-number parse keeps numeric sort)."""
    base = html.escape(_fmt(value, fmt, na))
    if pd.notna(dod):
        color = "#059669" if dod > 0 else "#dc2626" if dod < 0 else "#64748b"
        base += (f' <span style="color:{color};font-size:10px">'
                 f'({dod:+{dod_fmt}})</span>')
    if sub:
        base += f'<br><span style="color:#94a3b8;font-size:10px">→ {html.escape(sub)}</span>'
    return base


def _maturity_map(latest: pd.Timestamp, cfg: PairCfg) -> Dict[int, str]:
    """Forward maturity date per tenor (0 = spot), keyed by tenor months.
    Uses the pair's FX settlement convention: spot = latest quote date + 2
    good business days on the joint currency holiday calendar, each tenor
    end = spot + nM modified-following (same helper as the daily-pips chart)."""
    dates = _forward_bucket_dates(latest, cfg)
    return {n: d.strftime("%Y-%m-%d") for n, d in enumerate(dates)}


def _summary_table_html(stats: Dict[str, Dict[str, float]],
                        mats: Optional[Dict[int, str]] = None) -> str:
    cols = ["Tenor", "Outright", "Fwd Points (pips)", "Ann. Carry (%, fwd buyer)",
            "Vol 20d (pips)", "β vs Spot",
            f"Min {Z_WINDOW}d (pips)", f"Median {Z_WINDOW}d (pips)",
            f"Max {Z_WINDOW}d (pips)", "Pctile Rank (%)", f"z{Z_WINDOW}d"]
    labels = ["Spot"] + [f"{n}M" for n in TENOR_MONTHS]
    max_abs_beta = max((abs(r["beta_spot"]) for r in stats.values()
                        if pd.notna(r["beta_spot"])), default=0.0)
    parts = ['<div class="table-wrap"><table class="data-table sortable-table"><thead><tr>']
    parts += [f"<th>{html.escape(c)}</th>" for c in cols]
    parts.append("</tr></thead><tbody>")
    for label in labels:
        row = stats[label]
        tenor_m = 0 if label == "Spot" else int(label[:-1])
        mat_sub = mats[tenor_m] if mats else None
        values = {
            "Tenor": html.escape(label),
            "Outright": _with_dod(row["latest"], row["outright_dod"], "{:.4f}", ".4f",
                                  sub=mat_sub),
            "Fwd Points (pips)": _with_dod(row["points"], row["points_dod"], "{:+.1f}", ".1f"),
            "Ann. Carry (%, fwd buyer)": html.escape(_fmt(row["carry_ann"], "{:+.2f}", "—")),
            "Vol 20d (pips)": html.escape(_fmt(row["vol_20d"], "{:.1f}", "—")),
            "β vs Spot": _beta_cell(row["beta_spot"], row["r2_spot"], max_abs_beta)[0],
            f"Min {Z_WINDOW}d (pips)": html.escape(_fmt(row["min_250d"], "{:+.1f}", "—")),
            f"Median {Z_WINDOW}d (pips)": html.escape(_fmt(row["median_250d"], "{:+.1f}", "—")),
            f"Max {Z_WINDOW}d (pips)": html.escape(_fmt(row["max_250d"], "{:+.1f}", "—")),
            "Pctile Rank (%)": html.escape(_fmt(row["pct_rank"], "{:.0f}", "—")),
            f"z{Z_WINDOW}d": html.escape(_fmt(row["z_250d"], "{:+.2f}", "—")),
        }
        parts.append("<tr>")
        for c in cols:
            style = ""
            if c == f"z{Z_WINDOW}d":
                color = _z_color(row["z_250d"])
                if color:
                    style = f' style="background:{color}"'
            elif c == "β vs Spot":
                style = _beta_cell(row["beta_spot"], row["r2_spot"], max_abs_beta)[1]
            elif c == "Tenor":
                style = ' style="font-weight:bold"'
            parts.append(f"<td{style}>{values[c]}</td>")
        parts.append("</tr>")
    parts.append("</tbody></table></div>")
    return "".join(parts)


# ---------------------------------------------------------------------------
# Curve spreads and flies (on forward points, pips)
# ---------------------------------------------------------------------------
def _pts(points: pd.DataFrame, n: int) -> pd.Series:
    return points[f"{n}M"]


def build_curve_structures(points: pd.DataFrame) -> "Dict[str, pd.Series]":
    """Curve spreads in two legs: 1M-spaced adjacent (2M-1M..12M-11M) and
    3M-spaced (4M-1M..12M-9M). The standard 6M-3M, 9M-6M, 12M-9M structures
    are part of the 3M leg, not duplicated."""
    structs: Dict[str, pd.Series] = {}
    for n in range(1, 12):
        structs[f"{n + 1}M-{n}M"] = _pts(points, n + 1) - _pts(points, n)
    for n in range(1, 10):
        structs[f"{n + 3}M-{n}M"] = _pts(points, n + 3) - _pts(points, n)
    return structs


CURVE_LEG = {
    **{f"{n + 1}M-{n}M": "1M" for n in range(1, 12)},
    **{f"{n + 3}M-{n}M": "3M" for n in range(1, 10)},
}


def curve_roll_map(curve_structs: "Dict[str, pd.Series]",
                   points: pd.DataFrame) -> Dict[str, float]:
    """1M roll-down per spread aM-bM: in one month it ages into
    (a-1)M-(b-1)M, so roll = spread(aM-bM) - spread((a-1)M-(b-1)M) using
    today's points (0M = spot with 0 points, so 2M-1M rolls against
    points(1M) - 0). Positive = earns roll for a long-spread position."""
    cur = {n: float(points[f"{n}M"].dropna().iloc[-1]) for n in TENOR_MONTHS}
    rolls: Dict[str, float] = {}
    for name in curve_structs:
        a, b = (int(x) for x in name.rstrip("M").split("M-"))
        shifted = cur.get(a - 1, 0.0) - cur.get(b - 1, 0.0)
        rolls[name] = (cur[a] - cur[b]) - shifted
    return rolls


def build_fly_structures(points: pd.DataFrame) -> "Dict[str, pd.Series]":
    """Flies in two legs: 1M-spaced (nM(n+1)M(n+2)M, n=1..10) and 3M-spaced
    (nM(n+3)M(n+6)M, n=1..6). Fly = 2*belly - wings. The standard 3M6M9M and
    6M9M12M structures are part of the 3M leg, not duplicated."""
    structs: Dict[str, pd.Series] = {}
    for n in range(1, 11):
        structs[f"{n}M{n + 1}M{n + 2}M"] = (
            2.0 * _pts(points, n + 1) - _pts(points, n) - _pts(points, n + 2)
        )
    for n in range(1, 7):
        structs[f"{n}M{n + 3}M{n + 6}M"] = (
            2.0 * _pts(points, n + 3) - _pts(points, n) - _pts(points, n + 6)
        )
    return structs


FLY_LEG = {
    **{f"{n}M{n + 1}M{n + 2}M": "1M" for n in range(1, 11)},
    **{f"{n}M{n + 3}M{n + 6}M": "3M" for n in range(1, 7)},
}


def build_structure_stats(structs: "Dict[str, pd.Series]",
                          spot: Optional[pd.Series] = None) -> Dict[str, Dict[str, float]]:
    """Current value plus 250d min/median/max, pctile rank, z, vol and
    (if spot is given) OLS beta vs spot per structure."""
    stats: Dict[str, Dict[str, float]] = {}
    for name, series in structs.items():
        s = series.dropna()
        recent = s.tail(Z_WINDOW)
        beta, r2 = _beta_spot(s, spot) if spot is not None else (np.nan, np.nan)
        stats[name] = {
            "latest": float(s.iloc[-1]),
            "dod": _dod(s),
            "min_250d": float(recent.min()),
            "median_250d": float(recent.median()),
            "max_250d": float(recent.max()),
            "pct_rank": _pct_rank(s, Z_WINDOW),
            "z_250d": _zscore(s, Z_WINDOW),
            "vol_20d": _daily_change_vol(s, 20),
            "beta_spot": beta,
            "r2_spot": r2,
        }
    return stats


def _structure_table_html(structs: "Dict[str, pd.Series]",
                          stats: Dict[str, Dict[str, float]],
                          leg_map: Optional[Dict[str, str]] = None,
                          roll_map: Optional[Dict[str, float]] = None,
                          mats: Optional[Dict[int, str]] = None) -> str:
    cols = (["Structure", "Leg"] if leg_map else ["Structure"]) + \
           ["Current (pips)", "Vol 20d (pips)", "β vs Spot"] + \
           (["Roll-down 1M (pips)"] if roll_map is not None else []) + \
           [f"Min {Z_WINDOW}d (pips)", f"Median {Z_WINDOW}d (pips)",
            f"Max {Z_WINDOW}d (pips)", "Pctile Rank (%)", f"z{Z_WINDOW}d"]
    max_abs_roll = max((abs(v) for v in roll_map.values() if pd.notna(v)),
                       default=0.0) if roll_map is not None else 0.0
    max_abs_beta = max((abs(r["beta_spot"]) for r in stats.values()
                        if pd.notna(r["beta_spot"])), default=0.0)
    parts = ['<div class="table-wrap"><table class="data-table sortable-table"><thead><tr>']
    parts += [f"<th>{html.escape(c)}</th>" for c in cols]
    parts.append("</tr></thead><tbody>")
    for name in structs:
        row = stats[name]
        mat_sub = None
        if mats:
            legs = [int(x) for x in re.findall(r"\d+", name)]
            mat_sub = " / ".join(mats[m] for m in legs)
        values = {
            "Structure": html.escape(name),
            "Leg": html.escape(leg_map[name]) if leg_map else "",
            "Current (pips)": _with_dod(row["latest"], row["dod"], "{:+.1f}", ".1f",
                                        sub=mat_sub),
            "Vol 20d (pips)": html.escape(_fmt(row["vol_20d"], "{:.1f}", "—")),
            "β vs Spot": _beta_cell(row["beta_spot"], row["r2_spot"], max_abs_beta)[0],
            "Roll-down 1M (pips)": html.escape(
                _fmt(roll_map[name], "{:+.1f}", "—") if roll_map is not None else ""),
            f"Min {Z_WINDOW}d (pips)": html.escape(_fmt(row["min_250d"], "{:+.1f}")),
            f"Median {Z_WINDOW}d (pips)": html.escape(_fmt(row["median_250d"], "{:+.1f}")),
            f"Max {Z_WINDOW}d (pips)": html.escape(_fmt(row["max_250d"], "{:+.1f}")),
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
            elif c == "β vs Spot":
                style = _beta_cell(row["beta_spot"], row["r2_spot"], max_abs_beta)[1]
            elif c == "Roll-down 1M (pips)" and roll_map is not None:
                roll = roll_map[name]
                if pd.notna(roll) and max_abs_roll > 0:
                    t = min(1.0, abs(roll) / max_abs_roll)
                    if roll >= 0:
                        r, g, b = int(255 - 150 * t), 255, int(255 - 150 * t)
                    else:
                        r, g, b = 255, int(255 - 150 * t), int(255 - 150 * t)
                    style = f' style="background:#{r:02x}{g:02x}{b:02x}"'
            elif c == "Structure":
                style = ' style="font-weight:bold"'
            parts.append(f"<td{style}>{values[c]}</td>")
        parts.append("</tr>")
    parts.append("</tbody></table></div>")
    return "".join(parts)


# ---------------------------------------------------------------------------
# Custom fly combo (fully client-side: a x FlyA + b x FlyB, modeled on
# mbs_rv_interactive.py's _custom_fly_combo_body, adapted to FX flies in pips)
# ---------------------------------------------------------------------------
def _custom_fly_combo_body(fly_structs: "Dict[str, pd.Series]") -> str:
    """Embed the fly series as JSON and render an interactive a×FlyA + b×FlyB tool."""
    import json as _json
    labels = list(fly_structs)
    dates = _xs(fly_structs[labels[0]].dropna().index)
    series = {}
    for name, s in fly_structs.items():
        s = s.dropna()
        series[name] = [None if pd.isna(v) else round(float(v), 4) for v in s]
    payload = _json.dumps({"dates": dates, "series": series}, separators=(",", ":"))

    def _options(selected: str) -> str:
        return "".join(
            f'<option value="{html.escape(lb)}"'
            + (" selected" if lb == selected else "")
            + f">{html.escape(lb)}</option>"
            for lb in labels
        )

    return f"""
<p class="view-subtitle">Combo = a &times; FlyA + b &times; FlyB, computed in the browser from the
forward-points fly series (2 &times; belly &minus; wings, pips). Default shows the
3M6M9M fly minus the 6M9M12M fly (front vs back curve spread).</p>
<script type="application/json" id="flycombo-data">{payload}</script>
<div class="flycombo-controls">
<label>Fly A <select id="flycombo-selA">{_options("3M6M9M")}</select></label>
<label>a <input id="flycombo-multA" type="number" step="0.1" value="1"></label>
<label>Fly B <select id="flycombo-selB">{_options("6M9M12M")}</select></label>
<label>b <input id="flycombo-multB" type="number" step="0.1" value="-1"></label>
<span class="flycombo-tabs">
<button type="button" id="flycombo-tabCombo" class="flycombo-tab active">Combo</button>
<button type="button" id="flycombo-tabLegs" class="flycombo-tab">Fly A &amp; Fly B</button>
</span>
</div>
<div id="flycombo-chart" class="chart"></div>
<div id="flycombo-legs" class="chart" style="display:none"></div>
<div id="flycombo-stats" class="flycombo-stats"></div>
<script>
(function(){{
const DATA=JSON.parse(document.getElementById('flycombo-data').textContent);
const dates=DATA.dates,S=DATA.series,n=dates.length;
const selA=document.getElementById('flycombo-selA'),selB=document.getElementById('flycombo-selB');
const mA=document.getElementById('flycombo-multA'),mB=document.getElementById('flycombo-multB');
const chartEl=document.getElementById('flycombo-chart'),legsEl=document.getElementById('flycombo-legs');
const statsEl=document.getElementById('flycombo-stats');
const tabC=document.getElementById('flycombo-tabCombo'),tabL=document.getElementById('flycombo-tabLegs');
function mult(el){{const v=parseFloat(el.value);return Number.isFinite(v)?v:1;}}
function comboSeries(){{
const a=mult(mA),b=mult(mB),fa=S[selA.value],fb=S[selB.value];
const x=[],y=[];
for(let i=0;i<n;i++){{const va=fa[i],vb=fb[i];if(va==null||vb==null)continue;x.push(dates[i]);y.push(a*va+b*vb);}}
return {{x:x,y:y,a:a,b:b}};
}}
function fmt(v,d){{return (v>=0?'+':'')+v.toFixed(d===undefined?1:d);}}
function stats(vals){{
const m=vals.length,latest=vals[m-1];
function chg(k){{return m>k?latest-vals[m-1-k]:null;}}
function zscore(arr){{const n=arr.length;if(n<2)return null;const mu=arr.reduce((s,v)=>s+v,0)/n;
const sd=Math.sqrt(arr.reduce((s,v)=>s+(v-mu)*(v-mu),0)/(n-1));return sd>0?(arr[n-1]-mu)/sd:null;}}
const z=zscore(vals.slice(Math.max(0,m-250)));
const zAll=zscore(vals);
let t='Latest: <b>'+latest.toFixed(1)+'</b> (pips)';
for(const k of [1,5,20]){{const c=chg(k);if(c!=null)t+=' &nbsp;|&nbsp; '+k+'d: '+fmt(c);}}
if(z!=null)t+=' &nbsp;|&nbsp; 250d z: '+fmt(z,2);
if(zAll!=null)t+=' &nbsp;|&nbsp; full-sample z: '+fmt(zAll,2);
t+=' &nbsp;|&nbsp; N = '+m.toLocaleString()+' obs';
return t;
}}
function comboLabel(c){{return c.a.toFixed(2)+' x '+selA.value+' + '+c.b.toFixed(2)+' x '+selB.value;}}
function update(){{
const c=comboSeries();
if(c.x.length===0){{statsEl.textContent='No overlapping observations for this pair.';return;}}
const latest=c.y[c.y.length-1];
Plotly.react(chartEl,[{{
x:c.x,y:c.y,mode:'lines',name:comboLabel(c)+': '+latest.toFixed(1),
line:{{color:'#174a6e',width:1.5}}
}}],{{
template:'plotly_white',height:560,margin:{{l:60,r:40,t:60,b:50}},
title:{{text:'Custom Fly Combo: '+comboLabel(c)+' (pips)',x:0.02,xanchor:'left',font:{{size:15}}}},
yaxis:{{title:'Combo (pips)',zeroline:true,zerolinecolor:'#64748b',zerolinewidth:1}},
showlegend:true,legend:{{font:{{size:11}}}}
}},{{responsive:true,displaylogo:false}});
statsEl.innerHTML=stats(c.y);
if(legsEl.style.display!=='none')updateLegs(c);
}}
function updateLegs(c){{
const fa=S[selA.value],fb=S[selB.value];
function leg(f){{const x=[],y=[];for(let i=0;i<n;i++){{if(f[i]!=null){{x.push(dates[i]);y.push(f[i]);}}}}return {{x:x,y:y}};}}
const la=leg(fa),lb=leg(fb);
Plotly.react(legsEl,[
{{x:la.x,y:la.y,mode:'lines',name:c.a.toFixed(2)+' x '+selA.value+': '+(c.a*la.y[la.y.length-1]).toFixed(1),line:{{color:'#2563eb',width:1.4}}}},
{{x:lb.x,y:lb.y,mode:'lines',name:c.b.toFixed(2)+' x '+selB.value+': '+(c.b*lb.y[lb.y.length-1]).toFixed(1),line:{{color:'#dc2626',width:1.4}}}}
],{{
template:'plotly_white',height:560,margin:{{l:60,r:40,t:60,b:50}},
title:{{text:'Combo legs (multiplied): a x FlyA and b x FlyB (pips)',x:0.02,xanchor:'left',font:{{size:15}}}},
yaxis:{{title:'pips',zeroline:true,zerolinecolor:'#64748b',zerolinewidth:1}},
showlegend:true,legend:{{font:{{size:11}}}}
}},{{responsive:true,displaylogo:false}});
}}
tabC.addEventListener('click',()=>{{chartEl.style.display='';legsEl.style.display='none';tabC.classList.add('active');tabL.classList.remove('active');update();}});
tabL.addEventListener('click',()=>{{chartEl.style.display='none';legsEl.style.display='';tabL.classList.add('active');tabC.classList.remove('active');update();}});
[selA,selB,mA,mB].forEach(el=>{{el.addEventListener('change',update);el.addEventListener('input',update);}});
update();
}})();
</script>
"""



_HKD_BACKTEST_JS = r"""
(() => {
    const byId = id => document.getElementById('hkd-bt-' + id);
    const {rows, pipScale, asOf, tenors} = JSON.parse(byId('data').textContent);
    const observations = Object.entries(rows);
    const controls = ['buy', 'sell', 'mode', 'notional', 'entry'].map(byId);
    const [buy, sell, mode, notional, entry] = controls;
    const spotByValueDate = new Map();
    for (const [date, row] of observations) {
        spotByValueDate.set(row.dates[0], {date, rate: row.rates[0]});
    }

    function forwardAt(row, date) {
        const index = row.dates.findIndex(day => day >= date);
        if (index < 0 || date < row.dates[0]) return null;
        if (row.dates[index] === date) return row.rates[index];
        const [left, right] = row.rates.slice(index - 1, index + 1);
        if (left === null || right === null) return null;
        const start = Date.parse(row.dates[index - 1]);
        const weight = (Date.parse(date) - start) / (Date.parse(row.dates[index]) - start);
        return left + weight * (right - left);
    }

    function evaluate(date, row, legs, hold) {
        const exit = rows[row.exit];
        if (legs[0] === legs[1] || (!hold && !exit)) return null;
        const details = legs.map((tenor, i) => {
            const settlement = row.dates[tenor];
            const entryRate = row.rates[tenor];
            const settled = hold || settlement <= row.exit;
            const spot = settled && spotByValueDate.get(settlement);
            const rateDate = settled ? spot?.date : row.exit;
            const exitRate = settled ? spot?.rate : forwardAt(exit, settlement);
            if (entryRate == null || exitRate == null || (hold && settlement > asOf)) return null;
            const pips = (i === 0 ? 1 : -1) * (exitRate - entryRate) / pipScale;
            return {settlement, entryRate, rateDate, exitRate, settled, pips};
        });
        if (details.some(leg => leg === null)) return null;
        return {date, spot: row.dates[0], details, pnl: details[0].pips + details[1].pips};
    }

    const number = (value, decimals) => value.toLocaleString('en-US', {
        minimumFractionDigits: decimals, maximumFractionDigits: decimals
    });

    function backtest(buyTenor, sellTenor, hold) {
        const legs = [buyTenor, sellTenor];
        return observations.map(([date, row]) => evaluate(date, row, legs, hold)).filter(Boolean);
    }

    function summarize(results) {
        let total = 0;
        let peak = 0;
        let drawdown = 0;
        let wins = 0;
        for (const {pnl} of results) {
            total += pnl;
            peak = Math.max(peak, total);
            drawdown = Math.max(drawdown, peak - total);
            if (pnl > 0) wins++;
        }
        return {total, drawdown, mean: total / results.length, winPct: wins / results.length * 100};
    }

    function showSummary() {
        tenors.slice(1).forEach((sellTenor, index) => {
            const buyTenor = tenors[index];
            const results = backtest(buyTenor, sellTenor, false);
            const stats = summarize(results);
            const fmt = (value, digits) => results.length ? number(value, digits) : '—';
            const values = [
                buyTenor + 'M×' + sellTenor + 'M',
                number(results.length, 0),
                fmt(stats.mean, 2),
                results.length ? number(stats.winPct, 1) + '%' : '—',
                fmt(stats.drawdown, 2),
                stats.drawdown > 0 ? number(stats.total / stats.drawdown, 2) : '—'
            ];
            const row = byId('summary').insertRow();
            for (const value of values) row.insertCell().textContent = value;
        });
    }

    let trades = [];

    function showTrade() {
        const trade = trades[Number(entry.value)];
        const size = notional.valueAsNumber;
        byId('details').replaceChildren();
        if (!trade) {
            byId('trade').textContent = '';
            return;
        }
        const hkd = size > 0 ? ' · HKD ' + number(trade.pnl * pipScale * size, 2) : '';
        byId('trade').textContent = 'Entry spot date ' + trade.spot
            + ' · Total P&L ' + number(trade.pnl, 2) + ' pips' + hkd;
        trade.details.forEach((leg, i) => {
            const row = byId('details').insertRow();
            for (const value of [
                i === 0 ? 'Buy USD' : 'Sell USD', leg.settlement, number(leg.entryRate, 5),
                leg.rateDate, leg.settled ? 'Settlement spot' : 'Same-date forward closeout',
                number(leg.exitRate, 5), number(leg.pips, 2)
            ]) row.insertCell().textContent = value;
        });
    }

    function update() {
        const selectedDate = entry.selectedOptions[0]?.textContent;
        trades = backtest(Number(buy.value), Number(sell.value), mode.value === 'settlement');
        entry.replaceChildren(...trades.map((trade, i) => new Option(trade.date, i)));
        const selected = trades.findIndex(trade => trade.date === selectedDate);
        entry.selectedIndex = selected >= 0 ? selected : trades.length - 1;
        entry.disabled = !trades.length;
        const stats = byId('stats');
        if (trades.length) {
            const {mean, winPct} = summarize(trades);
            stats.textContent = trades.length + ' overlapping entries · Mean '
                + number(mean, 2) + ' pips · Positive ' + number(winPct, 1) + '%';
        } else {
            stats.textContent = buy.value === sell.value ? 'Choose two different tenors.'
                : 'No completed entries with quotes for both legs.';
        }
        Plotly.react(byId('chart'), [{
            x: trades.map(trade => trade.date), y: trades.map(trade => trade.pnl),
            type: 'scatter', mode: 'lines', line: {color: '#174a6e'},
            hovertemplate: '%{x|%Y-%m-%d} · %{y:.2f} pips<extra></extra>'
        }], {
            height: 390, margin: {l: 60, r: 30, t: 20, b: 55},
            xaxis: {title: 'Entry trade date', type: 'date'},
            yaxis: {title: 'P&L (pips)', zerolinecolor: '#64748b'}
        }, {responsive: true, displaylogo: false});
        showTrade();
    }

    [buy, sell, mode].forEach(control => control.addEventListener('change', update));
    notional.addEventListener('input', showTrade);
    entry.addEventListener('change', showTrade);
    showSummary();
    update();
})();
"""


def _hkd_backtest_section(outrights: pd.DataFrame, cfg: PairCfg) -> str:
    if cfg.key != "USDHKD":
        return ""

    def options(default: int) -> str:
        return "".join(
            f'<option value="{n}"{" selected" if n == default else ""}>{n}M</option>'
            for n in TENOR_MONTHS
        )

    payload = json.dumps({**_hkd_backtest_payload(outrights, cfg), "tenors": TENOR_MONTHS},
                         separators=(",", ":"))
    return f"""
<section class="section" id="usdhkd-backtest">
<h2>USD/HKD Forward Backtest</h2>
<h3>Adjacent tenor spreads · 1M close</h3>
<div class="table-wrap"><table class="data-table">
<thead><tr><th>Buy × sell</th><th>Trades</th><th>Mean P&amp;L (pips)</th><th>Win ratio</th>
<th>Max drawdown (pips)</th><th>Total P&amp;L / max drawdown</th></tr></thead>
<tbody id="hkd-bt-summary"></tbody>
</table></div>
<p class="note">Win ratio is the share of trades with positive P&amp;L. Drawdown is the largest peak-to-trough
decline in cumulative closed-trade P&amp;L, starting from zero. The trades can overlap.</p>
<div class="flycombo-controls">
<label>Buy USD <select id="hkd-bt-buy">{options(6)}</select></label>
<label>Sell USD <select id="hkd-bt-sell">{options(7)}</select></label>
<label>Exit <select id="hkd-bt-mode">
<option value="close">Close after 1 month</option>
<option value="settlement">Hold to both settlements</option>
</select></label>
<label>USD per leg <input id="hkd-bt-notional" type="number" min="1" value="1000000" style="width:110px"></label>
</div>
<p id="hkd-bt-stats" aria-live="polite"></p>
<div id="hkd-bt-chart" class="chart"></div>
<div class="flycombo-controls"><label>Inspect entry <select id="hkd-bt-entry"></select></label>
<span id="hkd-bt-trade" aria-live="polite"></span></div>
<div class="table-wrap"><table class="data-table">
<thead><tr><th>Leg</th><th>Settlement</th><th>Entry outright</th><th>Exit quote date</th>
<th>Exit benchmark</th><th>Exit outright</th><th>P&amp;L (pips)</th></tr></thead>
<tbody id="hkd-bt-details"></tbody>
</table></div>
<p class="note">Entries use Bloomberg historical spot and forward points on common U.S. and Hong Kong business days. Spot advances two weekdays
and rolls to a common U.S. and Hong Kong settlement day. Contract dates are counted from spot using
modified following with month-end preservation. The one-month exit is measured from the entry trade date
and uses modified following. Live legs close against the original settlement date by linear interpolation
between adjacent quoted maturities, including spot. Settled legs use the historical spot quote
with the same value date. The settlement view sums the two spot-offset leg P&amp;Ls.
Missing quotes and out-of-range dates are skipped. Figures exclude discounting, funding and execution costs.</p>
<script type="application/json" id="hkd-bt-data">{payload}</script>
<script>{_HKD_BACKTEST_JS}</script>
</section>
"""


_CSS = """
:root{--ink:#17202a;--muted:#64748b;--line:#d9e2ec;--panel:#fff;--bg:#eef2f6;--accent:#174a6e}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.45 Arial,sans-serif}
.header{position:sticky;top:0;z-index:100;background:#102b3c;color:#e7f0f5;padding:10px 18px;
box-shadow:0 2px 8px rgba(15,23,42,.25)}
.header .tb-title{font-size:16px;font-weight:bold}
.header .tb-sub{font-size:12px;color:#b9cad5;margin-top:2px}
main{padding:20px;max-width:1500px;margin:0 auto}
.section{background:var(--panel);border:1px solid var(--line);border-radius:10px;
box-shadow:0 3px 12px rgba(15,23,42,.06);padding:16px 18px;margin-bottom:20px}
.section h2{font-size:17px;margin:2px 0 12px;color:var(--accent)}
.chart{width:100%;margin-bottom:18px}
.table-wrap{overflow:auto;border:1px solid var(--line);border-radius:6px;margin-bottom:12px}
.table-tools{display:flex;gap:8px;align-items:center;margin:2px 0 6px;font-size:12px}
.table-tools input[type=search]{padding:5px 8px;border:1px solid #b6c5cf;border-radius:6px;font-size:12px;min-width:180px}
.table-tools button{border:1px solid #b6c5cf;background:#fff;padding:5px 10px;border-radius:6px;cursor:pointer;font-size:12px}
.table-count{color:var(--muted)}
.data-table{border-collapse:collapse;font-size:12px;min-width:100%}
.data-table th{background:#40466e;color:#fff;padding:5px 8px;font-weight:bold;text-align:center;white-space:nowrap}
.sortable-table th{cursor:pointer;user-select:none}
.sortable-table th.sort-asc::after{content:" ▲";font-size:9px}
.sortable-table th.sort-desc::after{content:" ▼";font-size:9px}
.data-table td{border:1px solid #e2e8f0;padding:4px 8px;text-align:center;white-space:nowrap}
.note{font-size:12px;color:var(--muted);font-style:italic}
.view-subtitle{font-size:12px;color:var(--muted);margin:2px 0 10px}
.flycombo-controls{display:flex;gap:12px;align-items:center;flex-wrap:wrap;margin:2px 0 10px;font-size:13px}
.flycombo-controls select,.flycombo-controls input{padding:5px 8px;border:1px solid #b6c5cf;border-radius:6px;font-size:13px}
.flycombo-controls input{width:70px}
.flycombo-tabs{display:inline-flex;gap:6px}
.flycombo-tab{border:1px solid #b6c5cf;background:#fff;padding:5px 10px;border-radius:6px;cursor:pointer;font-size:12px}
.flycombo-tab.active{background:#40466e;color:#fff;border-color:#40466e}
.flycombo-stats{font-size:12px;color:var(--muted);margin:6px 0 0}
.dropdown-bar{margin:2px 0 14px;font-size:13px}
.dropdown-bar select{padding:6px 8px;border:1px solid #b6c5cf;border-radius:6px;font-size:13px;min-width:180px;background:#fff}
@media print{.header{position:static}.section{break-after:page}}
"""

_JS = r"""
const FIGS={};
document.querySelectorAll('script.plotly-fig').forEach(s=>{FIGS[s.dataset.target]=s.textContent;});
function renderChart(id){const el=document.getElementById(id);if(!el||el.dataset.rendered||!FIGS[id])return;const f=JSON.parse(FIGS[id]);el.dataset.rendered="1";Plotly.newPlot(el,f.data,f.layout,{responsive:true,displaylogo:false});}
function renderBlock(block){if(!block)return;block.querySelectorAll('.chart').forEach(el=>renderChart(el.id));}
function showStruct(group,slug){
document.querySelectorAll('.struct-block[data-group="'+group+'"]').forEach(bl=>{
const on=bl.dataset.struct===slug;bl.style.display=on?'':'none';if(on)renderBlock(bl);
});
}
document.querySelectorAll('select.struct-select').forEach(sel=>{
sel.addEventListener('change',()=>showStruct(sel.dataset.group,sel.value));
showStruct(sel.dataset.group,sel.value);
});
document.querySelectorAll('.chart-always').forEach(el=>renderChart(el.id));
function cellValue(cell){const text=cell.textContent.trim().replace(/,/g,'');if(text===''||text==='—'||text==='N.A.'||text==='n/a')return {blank:true,num:false,value:''};const lead=text.match(/^[-+]?\d*\.?\d+/);if(lead)return {blank:false,num:true,value:Number(lead[0])};const n=Number(text.replace(/(%|bp)$/,''));return Number.isFinite(n)?{blank:false,num:true,value:n}:{blank:false,num:false,value:text.toLowerCase()};}
function csvCell(value){return '"'+value.replace(/"/g,'""')+'"';}
document.querySelectorAll('.sortable-table').forEach((table)=>{
const wrap=table.closest('.table-wrap');if(!wrap)return;const rows=[...table.tBodies[0].rows];const tools=document.createElement('div');tools.className='table-tools';
const search=document.createElement('input');search.type='search';search.placeholder='Filter this table';search.setAttribute('aria-label','Filter this table');
const reset=document.createElement('button');reset.type='button';reset.textContent='Reset sort';
const csv=document.createElement('button');csv.type='button';csv.textContent='Download CSV';
const count=document.createElement('span');count.className='table-count';tools.append(search,reset,csv,count);wrap.parentNode.insertBefore(tools,wrap);
const refresh=()=>{let shown=0;rows.forEach(row=>{if(row.style.display!=='none')shown++;});count.textContent=`${shown} of ${rows.length} rows`;};refresh();
search.addEventListener('input',()=>{const q=search.value.trim().toLowerCase();rows.forEach(row=>{row.style.display=(!q||row.textContent.toLowerCase().includes(q))?'':'none';});refresh();});
table.querySelectorAll('th').forEach((th,col)=>th.addEventListener('click',()=>{const asc=!th.classList.contains('sort-asc');table.querySelectorAll('th').forEach(h=>h.classList.remove('sort-asc','sort-desc'));th.classList.add(asc?'sort-asc':'sort-desc');const sorted=[...rows].sort((a,b)=>{const av=cellValue(a.cells[col]),bv=cellValue(b.cells[col]);if(av.blank!==bv.blank)return av.blank?1:-1;let c;if(av.num&&bv.num)c=av.value-bv.value;else c=String(av.value).localeCompare(String(bv.value));return asc?c:-c;});sorted.forEach(row=>table.tBodies[0].appendChild(row));}));
reset.addEventListener('click',()=>{rows.forEach(row=>table.tBodies[0].appendChild(row));table.querySelectorAll('th').forEach(h=>h.classList.remove('sort-asc','sort-desc'));});
csv.addEventListener('click',()=>{const lines=[];lines.push([...table.tHead.rows[0].cells].map(c=>csvCell(c.textContent.trim())).join(','));[...table.tBodies[0].rows].filter(r=>r.style.display!=='none').forEach(r=>lines.push([...r.cells].map(c=>csvCell(c.textContent.trim())).join(',')));const blob=new Blob([lines.join('\\n')],{type:'text/csv;charset=utf-8'});const a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download='fx-forward-monitor.csv';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000);});
});
"""


class _ReportBuilder:
    """Collects figures as JSON and emits self-contained HTML blocks."""

    def __init__(self) -> None:
        self._fig_count = 0

    def fig_block(self, fig: go.Figure, always: bool = False) -> str:
        self._fig_count += 1
        fid = f"fig-{self._fig_count:03d}"
        fig_json = pio.to_json(fig).replace("</", "<\\/")
        cls = "chart chart-always" if always else "chart"
        return (
            f'<div class="{cls}" id="{fid}"></div>'
            f'<script type="application/json" class="plotly-fig" data-target="{fid}">'
            f"{fig_json}</script>"
        )


def build_html(cfg: PairCfg, hist: pd.DataFrame, outrights: pd.DataFrame,
               points: pd.DataFrame,
               stats: Dict[str, Dict[str, float]],
               curve_structs: "Dict[str, pd.Series]",
               fly_structs: "Dict[str, pd.Series]",
               report_path: Path) -> Path:
    builder = _ReportBuilder()
    as_of = outrights.index[-1].date()
    mats = _maturity_map(pd.Timestamp(as_of), cfg)

    def _fixing_section() -> str:
        """Fixing minus spot (pips) for pairs with a fixing in extra_tickers."""
        if not cfg.extra_tickers:
            return ""
        fix_ticker = cfg.extra_tickers[0]
        if fix_ticker not in hist.columns or hist[fix_ticker].dropna().empty:
            return ""
        diff = (hist[fix_ticker] - hist[cfg.spot_ticker]).dropna() / cfg.pip_scale
        if len(diff) < MIN_OBS:
            return ""
        fig = fig_history("Fix − Spot", diff, "pips", "+.1f",
                          what=f"{fix_ticker} − {cfg.key} Spot", pair=cfg.pair)
        return (
            f'<section class="section"><h2>Fixing vs Spot - {html.escape(fix_ticker)} minus {html.escape(cfg.key)}</h2>'
            + builder.fig_block(fig, always=True)
            + f'<p class="note">{html.escape(fix_ticker)} (daily official fixing) minus '
              f"{html.escape(cfg.key)} spot, in pips; positive = fixing set above "
              "spot (fixing weaker than the market). Shown with rolling "
              f"{Z_WINDOW}d mean ±1σ/±2σ bands.</p></section>"
        )

    quote_note_html = f'<p class="note">{html.escape(cfg.quote_note)}</p>' if cfg.quote_note else ""
    summary_section = (
        f'<section class="section"><h2>Summary - {html.escape(cfg.pair)} Spot and Forward Points</h2>'
        + _summary_table_html(stats, mats=mats)
        + f'<p class="note">Outright = spot + points × {cfg.pip_scale:g}. '
          f"Negative points = {cfg.terms} forward premium ({cfg.pair} forward below "
          f"spot), i.e. implied {cfg.base} rate above {cfg.terms} rate over the "
          "tenor (positive points: the reverse). Ann. Carry (%, fwd buyer) = "
          "(spot − outright)/spot annualized: positive = buying the forward earns "
          "this annualized roll if spot is unchanged; equals the "
          f"{cfg.base}−{cfg.terms} rate differential. Range stats, percentile rank and "
          f"z-score are computed on the forward-points (pips) series vs the trailing "
          f"{Z_WINDOW} trading days; z capped at ±3 for coloring. Vol 20d (pips) = "
          "std of daily point changes over the trailing 20 trading days. "
          f"β vs Spot = OLS slope of daily points changes (pips) on daily "
          f"spot-outright changes over the trailing {Z_WINDOW} trading days, with "
          "R² shown small: how many pips the points move per 1 outright unit of "
          "spot move (per 0.01: divide by 100). Small for pegged pairs (HKD), "
          "meaningful for floating pairs. The Spot row has no "
          "points series, so its range stats are dashed out (its outright is shown "
          "for reference only). The → date beneath each outright is the forward "
          "maturity, calculated from the T+2 spot value date using the pair's settlement rules.</p>"
        + quote_note_html
        + "</section>"
    )

    curve_section = (
        '<section class="section"><h2>Forward Points Curve vs 250d Range</h2>'
        + builder.fig_block(fig_forward_curve(points, cfg), always=True)
        + "</section>"
    )

    def _history_dropdown(group: str, series_map: "Dict[str, pd.Series]",
                          default: str, title_prefix: str, unit: str = "pips",
                          fmt: str = "+.1f", show_spot: bool = True) -> str:
        options = "".join(
            f'<option value="{html.escape(name)}"{" selected" if name == default else ""}>'
            f"{html.escape(name)}</option>"
            for name in series_map
        )
        block_parts = []
        for name, series in series_map.items():
            hidden = "" if name == default else ' style="display:none"'
            fig = fig_history(
                name, series, unit, fmt,
                what=f"{title_prefix} {name}", pair=cfg.pair,
                spot=outrights["Spot"] if show_spot else None,
            )
            block_parts.append(
                f'<div class="struct-block" data-group="{group}" data-struct="{html.escape(name)}"{hidden}>'
                f"{builder.fig_block(fig)}"
                f"</div>"
            )
        return (
            f'<div class="dropdown-bar"><label>Structure: '
            f'<select class="struct-select" data-group="{group}">{options}</select></label></div>'
            + "".join(block_parts)
        )

    steps = _daily_step_history(points, cfg)
    differences = {
        f"{first}×{second}": steps[first] - steps[second]
        for first, second in zip(steps.columns, steps.columns[1:])
    }
    daily_pips_section = (
        '<section class="section" id="daily-forward-points"><h2>Implied Daily Forward Points (Step Function)</h2>'
        + builder.fig_block(fig_daily_pips(points, cfg), always=True)
        + '<p class="note">Each step shows the implied daily accrual of forward '
          "points inside that bucket over actual FX settlement dates. "
          "Step height = (points(nM) − points((n−1)M)) / actual calendar days in "
          "the bucket; hover shows each bucket's exact dates and length. A step "
          "above/below the dashed 250d-median step means that segment of the "
          "curve is accreting points faster/slower than usual.</p>"
        + _adjacent_step_table(steps, pd.DataFrame(differences))
        + _history_dropdown("adjacent-steps", differences, "6M×7M", "Adjacent step difference",
                            unit="pips/day", fmt="+.3f", show_spot=False)
        + "</section>"
    )

    # Tenor history section (points per tenor; Spot shows the outright)
    tenor_labels = ["Spot"] + [f"{n}M" for n in TENOR_MONTHS]
    options = "".join(
        f'<option value="{lbl}"{" selected" if lbl == "12M" else ""}>{lbl}</option>'
        for lbl in tenor_labels
    )
    block_parts = []
    for lbl in tenor_labels:
        hidden = "" if lbl == "12M" else ' style="display:none"'
        if lbl == "Spot":
            fig = fig_history(lbl, outrights["Spot"], f"{cfg.pair} spot", ".4f",
                              pair=cfg.pair)
        else:
            fig = fig_history(lbl, points[lbl], "Forward points (pips)", "+.1f",
                              pair=cfg.pair)
        block_parts.append(
            f'<div class="struct-block" data-group="tenor" data-struct="{lbl}"{hidden}>'
            f"{builder.fig_block(fig)}"
            f"</div>"
        )
    history_section = (
        '<section class="section"><h2>Forward Points History vs Rolling 250d Bands</h2>'
        f'<div class="dropdown-bar"><label>Tenor: '
        f'<select class="struct-select" data-group="tenor">{options}</select></label></div>'
        + "".join(block_parts)
        + '<p class="note">Per-tenor history is shown in forward points (pips) with '
          f"rolling {Z_WINDOW}d mean ±1σ/±2σ bands; the Spot entry shows the spot "
          "outright itself (no points series exists for spot).</p></section>"
    )

    # Curve spreads section
    curve_stats = build_structure_stats(curve_structs, spot=outrights["Spot"])
    curve_rolls = curve_roll_map(curve_structs, points)
    spread_section = (
        '<section class="section"><h2>Forward Curve — Spreads (points, pips)</h2>'
        + _structure_table_html(curve_structs, curve_stats, leg_map=CURVE_LEG,
                                roll_map=curve_rolls, mats=mats)
        + _history_dropdown("curve", curve_structs, "2M-1M", "Curve Spread")
        + '<p class="note">Spread aM-bM = pts(aM) − pts(bM). A negative spread '
          "means the curve is inverted (more negative points at longer tenors). "
          "Leg \"1M\" = 11 adjacent monthly spreads (2M-1M..12M-11M); leg \"3M\" = "
          "nine 3-month-spaced spreads (4M-1M..12M-9M), which includes the "
          "standard 6M-3M, 9M-6M and 12M-9M structures. Vol 20d (pips) = std of "
          f"daily spread changes over the trailing 20 trading days. β vs Spot = "
          f"OLS slope of daily spread changes (pips) on daily spot-outright "
          f"changes over the trailing {Z_WINDOW} trading days (R² shown small): "
          "how many pips the spread moves per 1 unit of spot. "
          "Roll-down 1M (pips) = current spread minus today's value of the "
          "spread it ages into in one month, aM-bM → (a−1)M-(b−1)M, computed "
          "on today's points with 0M = spot (0 points); positive = earns roll "
          "for a long-spread position. The → line beneath each current value "
          "shows the maturity of each leg, left to right in the order of the "
          "structure name (T+2 spot + tenor, modified-following, joint "
          "currency calendar).</p></section>"
    )

    # Flies section
    fly_stats = build_structure_stats(fly_structs, spot=outrights["Spot"])
    fly_section = (
        '<section class="section"><h2>Forward Flies (points, pips)</h2>'
        + _structure_table_html(fly_structs, fly_stats, leg_map=FLY_LEG, mats=mats)
        + _history_dropdown("fly", fly_structs, "1M2M3M", "Fly")
        + '<p class="note">Fly aMbMcM = 2×pts(bM) − pts(aM) − pts(cM); a positive '
          "fly means the belly tenor's points are rich (less negative) vs the "
          "wings. Leg \"1M\" = ten monthly flies (1M2M3M..10M11M12M); leg \"3M\" = "
          "six 3-month-spaced flies (1M4M7M..6M9M12M), which includes the "
          "standard 3M6M9M and 6M9M12M structures. Vol 20d (pips) = std of "
          "daily fly changes over the trailing 20 trading days. β vs Spot = "
          f"OLS slope of daily fly changes (pips) on daily spot-outright "
          f"changes over the trailing {Z_WINDOW} trading days (R² shown small): "
          "how many pips the fly moves per 1 unit of spot. The → line "
          "beneath each current value shows the maturity of each leg, left to "
          "right in the order of the structure name (T+2 spot + tenor, "
          "modified-following, joint currency calendar).</p></section>"
    )

    # Custom fly combo section (client-side a*FlyA + b*FlyB tool)
    combo_section = (
        '<section class="section"><h2>Custom Fly Combo (points, pips)</h2>'
        + _custom_fly_combo_body(fly_structs)
        + "</section>"
    )

    fixing_section = _fixing_section()
    spot_tech_section = _spot_technicals_section(cfg, outrights, builder)

    document = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(cfg.title)}</title>
<script>{get_plotlyjs()}</script>
<style>{_CSS}</style>
</head>
<body>
<nav class="header"><div class="tb-title">{html.escape(cfg.title)}</div>
<div class="tb-sub">as of {as_of}  |  {html.escape(cfg.methodology)}</div></nav>
<main>
{summary_section}
{_hkd_backtest_section(outrights, cfg)}
{fixing_section}
{curve_section}
{daily_pips_section}
{spot_tech_section}
{history_section}
{spread_section}
{fly_section}
{combo_section}
</main>
<script>{_JS}</script>
</body></html>"""
    report_path.write_text(document, encoding="utf-8")
    return report_path


# ---------------------------------------------------------------------------
# Console output
# ---------------------------------------------------------------------------
def print_console_summary(cfg: PairCfg, outrights: pd.DataFrame,
                          stats: Dict[str, Dict[str, float]],
                          report_path: Path) -> None:
    labels = ["Spot"] + [f"{n}M" for n in TENOR_MONTHS]
    print("\n" + "=" * 96)
    print(f"{cfg.title} - summary (as of {outrights.index[-1].date()})")
    print("=" * 96)
    header = (f"{'Tenor':<7}{'Outright':>10}{'Points':>9}{'Carry%':>8}{'Vol20':>7}"
              f"{'Min250':>10}{'Med250':>10}{'Max250':>10}{'Pctile':>8}{'z250':>7}")
    print(header)
    print("-" * len(header))
    for lbl in labels:
        r = stats[lbl]
        print(
            f"{lbl:<7}{_fmt(r['latest']):>10}"
            f"{_fmt(r['points'], '{:+.1f}', '—'):>9}"
            f"{_fmt(r['carry_ann'], '{:+.2f}', '—'):>8}"
            f"{_fmt(r['vol_20d'], '{:.1f}', '—'):>7}"
            f"{_fmt(r['min_250d'], '{:+.1f}', '—'):>10}"
            f"{_fmt(r['median_250d'], '{:+.1f}', '—'):>10}"
            f"{_fmt(r['max_250d'], '{:+.1f}', '—'):>10}"
            f"{_fmt(r['pct_rank'], '{:.0f}', '—'):>8}"
            f"{_fmt(r['z_250d'], '{:+.2f}', '—'):>7}"
        )
    r12 = stats["12M"]
    print("\nHeadline:")
    print(f"  Spot {cfg.key}: {stats['Spot']['latest']:.4f}")
    print(f"  12M points: {r12['points']:+.1f} pips  "
          f"(250d range {r12['min_250d']:+.1f} to {r12['max_250d']:+.1f}, "
          f"median {r12['median_250d']:+.1f}, "
          f"pctile {_fmt(r12['pct_rank'], '{:.0f}')}%, z {_fmt(r12['z_250d'], '{:+.2f}')})")
    print(f"\nHTML report saved to: {report_path}")
    print("=" * 96)


def _print_structure_summary(title: str, structs: "Dict[str, pd.Series]") -> None:
    stats = build_structure_stats(structs)
    print(f"\n{title}:")
    for name, r in stats.items():
        print(f"  {name:<9} current {r['latest']:+8.1f} pips  "
              f"vol20 {_fmt(r['vol_20d'], '{:.1f}'):>5}  "
              f"(250d range {r['min_250d']:+.1f} to {r['max_250d']:+.1f}, "
              f"median {r['median_250d']:+.1f}, "
              f"pctile {_fmt(r['pct_rank'], '{:.0f}')}%, "
              f"z {_fmt(r['z_250d'], '{:+.2f}')})")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def headline(cfg: PairCfg, outrights: pd.DataFrame, points: pd.DataFrame,
             stats: Dict[str, Dict[str, float]],
             curve_structs: "Dict[str, pd.Series]",
             fly_structs: "Dict[str, pd.Series]") -> str:
    """One-line headline: spot, 12M carry, most stretched structure by |z|."""
    spot = stats["Spot"]["latest"]
    carry12 = stats["12M"]["carry_ann"]
    structs = {**build_structure_stats(curve_structs), **build_structure_stats(fly_structs)}
    tenor_z = {f"{n}M points": stats[f"{n}M"]["z_250d"] for n in TENOR_MONTHS}
    all_z = {**tenor_z, **{k: v["z_250d"] for k, v in structs.items()}}
    all_z = {k: v for k, v in all_z.items() if pd.notna(v)}
    worst = max(all_z, key=lambda k: abs(all_z[k])) if all_z else None
    txt = (f"{cfg.pair}: spot {spot:.4f} | 12M carry (fwd buyer) {carry12:+.2f}%")
    if worst:
        txt += f" | most stretched: {worst} z {all_z[worst]:+.2f}"
    return txt


def run_pair(cfg: PairCfg, offline: bool = False) -> Path:
    hist = load_history(cfg, offline=offline)
    outrights = build_outrights(hist, cfg)
    if len(outrights) < MIN_OBS:
        raise RuntimeError(f"Only {len(outrights)} fully populated rows; need {MIN_OBS}.")

    print("Computing summary statistics...")
    points = build_points(hist, cfg)
    stats = build_stats(outrights, points, cfg)
    curve_structs = build_curve_structures(points)
    fly_structs = build_fly_structures(points)

    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    as_of = outrights.index[-1].strftime("%Y%m%d")
    report_path = cfg.output_dir / f"{cfg.key}_Forward_Monitor_{as_of}.html"

    print("Building interactive HTML report...")
    build_html(cfg, hist, outrights, points, stats, curve_structs, fly_structs,
               report_path)

    print_console_summary(cfg, outrights, stats, report_path)
    _print_structure_summary("Curve spreads (standard)",
                             {k: curve_structs[k] for k in ("6M-3M", "9M-6M", "12M-9M")})
    _print_structure_summary("Flies (standard)",
                             {k: fly_structs[k] for k in ("3M6M9M", "6M9M12M")})
    print("HEADLINE: " + headline(cfg, outrights, points, stats,
                                  curve_structs, fly_structs))
    print("=" * 96)
    return report_path


def main(argv: Optional[List[str]] = None) -> List[Path]:
    argv = list(sys.argv[1:] if argv is None else argv)
    key = argv[0].upper() if argv else "USDHKD"
    keys = list(PAIRS) if key == "ALL" else [key]
    paths = []
    for k in keys:
        if k not in PAIRS:
            raise SystemExit(f"Unknown pair {k!r}; choose from {', '.join(PAIRS)} or ALL")
        paths.append(run_pair(PAIRS[k], offline="--offline" in argv))
    return paths


if __name__ == "__main__":
    main()
