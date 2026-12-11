"""J.P. Morgan UST swap spread fair value, Figures 12, 14 and 15."""

from __future__ import annotations

import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.api.indexers import VariableOffsetWindowIndexer
import plotly.graph_objects as go
import plotly.io as pio
import QuantLib as ql
import requests
import statsmodels.api as sm
from plotly.subplots import make_subplots

from eur_forward_basis_history import atomic_csv
from html_report_utils import df_to_html_table, page_template
from swap_spread_report import _normalize_bdh

OUT = Path(__file__).with_name("ust_swap_spread_fair_value_output")
START = "2019-12-01"
PAPER_DATE = pd.Timestamp("2026-06-11")
TENORS = (2, 3, 5, 7, 10, 20, 30)
SECTORS = [f"{n}Y" for n in TENORS]
TFP = "TFP (bp/year)"
ZDS = "ZDS (bp)"
DEP = "Excess deposits ($tn)"
VOL10 = "1Y×10Y normal vol (bp/day)"
VOL1 = "1Y×1Y normal vol (bp/day)"
WAM = "Treasury WAM (months)"
NET = "Marketable debt ex-SOMA / Fed assets"
BILLS = "T-bills outstanding (1M % change)"
FED = "Fed assets ($tn)"
OIS = "3M×3M SOFR OIS (%)"
DEALER = "Dealer Treasury positions / marketable debt (%)"
SPECS = {TFP: (DEP, VOL10, WAM, NET), ZDS: (BILLS, FED, VOL1, OIS, DEALER)}
BBG = {
    "deposit": "ALCLDEPO Index", "loans": "ALCBLOAN Index", "fed": "FARBAST Index",
    "soma": "FARBTRSY Index", "marketable": "DEBPMARK Index", "bills": "DEBPBILL Index",
    "wam": "USMKDEBT Index", "vol10": "USSNA110 FMCA Curncy",
    "vol1": "USSNA11 FMCA Curncy", "legacy10": "USSN0110 FMCA Curncy",
    "legacy1": "USSN011 FMCA Curncy", "ois3m": "USOSFRC Curncy", "ois6m": "USOSFRF Curncy",
}
DEALER_KEYS = ("PDPOSGST-TOT", "PDPOSTIPS-L2", "PDPOSTIPS-G2", "PDPOSTIPS-G6L11", "PDPOSTIPS-G11")
FISCAL = "https://api.fiscaldata.treasury.gov/services/api/fiscal_service/v1/accounting/od/auctions_query"
NYFED = "https://markets.newyorkfed.org/api/pd/get/"
PUBLISHED_BETAS = {TFP: (-.6, -.6, .3, .1, .5), ZDS: (-107.8, -.1, 12.39, -2.09, 2.9, 9.5)}
PUBLISHED_MARKS = (-13.8, -20.4, -27.9, -35.6, -41.0, -68.0, -71.6)
PUBLISHED_HALF = (-13, -18, -26, -34, -40, -66, -70)
PUBLISHED_FULL = (-14, -20, -27, -35, -41, -66, -71)
SCENARIO = {DEP: 5.4, VOL10: 5.1, WAM: 70., NET: 4.1,
            BILLS: -.6, FED: 6.8, VOL1: 6.3, OIS: 3.8, DEALER: 1.9}
# Reviewed isolated quote reversals. Compare against the surrounding closes and
# the parallel Bloomberg OIS series before applying a date-specific replacement.
VOL_REPAIRS = (
    ("2020-11-24", "legacy10", 106.588),
    ("2023-06-22", "vol10", 57.348),
    ("2024-06-10", "vol10", 62.),
    ("2024-06-10", "vol1", 70.),
)


def bbg_data(asof):
    from xbbg import blp

    tickers = list(BBG.values()) + [ticker for n in TENORS for ticker in
                                    (f"GT{n} Govt", f"USSFCT{n:02} BGN Curncy", f"USOSFR{n} Curncy")]
    raw = _normalize_bdh(blp.bdh(tickers=tickers, flds=["PX_LAST"], start_date=START, end_date=asof))
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    absent = set(tickers).difference(raw)
    if absent:
        raise ValueError(f"Bloomberg returned no history for {', '.join(sorted(absent))}")
    raw.index = pd.to_datetime(raw.index)
    return raw[tickers].apply(pd.to_numeric, errors="coerce").sort_index()


def get_json(url, **params):
    response = requests.get(url, params=params, timeout=35)
    response.raise_for_status()
    return response.json()


def dealer_history():
    records = get_json(NYFED + "_".join(DEALER_KEYS) + ".json")["pd"]["timeseries"]
    data = pd.DataFrame(records)
    data["asofdate"] = pd.to_datetime(data["asofdate"])
    data["value"] = pd.to_numeric(data["value"], errors="coerce")
    wide = data.pivot(index="asofdate", columns="keyid", values="value").reindex(columns=DEALER_KEYS)
    return wide.sum(axis=1, min_count=len(DEALER_KEYS)).dropna().rename("dealer_millions").to_frame()


def benchmark_auctions():
    fields = "cusip,auction_date,issue_date,dated_date,maturity_date,int_rate,original_security_term,reopening,security_type,inflation_index_security,floating_rate"
    records = get_json(FISCAL, filter="auction_date:gte:2018-12-01", fields=fields, sort="auction_date",
                       **{"page[size]": 5000})
    if records["meta"]["total-pages"] != 1:
        raise ValueError("Treasury auction response exceeds the configured page size")
    data = pd.DataFrame(records["data"])
    tenor_map = {f"{n}-Year": n for n in TENORS}
    data["tenor"] = data["original_security_term"].map(tenor_map)
    data["int_rate"] = pd.to_numeric(data["int_rate"], errors="coerce")
    data = data.loc[data["tenor"].notna() & data["int_rate"].notna()
                    & data["security_type"].isin(["Note", "Bond"]) & data["reopening"].eq("No")
                    & data["inflation_index_security"].ne("Yes") & data["floating_rate"].ne("Yes")].copy()
    for col in ("auction_date", "issue_date", "dated_date", "maturity_date"):
        data[col] = pd.to_datetime(data[col], errors="coerce")
    data["dated_date"] = data["dated_date"].fillna(data["issue_date"])
    return data.sort_values("issue_date")


def inputs(asof, offline):
    OUT.mkdir(exist_ok=True)
    paths = [OUT / name for name in ("bloomberg_history.csv", "dealer_history.csv", "treasury_benchmarks.csv")]
    if offline:
        return (pd.read_csv(paths[0], index_col="date", parse_dates=True),
                pd.read_csv(paths[1], index_col="date", parse_dates=True),
                pd.read_csv(paths[2], parse_dates=["auction_date", "issue_date", "dated_date", "maturity_date"]))
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs = [pool.submit(bbg_data, asof), pool.submit(dealer_history), pool.submit(benchmark_auctions)]
        raw, dealers, auctions = [job.result() for job in jobs]
    for frame, path in zip((raw.rename_axis("date").reset_index(), dealers.rename_axis("date").reset_index(), auctions),
                           paths):
        atomic_csv(frame, path)
    return raw, dealers, auctions


def qdate(date):
    return ql.Date(date.day, date.month, date.year)


def modified_durations(yields, auctions):
    """Approximate the generic's bond with the latest issued original auction in each sector."""
    result = pd.DataFrame(index=yields.index)
    ids = pd.DataFrame(index=yields.index)
    calendar = ql.UnitedStates(ql.UnitedStates.GovernmentBond)
    dc = ql.ActualActual(ql.ActualActual.Bond)
    for n, tenor in zip(TENORS, SECTORS):
        bonds = auctions.loc[auctions["tenor"] == n].set_index("issue_date").reindex(yields.index, method="ffill")
        contract = {}
        durations = []
        for day, row in bonds.iterrows():
            y = yields.at[day, tenor]
            if pd.isna(row["cusip"]) or pd.isna(y):
                durations.append(np.nan)
                continue
            key = row["cusip"]
            if key not in contract:
                dated, maturity = qdate(row["dated_date"]), qdate(row["maturity_date"])
                schedule = ql.Schedule(dated, maturity, ql.Period(ql.Semiannual), calendar,
                                       ql.Unadjusted, ql.Unadjusted, ql.DateGeneration.Backward, False)
                contract[key] = ql.FixedRateBond(1, 100., schedule, [row["int_rate"] / 100], dc)
            settlement = calendar.advance(qdate(day), 1, ql.Days)
            durations.append(ql.BondFunctions.duration(contract[key], y / 100, dc, ql.Compounded,
                                                        ql.Semiannual, ql.Duration.Modified, settlement))
        result[tenor] = durations
        ids[tenor] = bonds["cusip"]
    return result, ids


def align(series, dates, lag=0):
    released = series.dropna().copy()
    released.index += pd.Timedelta(days=lag)
    return released.reindex(dates, method="ffill")


def forward_ois(short, long):
    """Use single-payment 3M/6M SOFR OIS discount factors and ACT/360 accrual."""
    calendar = ql.UnitedStates(ql.UnitedStates.GovernmentBond)
    result = []
    for day in short.index:
        spot = calendar.advance(qdate(day), 2, ql.Days)
        three = calendar.advance(spot, ql.Period(3, ql.Months), ql.ModifiedFollowing)
        six = calendar.advance(spot, ql.Period(6, ql.Months), ql.ModifiedFollowing)
        near, far = short.at[day] / 100, long.at[day] / 100
        result.append(100 * ((1 + far * (six-spot)/360) / (1 + near * (three-spot)/360) - 1) / ((six-three)/360))
    return pd.Series(result, index=short.index)


def clean_volatility(raw):
    """Replace reviewed volatility outliers while retaining the source history."""
    clean = raw.copy()
    audit = []
    for date, key, suspect in VOL_REPAIRS:
        day = pd.Timestamp(date)
        ticker = BBG[key]
        if day not in raw.index or not np.isclose(raw.at[day, ticker], suspect, rtol=0, atol=.0001):
            continue
        available = clean.loc[clean.index < day, ticker].dropna()
        if available.empty:
            continue
        replacement = available.iloc[-1]
        method = f"Previous available close ({available.index[-1]:%Y-%m-%d})"
        clean.at[day, ticker] = replacement
        audit.append({"Date": date, "Bloomberg ticker": ticker, "Raw (annual bp)": raw.at[day, ticker],
                      "Used (annual bp)": replacement, "Replacement": method})
    return clean, pd.DataFrame(audit)


def build_panel(raw, dealers, auctions):
    yields = raw[[f"GT{n} Govt" for n in TENORS]].set_axis(SECTORS, axis=1)
    quoted = raw[[f"USSFCT{n:02} BGN Curncy" for n in TENORS]].set_axis(SECTORS, axis=1)
    swaps = raw[[f"USOSFR{n} Curncy" for n in TENORS]].set_axis(SECTORS, axis=1)
    # Before direct Bloomberg maturity-matched spreads exist, use matching
    # constant-tenor SOFR par swaps less the generic Treasury benchmark yield.
    approximate = ((swaps - yields) * 100).loc[:"2020-10-15"]
    spreads = quoted.combine_first(approximate).dropna()
    durations, ids = modified_durations(yields.reindex(spreads.index), auctions)
    spreads = spreads.loc[durations.notna().all(axis=1)]
    durations, ids = durations.loc[spreads.index], ids.loc[spreads.index]
    d = durations.to_numpy()
    s = spreads.to_numpy()
    centered = d - d.mean(axis=1, keepdims=True)
    slopes = (centered * s).sum(axis=1) / (centered**2).sum(axis=1)
    intercepts = s.mean(axis=1) - slopes * d.mean(axis=1)
    factors = pd.DataFrame({TFP: -slopes, ZDS: intercepts}, index=spreads.index)
    sector_errors = spreads - pd.DataFrame(intercepts[:, None] + slopes[:, None] * d,
                                            index=spreads.index, columns=SECTORS)

    series = {key: raw[ticker] for key, ticker in BBG.items()}
    dates = factors.index
    drivers = pd.DataFrame(index=dates)
    drivers[DEP] = align((series["deposit"] - series["loans"]) / 1000, dates, 2)
    drivers[VOL10] = series["vol10"].combine_first(series["legacy10"]).reindex(dates) / np.sqrt(252)
    drivers[VOL1] = series["vol1"].combine_first(series["legacy1"]).reindex(dates) / np.sqrt(252)
    drivers[WAM] = align(series["wam"], dates, 35)
    market = align(series["marketable"], dates, 6)
    fed = align(series["fed"], dates, 1)
    drivers[NET] = (market - align(series["soma"], dates, 1)) / fed
    drivers[BILLS] = align(series["bills"].dropna().pct_change() * 100, dates, 6)
    drivers[FED] = fed / 1e6
    drivers[OIS] = forward_ois(series["ois3m"].reindex(dates), series["ois6m"].reindex(dates))
    drivers[DEALER] = 100 * align(dealers["dealer_millions"], dates, 8) / market
    return spreads, durations, ids, sector_errors, factors.join(drivers)


def train_models(panel):
    stats, parameters = [], []
    for target, drivers in SPECS.items():
        start = "2020-06-01" if target == TFP else "2021-06-01"
        training = panel.loc[start:PAPER_DATE, [target, *drivers]].dropna()
        if len(training) < 250:
            raise ValueError(f"Insufficient complete training data for {target}: {len(training)} observations")
        fitted = sm.OLS(training[target], sm.add_constant(training[list(drivers)], has_constant="add")).fit()
        x = sm.add_constant(panel[list(drivers)].dropna(), has_constant="add")
        panel[target + " fair value"] = fitted.predict(x)
        panel[target + " residual"] = panel[target] - panel[target + " fair value"]
        panel[target + " residual Z"] = panel[target + " residual"] / np.sqrt(fitted.mse_resid)
        paper_r2, paper_se = (.83, .3) if target == TFP else (.78, 2.9)
        stats.append({"Factor": target, "Fit starts": training.index[0].date().isoformat(),
                      "Fit ends": training.index[-1].date().isoformat(), "N": str(int(fitted.nobs)),
                      "R²": fitted.rsquared, "Paper R²": paper_r2,
                      "Residual S.E.": np.sqrt(fitted.mse_resid), "Paper S.E.": paper_se})
        for col, published in zip(["const", *drivers], PUBLISHED_BETAS[target]):
            parameters.append({"Factor": target, "Predictor": col, "Estimated beta": fitted.params[col],
                               "Paper beta": published, "OLS t-stat": fitted.tvalues[col]})
    return pd.DataFrame(stats), pd.DataFrame(parameters)


def sector_fair(pricing_factors, duration, two_year_errors):
    return pricing_factors[ZDS] - pricing_factors[TFP] * duration + two_year_errors


def sector_history(panel, spreads, durations, errors):
    window = VariableOffsetWindowIndexer(index=spreads.index, offset=pd.DateOffset(years=2))
    fair = durations.mul(-panel[TFP + " fair value"], axis=0).add(panel[ZDS + " fair value"], axis=0)
    fair += errors.rolling(window, min_periods=450, closed="both").mean()
    residual = spreads - fair
    prior = residual.rolling(window, min_periods=250, closed="left")
    scale = prior.std()
    z = (residual - prior.mean()) / scale.where(scale > 0)
    return fair, residual, z


def marks(panel, spreads, durations, errors, asof):
    date = panel[[f"{name} fair value" for name in SPECS]].loc[:asof].dropna().index[-1]
    duration = durations.loc[date]
    two_year_errors = errors.loc[date - pd.DateOffset(years=2):date].mean()
    actual = panel.loc[date, [TFP, ZDS]]
    fair = panel.loc[date, [TFP + " fair value", ZDS + " fair value"]].set_axis([TFP, ZDS])
    table = pd.DataFrame({"Observed (bp)": spreads.loc[date],
                          "Fair value (bp)": sector_fair(fair, duration, two_year_errors),
                          "Modified duration (yr)": duration,
                          "Sector adjustment (bp)": two_year_errors})
    table["Residual (bp)"] = table["Observed (bp)"] - table["Fair value (bp)"]
    return date, table.rename_axis("Tenor"), actual, fair, two_year_errors


def june_scenario(panel, spreads, durations, errors, params):
    date, table, actual, fair, two_year_errors = marks(panel, spreads, durations, errors, PAPER_DATE)
    if date != PAPER_DATE:
        raise ValueError("Missing complete Figure 15 inputs on June 11, 2026")
    projected = {}
    effects = []
    for target, drivers in SPECS.items():
        beta = params.loc[params["Factor"] == target].set_index("Predictor")["Estimated beta"]
        base = panel.loc[date, list(drivers)]
        future = pd.Series(SCENARIO).reindex(drivers)
        impact = beta.loc[list(drivers)] * (future - base)
        projected[target] = fair[target] + impact.sum()
        for driver in drivers:
            effects.append({"Factor": target, "Predictor": driver, "June 11 input": base[driver],
                            "JPM year-end scenario": future[driver], "Effect on factor": impact[driver]})
    full = pd.Series(projected)
    half = full + .5 * (actual - fair)
    observed = pd.Series(PUBLISHED_MARKS, index=SECTORS)
    table = pd.DataFrame({"Observed (bp)": table["Observed (bp)"], "Paper observed (bp)": observed,
                          "YE 50% (bp)": sector_fair(half, durations.loc[date], two_year_errors),
                          "Paper YE 50% (bp)": PUBLISHED_HALF,
                          "YE full (bp)": sector_fair(full, durations.loc[date], two_year_errors),
                          "Paper YE full (bp)": PUBLISHED_FULL})
    factors = pd.DataFrame({"Observed": actual, "Fitted June 11": fair, "YE 50%": half, "YE full": full,
                            "Paper YE 50%": [4.4, -6.0], "Paper YE full": [4.3, -7.6]})
    return table.rename_axis("Tenor"), factors.rename_axis("Factor"), pd.DataFrame(effects)


def plot_panels(frames, inline=False, width=2):
    rows = (len(frames) + width - 1) // width
    fig = make_subplots(rows=rows, cols=width, subplot_titles=list(frames))
    for i, frame in enumerate(frames.values()):
        row, col = divmod(i, width)
        for name, y in frame.items():
            fig.add_trace(go.Scatter(x=frame.index, y=y, name=name, legendgroup=name, showlegend=i == 0,
                                     mode="lines", connectgaps=False),
                          row=row + 1, col=col + 1)
    fig.update_layout(template="plotly_white", height=max(345, 255 * rows), margin=dict(l=55, r=20, t=40, b=45))
    return pio.to_html(fig, full_html=False, include_plotlyjs=inline, config={"displaylogo": False, "responsive": True})


def calculation_summary(date, table, fair):
    ten = table.loc["10Y"]
    duration = ten["Modified duration (yr)"]
    worked = pd.DataFrame({
        "Component": ["Fitted ZDS", f"−Fitted TFP × {duration:.3f} years of modified duration",
                      "Two-year mean 10Y sector deviation", "10Y swap spread fair value"],
        "Contribution (bp)": [fair[ZDS], -fair[TFP] * duration, ten["Sector adjustment (bp)"],
                              ten["Fair value (bp)"]],
    })
    return f"""
    <style>
    .fv-flow {{max-width:900px;margin:0 auto 18px;text-align:center}}
    .fv-flow p {{margin:5px 0 0}}
    .fv-node {{padding:12px 16px;border:1px solid #cbd5e1;border-radius:8px;background:#f8fafc}}
    .fv-branches {{display:grid;grid-template-columns:1fr 1fr;gap:12px}}
    .fv-branches .fv-node {{background:#eff6ff;border-color:#bfdbfe}}
    .fv-arrow {{padding:3px;color:#475569;font-size:18px}}
    .fv-equation {{background:#ecfdf5;border-color:#a7f3d0}}
    @media(max-width:640px) {{.fv-branches {{grid-template-columns:1fr}}}}
    </style>
    <div class="fv-flow" aria-label="Swap spread fair value calculation">
      <div class="fv-node"><strong>1. Fit the observed swap-spread curve each day</strong>
        <p>Regress the 2Y, 3Y, 5Y, 7Y, 10Y, 20Y and 30Y spreads on the bonds’ modified durations.
        The intercept is observed ZDS. The negative slope is observed TFP.</p></div>
      <div class="fv-arrow" aria-hidden="true">↓</div>
      <div class="fv-branches">
        <div class="fv-node"><strong>2a. Estimate fair TFP (Figure 12)</strong>
          <p>Fit observed TFP on excess deposits, 1Y×10Y volatility, Treasury WAM and marketable debt
          ex-SOMA relative to Fed assets. TFP sets how fast the fair spread falls with duration.</p></div>
        <div class="fv-node"><strong>2b. Estimate fair ZDS (Figure 14)</strong>
          <p>Fit observed ZDS on bill supply growth, Fed assets, 1Y×1Y volatility, 3M×3M OIS
          and dealer holdings. ZDS sets the fair spread at zero duration.</p></div>
      </div>
      <div class="fv-arrow" aria-hidden="true">↓</div>
      <div class="fv-node fv-equation"><strong>3. Rebuild fair value for each tenor (Figure 15)</strong>
        <p>Fair spread = fitted ZDS − fitted TFP × current modified duration + two-year mean sector deviation.</p>
        <p>The sector deviation is the difference between that tenor’s observed spread and the daily fitted
        cross-sectional curve. Its two-year average captures the tenor’s usual offset.</p></div>
    </div>
    <h3>10Y example · {date:%d %b %Y}</h3>
    <p>Fitted ZDS is {fair[ZDS]:+.3f} bp and fitted TFP is {fair[TFP]:.3f} bp per year.
    The table uses the model’s full-precision inputs before rounding the display.</p>
    {df_to_html_table(worked, fmt="{:+.3f}")}
    <p>Observed spread {ten["Observed (bp)"]:+.2f} bp minus fair value {ten["Fair value (bp)"]:+.2f} bp
    gives a {ten["Residual (bp)"]:+.2f} bp residual.</p>
    """


def render(panel, spreads, current, sector_series, model_stats, params, scenario, vol_audit):
    date, table, actual, fair, _ = current
    fairs, _, sector_z = sector_series
    table = table.assign(**{"Residual Z": sector_z.loc[date]})
    june, june_factors, effects = scenario
    fmt = lambda data: df_to_html_table(data, fmt="{:.3f}")
    factor_table = pd.DataFrame({
        "Observed": actual, "Fair value": fair, "Residual": actual - fair,
        "Residual Z": [panel.at[date, factor + " residual Z"] for factor in actual.index],
    }).rename_axis("Factor")
    factor_charts = {f: panel[[f, f + " fair value"]].set_axis(["Observed", "Fair value"], axis=1) for f in SPECS}
    driver_names = list(dict.fromkeys(d for names in SPECS.values() for d in names))
    driver_table = pd.DataFrame({"Predictor": driver_names, "Latest": panel.loc[date, driver_names].to_numpy()})
    history = {tenor: pd.DataFrame({"Observed": spreads[tenor], "Fair value": fairs[tenor]}) for tenor in SECTORS}
    sections = [
        ("Latest swap spread valuation",
         "<p>Spread is SOFR fixed rate minus Treasury yield. Fair value uses fitted ZDS minus fitted TFP "
         "times current modified duration, plus the trailing two-year mean sector deviation. "
         "Residual is observed minus fair value.</p>"
         + df_to_html_table(table, gradient_cols=["Residual (bp)", "Residual Z"], fmt="{:.2f}") + fmt(factor_table)),
        ("How fair value is calculated", calculation_summary(date, table, fair)),
        ("Figure 15 reconstruction",
         "<p>The year-end scenario uses the driver levels printed in the June report and the estimated coefficients. "
         "Full convergence removes the June factor residuals. Half convergence retains half. Both scenarios "
         "use June benchmark durations and trailing two-year sector deviations.</p>"
         + fmt(june) + fmt(june_factors) + fmt(effects)),
        ("Figure 12 and 14 factor fits", fmt(model_stats) + fmt(params) + plot_panels(factor_charts, inline=True)),
        ("Factor residuals", plot_panels({f: panel[[f + " residual"]].set_axis(["Residual"], axis=1) for f in SPECS})),
        ("Residual Z-scores",
         "<p>Each tenor is standardized against its prior two years of daily residuals, excluding the current close "
         "and requiring 250 observations. Factor Z-scores divide the residual by the June calibration's residual standard error.</p>"
         + plot_panels({tenor: sector_z[[tenor]].set_axis(["Residual Z"], axis=1) for tenor in SECTORS})
         + plot_panels({f: panel[[f + " residual Z"]].set_axis(["Residual Z"], axis=1) for f in SPECS})),
        ("Swap spreads by sector", plot_panels(history)),
        ("Predictors", fmt(driver_table) + plot_panels({d: panel[[d]] for d in driver_names}, width=3)),
        ("Volatility quote checks",
         "<p>Reviewed quotes produced isolated jumps that reversed on the next market close. "
         "Each flagged quote uses the previous available close of the same Bloomberg series. "
         "The original Bloomberg quotes are saved in bloomberg_history.csv.</p>"
         + (fmt(vol_audit) if not vol_audit.empty else "<p>No reviewed dates in this sample.</p>")),
        ("Data and conventions", """
        <p><strong>Bloomberg.</strong> PX_LAST on USSFCT{nn} BGN Curncy, 2Y through 30Y in the seven listed sectors.
        Before this history starts on October 16, 2020, SOFR par swaps (USOSFR{n}) less generic Treasury yields (GT{n})
        provide a maturity proxy. Generic yields and Treasury auction cash flows provide modified duration under
        Actual/Actual, semiannual compounding, T+1 settlement. Benchmark switches are inferred from original auction issue dates.</p>
        <p><strong>Funding and supply.</strong> Excess deposits use ALCLDEPO less ALCBLOAN. WAM uses quarterly USMKDEBT.
        DEBPMARK less FARBTRSY, divided by FARBAST, implements the debt factor. DEBPBILL supplies the monthly bill-stock change.
        FARBAST is also the ZDS balance sheet driver. Weekly H.8 figures are lagged two calendar days,
        H.4.1 one day, monthly issuance stocks six days, and the quarterly WAM 35 days to approximate publication timing.</p>
        <p><strong>Rates and vol.</strong> The 3M×3M rate is implied from USOSFRC and USOSFRF spot quotes
        with ACT/360. Volatility uses USSNA110 and USSNA11 FMCA, and the corresponding USSN0110 and USSN011 OIS series
        where SOFR quotes are unavailable. Annual normal bp are divided by √252.</p>
        <p><strong>Dealer positions.</strong> NY Fed net outright Treasury total plus its four TIPS maturity buckets, divided
        by marketable debt. Reports are lagged eight calendar days from Wednesday observation dates.</p>
        <p>Daily cross-sectional fits use 2Y, 3Y, 5Y, 7Y, 10Y, 20Y and 30Y. The negative slope is TFP and the intercept is ZDS.
        Daily time-series regressions retain the paper's June 2026 end date when valuing later closes.
        Published firm-specific curves, projected durations and the unrounded year-end assumptions may differ.</p>
        <p>Reference: J.P. Morgan, <em>Interest Rate Derivatives, 2026 Mid-Year Outlook</em>, June 12, 2026, Figures 12–15.
        <a href="https://fiscaldata.treasury.gov/datasets/treasury-securities-auctions-data/">Treasury auction data</a> ·
        <a href="https://www.newyorkfed.org/markets/counterparties/primary-dealers-statistics">NY Fed primary dealer statistics</a></p>"""),
    ]
    html = "".join(f"<section><h2>{title}</h2>{body}</section>" for title, body in sections)
    return page_template("UST Swap Spread Fair Value", f"Market close {date:%d %b %Y} · Bloomberg and official data · J.P. Morgan model",
                         html)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asof", default=datetime.now(timezone(timedelta(hours=8))).date().isoformat())
    parser.add_argument("--offline", action="store_true", help="Use locally saved source history")
    args = parser.parse_args()
    cutoff = pd.Timestamp(args.asof)
    raw, dealers, auctions = inputs(args.asof, args.offline)
    clean, vol_audit = clean_volatility(raw.loc[:cutoff])
    spreads, durations, ids, errors, panel = build_panel(clean, dealers, auctions)
    stats, params = train_models(panel)
    current = marks(panel, spreads, durations, errors, cutoff)
    sector_series = sector_history(panel, spreads, durations, errors)
    scenario = june_scenario(panel, spreads, durations, errors, params)
    date = current[0]
    document = render(panel, spreads, current, sector_series, stats, params, scenario, vol_audit)
    path = OUT / f"UST_Swap_Spread_Fair_Value_{date:%Y%m%d}.html"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(document, encoding="utf-8")
    tmp.replace(path)
    history = panel.join(spreads.add_prefix("Observed spread ")).join(durations.add_prefix("Duration "))
    history = history.join(ids.add_prefix("Benchmark CUSIP ")).join(errors.add_prefix("Sector deviation "))
    history = history.join(sector_series[1].add_prefix("Spread residual ")).join(
        sector_series[2].add_prefix("Spread residual Z "))
    atomic_csv(history.rename_axis("date").reset_index(), OUT / "model_history.csv")
    print(stats.to_string(index=False))
    print(current[1].assign(**{"Residual Z": sector_series[2].loc[date]}).round(3).to_string())
    print(scenario[1].round(3).to_string())
    print(path)


if __name__ == "__main__":
    main()
