"""UST swap spread fair value v2.0, based on the November 2026 TFP and ZDS specifications."""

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

OUT = Path(__file__).with_name("ust_swap_spread_fair_value_output") / "v2"
START = "2019-12-01"
FIT_START = "2023-11-01"
PAPER_DATE = pd.Timestamp("2026-11-20")
ROLLING_DAYS = 120
TENORS = (2, 3, 5, 7, 10, 20, 30)
SECTORS = [f"{n}Y" for n in TENORS]
TFP = "TFP (bp/year)"
ZDS = "ZDS (bp)"
ISSUANCE = "Gross coupon issuance / Fed assets (6M, %)"
VOL55 = "5Y×5Y normal vol (bp/day)"
WAM = "Treasury WAM (months)"
FED = "Fed assets ($tn)"
OIS3M = "3M×3M SOFR OIS (%)"
OIS1Y = "1Y×1Y SOFR OIS (%)"
SPX_DRAWDOWN = "SPX drawdown from 3M high (%)"
DEALER = "Dealer Treasury positions / marketable debt (%)"
SPECS = {TFP: (ISSUANCE, VOL55, OIS3M, WAM), ZDS: (FED, DEALER, SPX_DRAWDOWN, OIS1Y)}
BBG = {
    "fed": "FARBAST Index", "marketable": "DEBPMARK Index", "wam": "USMKDEBT Index",
    "vol55": "USSNA55 FMCA Curncy", "ois3m": "USOSFRC Curncy", "ois6m": "USOSFRF Curncy",
    "ois1y1y": "S0490FS 1Y1Y BLC Curncy", "spx": "SPX Index",
}
DEALER_KEYS = ("PDPOSGST-TOT", "PDPOSTIPS-L2", "PDPOSTIPS-G2", "PDPOSTIPS-G6L11", "PDPOSTIPS-G11")
FISCAL = "https://api.fiscaldata.treasury.gov/services/api/fiscal_service/v1/accounting/od/auctions_query"
FISCAL_UPDATED = FISCAL.replace("auctions_query", "treasury_securities_auctions_v2")
NYFED = "https://markets.newyorkfed.org/api/pd/get/"
PUBLISHED_BETAS = {TFP: (-17.9, .1, .2, .4, .2), ZDS: (-100.3, 8.7, 10.9, .2, 4.)}
PUBLISHED_CURRENT = {ISSUANCE: 32.4, VOL55: 6.2, OIS3M: 4.5, WAM: 69.,
                     FED: 6.8, DEALER: 1.5, SPX_DRAWDOWN: -11.6, OIS1Y: 4.6}
SCENARIO = {ISSUANCE: 32.4, VOL55: 6.3, OIS3M: 4.6, WAM: 69.,
            FED: 6.8, DEALER: 1.6, SPX_DRAWDOWN: 0., OIS1Y: 4.7}
# Use the preceding quote for verified isolated reversals.
VOL_REPAIRS = (
    ("2024-06-10", "vol55", 43.),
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


def treasury_auctions(asof):
    fields = ("cusip,auction_date,issue_date,dated_date,maturity_date,int_rate,original_security_term,"
              "reopening,security_type,inflation_index_security,floating_rate,offering_amt")
    records = get_json(FISCAL, filter="auction_date:gte:2018-12-01", fields=fields, sort="auction_date",
                       **{"page[size]": 5000})
    if records["meta"]["total-pages"] != 1:
        raise ValueError("Treasury auction response exceeds the configured page size")
    historical = pd.DataFrame(records["data"]).assign(source="Treasury Fiscal Data auction history")
    recent_start = (asof - pd.DateOffset(months=2)).date().isoformat()
    recent = get_json(FISCAL_UPDATED,
                      filter=f"issue_date:gte:{recent_start},issue_date:lte:{asof:%Y-%m-%d}",
                      **{"page[size]": 5000})
    if recent["meta"]["total-pages"] != 1:
        raise ValueError("Updated Treasury auction response exceeds the configured page size")
    updated = pd.DataFrame(recent["data"]).rename(columns={
        "comp_auction_close_date": "auction_date", "inflation_protected": "inflation_index_security",
    })
    if updated.empty:
        raise ValueError("Treasury's updated auction feed returned no recent records")
    updated = updated.loc[:, fields.split(",")].assign(source="Treasury Fiscal Data updated auction feed")
    data = pd.concat([historical, updated], ignore_index=True)
    for col in ("auction_date", "issue_date", "dated_date", "maturity_date"):
        data[col] = pd.to_datetime(data[col], format="%Y-%m-%d", errors="coerce")
    data = data.loc[data["auction_date"].le(asof) & data["issue_date"].le(asof)
                    & data["security_type"].isin(["Note", "Bond"])].copy()
    data = data.drop_duplicates(["cusip", "issue_date"], keep="last")
    issuance = data[["cusip", "auction_date", "issue_date", "security_type", "reopening", "offering_amt", "source"]].copy()
    issuance["offering_amt"] = pd.to_numeric(issuance["offering_amt"], errors="coerce")
    if issuance.empty or issuance["offering_amt"].isna().any() or not issuance["offering_amt"].gt(0).all():
        raise ValueError("Missing or invalid Treasury coupon auction offering amounts")
    if issuance.duplicated(["cusip", "auction_date"]).any():
        raise ValueError("Duplicate coupon auction records")
    tenor_map = {f"{n}-Year": n for n in TENORS}
    data["tenor"] = data["original_security_term"].map(tenor_map)
    data["int_rate"] = pd.to_numeric(data["int_rate"], errors="coerce")
    data = data.loc[data["tenor"].notna() & data["int_rate"].notna()
                    & data["reopening"].eq("No")
                    & data["inflation_index_security"].ne("Yes") & data["floating_rate"].ne("Yes")].copy()
    data["dated_date"] = data["dated_date"].fillna(data["issue_date"])
    return data.sort_values("issue_date"), issuance.sort_values(["issue_date", "cusip"])


def inputs(asof, offline):
    OUT.mkdir(parents=True, exist_ok=True)
    paths = [OUT / name for name in ("bloomberg_history.csv", "dealer_history.csv", "treasury_benchmarks.csv",
                                    "treasury_coupon_issuance.csv")]
    if offline:
        return (pd.read_csv(paths[0], index_col="date", parse_dates=True),
                pd.read_csv(paths[1], index_col="date", parse_dates=True),
                pd.read_csv(paths[2], parse_dates=["auction_date", "issue_date", "dated_date", "maturity_date"]),
                pd.read_csv(paths[3], parse_dates=["auction_date", "issue_date"]))
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs = [pool.submit(bbg_data, asof), pool.submit(dealer_history), pool.submit(treasury_auctions, pd.Timestamp(asof))]
        raw, dealers, (auctions, issuance) = [job.result() for job in jobs]
    for frame, path in zip((raw.rename_axis("date").reset_index(), dealers.rename_axis("date").reset_index(), auctions, issuance),
                           paths):
        atomic_csv(frame, path)
    return raw, dealers, auctions, issuance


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


def issuance_to_fed(issuance, fed, dates):
    offers = issuance.groupby("issue_date")["offering_amt"].sum() / 1e6
    start = max(offers.index.min(), fed.dropna().index.min() + pd.Timedelta(days=1))
    calendar = pd.date_range(start, dates[-1], freq="D")
    window = VariableOffsetWindowIndexer(index=calendar, offset=pd.DateOffset(months=6))
    gross = offers.reindex(calendar, fill_value=0).rolling(window, closed="right").sum()
    assets = align(fed, calendar, lag=1).rolling(window, closed="right").mean()
    ratio = 100 * gross / assets
    return ratio.loc[start + pd.DateOffset(months=6):].reindex(dates)


def equity_drawdown(spx, dates):
    spx = spx.dropna()
    window = VariableOffsetWindowIndexer(index=spx.index, offset=pd.DateOffset(months=3))
    trailing_high = spx.rolling(window, closed="both").max()
    drawdown = ((spx / trailing_high - 1.) * 100).clip(upper=0.)
    return align(drawdown.loc[spx.index[0] + pd.DateOffset(months=3):], dates)


def build_panel(raw, dealers, auctions, issuance):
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
    drivers[ISSUANCE] = issuance_to_fed(issuance, series["fed"], dates)
    drivers[VOL55] = series["vol55"].reindex(dates) / np.sqrt(252)
    drivers[WAM] = align(series["wam"], dates, 35)
    market = align(series["marketable"], dates, 6)
    fed = align(series["fed"], dates, 1)
    drivers[FED] = fed / 1e6
    drivers[OIS3M] = forward_ois(series["ois3m"].reindex(dates), series["ois6m"].reindex(dates))
    drivers[OIS1Y] = series["ois1y1y"].reindex(dates)
    drivers[SPX_DRAWDOWN] = equity_drawdown(series["spx"], dates)
    drivers[DEALER] = 100 * align(dealers["dealer_millions"], dates, 8) / market
    return spreads, durations, ids, sector_errors, factors.join(drivers)


def train_models(panel):
    stats, parameters = [], []
    for target, drivers in SPECS.items():
        training = panel.loc[FIT_START:PAPER_DATE, [target, *drivers]].dropna()
        if len(training) < 250:
            raise ValueError(f"Insufficient complete training data for {target}: {len(training)} observations")
        fitted = sm.OLS(training[target], sm.add_constant(training[list(drivers)], has_constant="add")).fit()
        x = sm.add_constant(panel[list(drivers)].dropna(), has_constant="add")
        panel[target + " fair value"] = fitted.predict(x)
        panel[target + " residual"] = panel[target] - panel[target + " fair value"]
        panel[target + " residual Z"] = panel[target + " residual"] / np.sqrt(fitted.mse_resid)
        paper_r2, paper_se = (.38, .3) if target == TFP else (.66, 2.4)
        stats.append({"Factor": target, "Fit starts": training.index[0].date().isoformat(),
                      "Fit ends": training.index[-1].date().isoformat(), "N": str(int(fitted.nobs)),
                      "R²": fitted.rsquared, "Paper R²": paper_r2,
                      "Residual S.E.": np.sqrt(fitted.mse_resid), "Paper S.E.": paper_se})
        for col, published in zip(["const", *drivers], PUBLISHED_BETAS[target]):
            parameters.append({"Factor": target, "Predictor": col, "Estimated beta": fitted.params[col],
                               "Paper beta": published, "OLS t-stat": fitted.tvalues[col]})
    return pd.DataFrame(stats), pd.DataFrame(parameters)


def train_rolling_models(panel, window=ROLLING_DAYS):
    rolling = panel[[TFP, ZDS]].copy()
    columns = ["date", "fair value", "residual", "residual Z", "fit starts", "fit ends",
               "fit R²", "fit residual S.E.", "constant drivers"]
    for target, drivers in SPECS.items():
        complete = panel.loc[FIT_START:, [target, *drivers]].dropna()
        dates = complete.index
        x = complete[list(drivers)].to_numpy(dtype=float)
        y = complete[target].to_numpy(dtype=float)
        rows = []
        for i in range(window, len(complete)):
            prior = x[i - window:i]
            # Constant regressors cannot be distinguished from the intercept in this window.
            active = np.ptp(prior, axis=0) > 1e-12
            mean = prior[:, active].mean(axis=0)
            scale = prior[:, active].std(axis=0)
            scaled = (prior[:, active] - mean) / scale
            design = np.column_stack([np.ones(window), scaled])
            fitted = sm.OLS(y[i - window:i], design).fit()
            if fitted.model.rank < design.shape[1]:
                continue
            current = np.r_[1., (x[i, active] - mean) / scale]
            fair = float(current @ fitted.params)
            residual = y[i] - fair
            sigma = np.sqrt(fitted.mse_resid)
            constant = ", ".join(name for name, varies in zip(drivers, active) if not varies)
            rows.append((dates[i], fair, residual, residual / sigma if sigma > 1e-12 else np.nan,
                         dates[i - window], dates[i - 1], fitted.rsquared, sigma, constant))
        results = pd.DataFrame(rows, columns=columns).set_index("date").add_prefix(target + " ")
        rolling = rolling.join(results)
    return rolling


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


def first_half_2027_scenario(panel, spreads, durations, errors, params):
    date, table, actual, fair, two_year_errors = marks(panel, spreads, durations, errors, PAPER_DATE)
    projected = {}
    effects = []
    for target, drivers in SPECS.items():
        beta = params.loc[params["Factor"] == target].set_index("Predictor")["Estimated beta"]
        base = panel.loc[date, list(drivers)]
        future = pd.Series(SCENARIO).reindex(drivers)
        impact = beta.loc[list(drivers)] * (future - base)
        projected[target] = fair[target] + impact.sum()
        for driver in drivers:
            effects.append({"Factor": target, "Predictor": driver, "Model reference input": base[driver],
                            "Paper 11/20 input": PUBLISHED_CURRENT[driver],
                            "Paper 1H27 input": future[driver], "Effect on factor": impact[driver]})
    full = pd.Series(projected)
    half = full + .5 * (actual - fair)
    table = pd.DataFrame({"Reference observed (bp)": table["Observed (bp)"],
                          "1H27 50% convergence (bp)": sector_fair(half, durations.loc[date], two_year_errors),
                          "1H27 full convergence (bp)": sector_fair(full, durations.loc[date], two_year_errors)})
    factors = pd.DataFrame({"Reference observed": actual, "Reference fair value": fair,
                            "1H27 50% convergence": half, "1H27 full convergence": full,
                            "Paper 1H27 fair value": [4.3, -5.9]})
    return date, table.rename_axis("Tenor"), factors.rename_axis("Factor"), pd.DataFrame(effects)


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
          <p>Fit observed TFP on six-month coupon issuance relative to Fed assets, 5Y×5Y normal volatility,
          3M×3M OIS and Treasury WAM. TFP sets how fast the fair spread falls with duration.</p></div>
        <div class="fv-node"><strong>2b. Estimate fair ZDS (Figure 14)</strong>
          <p>Fit observed ZDS on Fed assets, dealer holdings relative to Treasury debt, the S&amp;P 500
          drawdown and 1Y×1Y OIS. ZDS sets the fair spread at zero duration.</p></div>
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


def render(panel, spreads, current, sector_series, model_stats, params, scenario, vol_audit, issuance,
           rolling, rolling_current, rolling_sector_series):
    date, table, actual, fair, _ = current
    fairs, _, sector_z = sector_series
    table = table.assign(**{"Residual Z": sector_z.loc[date]})
    rolling_date, rolling_table, rolling_actual, rolling_fair, _ = rolling_current
    rolling_fairs, _, rolling_z = rolling_sector_series
    rolling_table = rolling_table.assign(**{"Residual Z": rolling_z.loc[rolling_date]})
    scenario_date, scenario_spreads, scenario_factors, effects = scenario
    fmt = lambda data: df_to_html_table(data, fmt="{:.3f}")
    factor_table = pd.DataFrame({
        "Observed": actual, "Fair value": fair, "Residual": actual - fair,
        "Residual Z": [panel.at[date, factor + " residual Z"] for factor in actual.index],
    }).rename_axis("Factor")
    rolling_summary = []
    row = rolling.loc[rolling_date]
    for factor in SPECS:
        rolling_summary.append({
            "Factor": factor, "Observed": rolling_actual[factor], "Fair value": rolling_fair[factor],
            "Residual": row[factor + " residual"], "Residual Z": row[factor + " residual Z"],
            "Fit starts": row[factor + " fit starts"].date().isoformat(),
            "Fit ends": row[factor + " fit ends"].date().isoformat(),
            "Fit R²": row[factor + " fit R²"], "Constant drivers": row[factor + " constant drivers"] or "None",
        })
    factor_charts = {f: pd.DataFrame({"Observed": panel[f], "Fixed fair value": panel[f + " fair value"],
                                     "120D rolling fair value": rolling[f + " fair value"]}) for f in SPECS}
    driver_names = list(dict.fromkeys(d for names in SPECS.values() for d in names))
    driver_table = pd.DataFrame({"Predictor": driver_names, "Latest": panel.loc[date, driver_names].to_numpy()})
    history = {tenor: pd.DataFrame({"Observed": spreads[tenor], "Fixed fair value": fairs[tenor],
                                  "120D rolling fair value": rolling_fairs[tenor]}) for tenor in SECTORS}
    sections = [
        ("Latest swap spread valuation",
         "<p>Spread is SOFR fixed rate minus Treasury yield. Fair value uses fitted ZDS minus fitted TFP "
         "times current modified duration, plus the trailing two-year mean sector deviation. "
         "Residual is observed minus fair value.</p>"
         + df_to_html_table(table, gradient_cols=["Residual (bp)", "Residual Z"], fmt="{:.2f}") + fmt(factor_table)),
        ("120-day rolling valuation",
         f"<p>Market close {rolling_date:%d %b %Y}. Each TFP and ZDS fit uses its prior {ROLLING_DAYS} complete daily "
         "observations from the v2.0 sample. The valuation uses current drivers. The fit excludes that close. "
         "A driver that stays constant during the fit is absorbed into the intercept. The same duration and "
         "sector adjustments convert the rolling factors into swap-spread fair values.</p>"
         + df_to_html_table(rolling_table, gradient_cols=["Residual (bp)", "Residual Z"], fmt="{:.2f}")
         + fmt(pd.DataFrame(rolling_summary))),
        ("How fair value is calculated", calculation_summary(date, table, fair)),
        ("First-half 2027 swap-spread scenario",
         f"<p>The scenario applies the published 1H27 driver levels to the estimated v2.0 coefficients. "
         f"The reference close is {scenario_date:%d %b %Y}. Half convergence retains half of the reference factor residuals. "
         "Both scenarios use reference benchmark durations and two-year sector deviations.</p>"
         + fmt(scenario_spreads) + fmt(scenario_factors) + fmt(effects)),
        ("Figure 12 and 14 factor fits", fmt(model_stats) + fmt(params) + plot_panels(factor_charts, inline=True)),
        ("Factor residuals", plot_panels({
            f: pd.DataFrame({"Fixed-fit residual": panel[f + " residual"],
                             "120D rolling residual": rolling[f + " residual"]}) for f in SPECS})),
        ("Residual Z-scores",
         "<p>Each tenor is standardized against its prior two years of daily residuals, excluding the current close "
         "and requiring 250 observations per model. Factor Z-scores divide the residual by its model’s "
         "in-fit residual standard error.</p>"
         + plot_panels({tenor: pd.DataFrame({"Fixed-fit Z": sector_z[tenor],
                                           "120D rolling Z": rolling_z[tenor]}) for tenor in SECTORS})
         + plot_panels({f: pd.DataFrame({"Fixed-fit Z": panel[f + " residual Z"],
                                       "120D rolling Z": rolling[f + " residual Z"]}) for f in SPECS})),
        ("Swap spreads by sector", plot_panels(history)),
        ("Predictors", fmt(driver_table) + plot_panels({d: panel[[d]] for d in driver_names}, width=3)),
        ("Volatility quote checks",
         "<p>Reviewed quotes produced isolated jumps that reversed on the next market close. "
         "Each flagged quote uses the previous available close of the same Bloomberg series. "
         "The original Bloomberg quotes are saved in bloomberg_history.csv.</p>"
         + (fmt(vol_audit) if not vol_audit.empty else "<p>No reviewed dates in this sample.</p>")),
        ("Data and conventions", f"""
        <p><strong>Bloomberg.</strong> PX_LAST on USSFCT{{nn}} BGN Curncy, 2Y through 30Y in the seven listed sectors.
        Before this history starts on October 16, 2020, SOFR par swaps (USOSFR{{n}}) less generic Treasury yields (GT{{n}})
        provide a maturity proxy. Generic yields and Treasury auction cash flows provide modified duration under
        Actual/Actual, semiannual compounding, T+1 settlement. Benchmark switches are inferred from original auction issue dates.</p>
        <p><strong>Funding and supply.</strong> The long-term issuance proxy sums publicly offered Treasury note
        and bond auction amounts over six calendar months, on settlement dates. The recent issues come from
        Treasury’s updated auction feed. The latest coupon settlement in the data is {issuance["issue_date"].max():%d %b %Y}.
        The series includes reopenings, TIPS
        and FRNs. Divide by the time-weighted mean of FARBAST over the same window. FARBAST is also the
        ZDS balance sheet driver. Apply a one-calendar-day lag to Fed assets and a 35-day lag to quarterly
        Treasury WAM (USMKDEBT) to approximate publication timing.</p>
        <p><strong>Rates, volatility and equities.</strong> 3M×3M OIS is implied from USOSFRC and USOSFRF
        using ACT/360. 1Y×1Y OIS uses S0490FS 1Y1Y BLC Curncy. 5Y×5Y normal volatility uses USSNA55
        FMCA Curncy, converted from annual normal bp to bp/day by dividing by √252. SPX Index is measured
        relative to its highest close in the preceding three calendar months, including the current close,
        and capped at zero. The latest available SPX close is used on Treasury dates without an equity close.</p>
        <p><strong>Dealer positions.</strong> NY Fed net outright Treasury total plus its four TIPS maturity buckets, divided
        by outstanding marketable Treasury debt (DEBPMARK, six-day reporting lag). Dealer reports are
        lagged eight calendar days from their Wednesday observation dates.</p>
        <p>Daily cross-sectional fits use 2Y, 3Y, 5Y, 7Y, 10Y, 20Y and 30Y. The negative slope is TFP and the intercept is ZDS.
        The fixed time-series regressions use November 2023 through the paper’s November 20, 2026 reference
        close. Later closes use the same fitted coefficients. Published firm-specific curves, the definition
        of long-term issuance and unrounded scenario inputs may differ.</p>
        <p>Reference: Supplied J.P. Morgan Figures 12 and 14.
        <a href="https://fiscaldata.treasury.gov/datasets/treasury-securities-auctions-data/">Treasury auction data</a> ·
        <a href="https://www.newyorkfed.org/markets/counterparties/primary-dealers-statistics">NY Fed primary dealer statistics</a></p>"""),
    ]
    html = "".join(f"<section><h2>{title}</h2>{body}</section>" for title, body in sections)
    return page_template("UST Swap Spread Fair Value v2.0", f"Market close {date:%d %b %Y} · Bloomberg and official data",
                         html)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asof", default=datetime.now(timezone(timedelta(hours=8))).date().isoformat())
    parser.add_argument("--offline", action="store_true", help="Use locally saved source history")
    args = parser.parse_args()
    cutoff = pd.Timestamp(args.asof)
    raw, dealers, auctions, issuance = inputs(args.asof, args.offline)
    clean, vol_audit = clean_volatility(raw.loc[:cutoff])
    spreads, durations, ids, errors, panel = build_panel(clean, dealers, auctions, issuance)
    stats, params = train_models(panel)
    rolling = train_rolling_models(panel)
    current = marks(panel, spreads, durations, errors, cutoff)
    rolling_current = marks(rolling, spreads, durations, errors, cutoff)
    sector_series = sector_history(panel, spreads, durations, errors)
    rolling_sector_series = sector_history(rolling, spreads, durations, errors)
    scenario = first_half_2027_scenario(panel, spreads, durations, errors, params)
    date = current[0]
    document = render(panel, spreads, current, sector_series, stats, params, scenario, vol_audit, issuance,
                      rolling, rolling_current, rolling_sector_series)
    path = OUT / f"UST_Swap_Spread_Fair_Value_{date:%Y%m%d}.html"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(document, encoding="utf-8")
    tmp.replace(path)
    history = panel.join(spreads.add_prefix("Observed spread ")).join(durations.add_prefix("Duration "))
    history = history.join(ids.add_prefix("Benchmark CUSIP ")).join(errors.add_prefix("Sector deviation "))
    history = history.join(sector_series[1].add_prefix("Spread residual ")).join(
        sector_series[2].add_prefix("Spread residual Z "))
    history = history.join(rolling.drop(columns=[TFP, ZDS]).add_prefix("120D rolling "))
    for label, frame in zip(("fair value", "residual", "residual Z"), rolling_sector_series):
        history = history.join(frame.add_prefix(f"120D rolling spread {label} "))
    atomic_csv(history.rename_axis("date").reset_index(), OUT / "model_history.csv")
    print(stats.to_string(index=False))
    print(current[1].assign(**{"Residual Z": sector_series[2].loc[date]}).round(3).to_string())
    print(scenario[2].round(3).to_string())
    print(path)


if __name__ == "__main__":
    main()
