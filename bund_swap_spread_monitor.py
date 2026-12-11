"""Build the weekly German swap-spread model and mark it to the latest market close."""

from __future__ import annotations

import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")

import argparse
from datetime import datetime
from html import escape
from io import BytesIO
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import requests
import statsmodels.api as sm
from plotly.subplots import make_subplots
from statsmodels.stats.outliers_influence import variance_inflation_factor

from html_report_utils import df_to_html_table, page_template
from swap_spread_report import _normalize_bdh

ROOT = Path(__file__).parent
OUTPUT = ROOT / "bund_swap_spread_output"
TENORS = [2, 5, 10, 30]
FEATURES = ["Repo vs EURSTR (bp)", "CISS (%)", "QE / GDP (%)", "Fiscal balance (% GDP)"]
ECB_API = "https://data-api.ecb.europa.eu/service/data/"
ECB_KEYS = {
    "estr": "EST/B.EU000A2X2A25.WT",
    "ciss": "CISS/D.U2.Z0Z.4F.EC.SS_CIN.IDX",
    "pspp": "OMO/M.I9.P.PSPP._Z.MNP._Z.EUR",
    "gdp": "MNA/Q.Y.I10.W2.S1.S1.B.B1GQ._Z._Z._Z.EUR.V.N",
}
PEPP_URL = "https://www.ecb.europa.eu/mopo/pdf/PEPP_purchase_history.csv"
PAPER_DATE = pd.Timestamp("2025-06-20")
TRAIN_WEEKS = 156
ROLLING_DAYS = 120
REPORT_TITLE = "German Swap Spread Fair Value"
FISCAL_START = 2013
BBG_PREDICTORS = {
    "estr": "ESTRON Index",
    "ciss": "EASSCOMN Index",
    "pspp": "ECBCMPSP Index",
    "pepp": "ECBCPEPN Index",
    "gdp": "EUGDEMU Index",
}
REPO_TICKERS = ("REFRGCDE Index", "RB00048Z MMkt", "SGCPON Index")


def download(url, **params):
    response = requests.get(url, params=params, timeout=30)
    response.raise_for_status()
    return BytesIO(response.content)


def ecb_series(key):
    frame = pd.read_csv(download(ECB_API + key, format="csvdata", startPeriod="2011-01-01"))
    values = pd.to_numeric(frame.set_index("TIME_PERIOD")["OBS_VALUE"], errors="coerce")
    if values.dropna().empty or values.index.has_duplicates:
        raise ValueError(f"Invalid ECB series {key}")
    return values.dropna().sort_index()


def pepp_purchases():
    data = pd.read_csv(download(PEPP_URL), skiprows=3, header=None,
                       names=["year", "month", "flow", "stock"], encoding="utf-8-sig")
    year = pd.to_numeric(data["year"], errors="coerce").ffill()
    stock = pd.to_numeric(data["stock"], errors="coerce")
    periods = pd.to_datetime(year.astype("Int64").astype(str) + " " + data["month"],
                             format="%Y %B", errors="coerce")
    return pd.Series(stock.to_numpy(), index=periods.dt.to_period("M")).loc[periods.notna().to_numpy()].dropna()


def market_data(as_of, repo_tickers):
    from xbbg import blp

    spot = [f"EESWE{n} Curncy" for n in TENORS]
    legacy = [f"EUSWE{n} Curncy" for n in TENORS]
    cash = [f"GTDEM{n}Y Govt" for n in TENORS]
    fiscal_tickers = {year: f"ECBBDE {year % 100:02d} Index"
                      for year in range(FISCAL_START, as_of.year + 2)}
    required = spot + legacy + cash + ["EONIA Index"]
    tickers = list(dict.fromkeys(required + list(repo_tickers) + list(BBG_PREDICTORS.values())
                                 + list(fiscal_tickers.values())))
    raw = _normalize_bdh(blp.bdh(tickers=tickers, flds=["PX_LAST"],
                                 start_date="2011-01-01", end_date=as_of.date().isoformat()))
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    raw.index = pd.to_datetime(raw.index)
    missing = set(required).difference(raw.columns)
    if missing:
        raise ValueError(f"Missing Bloomberg history: {', '.join(sorted(missing))}")
    result = pd.DataFrame(index=raw.index)
    pre_estr = raw.index < pd.Timestamp("2019-10-01")
    for n, swap, old_swap, govt in zip(TENORS, spot, legacy, cash):
        ois = raw[swap].mask(pre_estr, raw[old_swap] - 0.085)
        result[f"{n}Y"] = (ois - raw[govt]) * 100
    predictors = raw.reindex(columns=BBG_PREDICTORS.values()).rename(
        columns={ticker: name for name, ticker in BBG_PREDICTORS.items()})
    fiscal = raw.reindex(columns=fiscal_tickers.values()).rename(
        columns={ticker: year for year, ticker in fiscal_tickers.items()})
    return result, raw["EONIA Index"].dropna(), raw.reindex(columns=repo_tickers), predictors, fiscal


def latest_on(series, dates):
    return series.reindex(dates, method="ffill")


def fiscal_fallback(path, dates):
    frame = pd.read_csv(path, parse_dates=["publication_date"])
    forecasts = frame.pivot(index="publication_date", columns="target_year", values="forecast_value").sort_index()
    rows = forecasts.reindex(dates, method="ffill")
    years = pd.DatetimeIndex(dates.year.astype(str) + "-01-01")
    next_years = years + pd.offsets.YearBegin()
    elapsed = (dates - years).days / (next_years - years).days
    current = np.array([row.get(dt.year, np.nan) for dt, (_, row) in zip(dates, rows.iterrows())])
    following = np.array([row.get(dt.year + 1, np.nan) for dt, (_, row) in zip(dates, rows.iterrows())])
    return pd.Series(current * (1 - elapsed) + following * elapsed, index=dates)


def fiscal_balance(forecasts, fiscal_path, dates):
    forecasts = forecasts.reindex(dates.union(forecasts.index)).sort_index().ffill().reindex(dates)
    jan1 = pd.DatetimeIndex(dates.year.astype(str) + "-01-01")
    elapsed = (dates - jan1).days / ((jan1 + pd.offsets.YearBegin()) - jan1).days
    current = np.array([row.get(dt.year, np.nan) for dt, (_, row) in zip(dates, forecasts.iterrows())])
    following = np.array([row.get(dt.year + 1, np.nan) for dt, (_, row) in zip(dates, forecasts.iterrows())])
    values = pd.Series(current * (1 - elapsed) + following * elapsed, index=dates)
    missing = values.isna()
    if missing.any():
        values.loc[missing] = fiscal_fallback(fiscal_path, dates[missing])
    return values, missing


def covered(series, start, end, frequency, max_age):
    if series.empty or series.index[-1] < end - pd.Timedelta(days=max_age):
        return False
    expected = pd.period_range(start, series.index[-1], freq=frequency)
    actual = series.index.to_period(frequency).unique()
    return len(expected.difference(actual)) <= (2 if frequency == "W-FRI" else 0)


def load_predictors(predictors, end):
    rules = {
        "estr": ("2019-10-01", "W-FRI", 10),
        "ciss": ("2013-01-01", "W-FRI", 10),
        "pspp": ("2015-03-01", "M", 45),
        "pepp": ("2020-03-01", "M", 45),
        "gdp": ("2012-03-31", "Q", 160),
    }
    data, sources = {}, {}
    for key, (start, frequency, max_age) in rules.items():
        series = predictors[key].dropna().loc[:end]
        if covered(series, start, end, frequency, max_age):
            sources[key] = f"Bloomberg {BBG_PREDICTORS[key]}"
            if frequency in {"M", "Q"}:
                series.index = series.index.to_period(frequency)
            data[key] = series.cumsum() if key == "pepp" else series
        else:
            sources[key] = "ECB PEPP purchase history" if key == "pepp" else "ECB " + ECB_KEYS[key].replace("/", ".")
            series = pepp_purchases() if key == "pepp" else ecb_series(ECB_KEYS[key])
            if frequency in {"M", "Q"}:
                series.index = pd.PeriodIndex(series.index, freq=frequency)
            else:
                series.index = pd.to_datetime(series.index)
            data[key] = series
    return data, sources


def build_panel(as_of, fiscal_path, repo_ticker):
    repo_tickers = (repo_ticker,) if repo_ticker else REPO_TICKERS
    market, eonia, repo_history, predictors, forecasts = market_data(as_of, repo_tickers)

    dates = market.dropna().index
    if dates.empty:
        raise ValueError("No common Bloomberg observations across all four tenors")
    data, sources = load_predictors(predictors, dates[-1])
    for ticker in repo_tickers:
        repo = repo_history[ticker].dropna()
        if covered(repo, "2013-01-01", dates[-1], "W-FRI", 10):
            break
    else:
        raise ValueError(f"No usable Bloomberg repo history among {', '.join(repo_tickers)}")
    sources["repo"] = ticker
    unsecured = pd.concat([eonia.loc[:"2019-09-30"] - 0.085, data["estr"]]).sort_index()
    daily_repo_spread = (repo - unsecured.reindex(repo.index)).dropna().mul(100)
    # Time-based window prevents observations from before a large publication gap
    # entering the four-week average.
    repo_mean = daily_repo_spread.rolling("28D", min_periods=10).mean().dropna()
    pspp = data["pspp"].cumsum()
    pepp = data["pepp"]
    months = pd.period_range("2015-03", min(pspp.index.max(), pepp.index.max()), freq="M")
    qe = pspp.reindex(months) + pepp.reindex(months).where(months >= pepp.index.min(), 0)
    if qe.isna().any():
        raise ValueError("Missing monthly PSPP or PEPP data inside the purchase history")
    qe = pd.concat([pd.Series([0.0], index=[pd.Period("2012-12", freq="M")]), qe])
    qe.index = qe.index.to_timestamp(how="end").normalize() + pd.Timedelta(days=10)
    gdp = data["gdp"].rolling(4).sum().dropna()
    gdp.index = gdp.index.to_timestamp(how="end").normalize() + pd.Timedelta(days=65)

    panel = market.loc[dates].copy()
    panel[FEATURES[0]] = latest_on(repo_mean, dates)
    panel[FEATURES[1]] = latest_on(data["ciss"] * 100, dates)
    panel[FEATURES[2]] = latest_on(qe, dates) / latest_on(gdp, dates) * 100
    model_dates = dates[dates.year >= FISCAL_START]
    fiscal, fiscal_missing = fiscal_balance(forecasts, fiscal_path, model_dates)
    panel[FEATURES[3]] = fiscal
    sources["fiscal_fallback_days"] = int(fiscal_missing.sum())
    sources["fiscal_spot"] = "IMF WEO" if fiscal_missing.iloc[-1] else (
        f"Bloomberg ECBBDE {dates[-1].year % 100:02d} / {(dates[-1].year + 1) % 100:02d} Index")
    # Historical fit requires observations covered by the repo feed.
    # The spot mark can carry the last available repo reading.
    weekly = panel.loc["2013":repo_mean.index.max()].dropna().groupby(pd.Grouper(freq="W-FRI")).tail(1)
    spot = panel.iloc[-1]
    if spot.isna().any():
        raise ValueError(f"Incomplete latest fair-value inputs: {spot[spot.isna()].index.tolist()}. Repo raw: {len(repo)}; matched: {len(daily_repo_spread)}; rolling: {len(repo_mean)}.")
    coverage = {"Repo (observed)": repo_mean.loc[:spot.name].index.max(),
                "CISS (observed)": data["ciss"].loc[:spot.name].index.max(),
                "QE stock (month-end)": (qe.loc[:spot.name].index.max() - pd.Timedelta(days=10)),
                "GDP (quarter-end)": (gdp.loc[:spot.name].index.max() - pd.Timedelta(days=65))}
    return weekly, panel.loc["2013":].dropna(), spot, coverage, sources


def design(frame):
    return sm.add_constant(frame[FEATURES], has_constant="add")


def rolling_fair_value(daily):
    """Fit each tenor over the trailing daily window including the marked close."""
    if len(daily) < ROLLING_DAYS:
        raise ValueError(f"Need at least {ROLLING_DAYS} complete daily observations for rolling OLS")
    tenors = [f"{n}Y" for n in TENORS]
    x = design(daily).to_numpy()
    y = daily[tenors].to_numpy()
    estimates = []
    for end in range(ROLLING_DAYS, len(daily) + 1):
        window = slice(end - ROLLING_DAYS, end)
        x_window, y_window = x[window], y[window]
        coefficients = np.linalg.lstsq(x_window, y_window, rcond=None)[0]
        fitted = x_window @ coefficients
        errors = y_window - fitted
        scale = errors.std(axis=0)
        z = np.divide(errors[-1], scale, out=np.full(len(tenors), np.nan), where=scale > 0)
        estimates.append(np.stack([y_window[-1], fitted[-1], errors[-1], z], axis=1))
    estimates = np.array(estimates)
    return {tenor: pd.DataFrame(estimates[:, i], index=daily.index[ROLLING_DAYS - 1:],
                                columns=["Observed", "Fair value", "Residual", "Residual Z"])
            for i, tenor in enumerate(tenors)}


def fit(weekly, spot):
    if len(weekly) <= TRAIN_WEEKS:
        raise ValueError(f"Need over {TRAIN_WEEKS} complete weeks, received {len(weekly)}")
    x = design(weekly)
    if np.linalg.matrix_rank(x) != x.shape[1]:
        raise ValueError("The full-sample regressors are collinear")
    spot_x = design(spot.to_frame().T)
    forecast_x = x.shift(1)
    history, metrics, coefficients, scenarios = {}, [], {}, {}
    paper = weekly.loc[:PAPER_DATE]
    paper_x = design(paper)
    for tenor in [f"{n}Y" for n in TENORS]:
        y = weekly[tenor]
        model = sm.OLS(y, x).fit()
        residual = model.resid
        value = model.predict(spot_x).iloc[0]
        gap = spot[tenor] - value
        predictions = pd.Series(np.nan, index=y.index)
        for i in range(TRAIN_WEEKS, len(y)):
            window = slice(i - TRAIN_WEEKS, i)
            trained = sm.OLS(y.iloc[window], x.iloc[window]).fit()
            predictions.iloc[i] = trained.predict(forecast_x.iloc[[i]]).iloc[0]
        error = y - predictions
        historical = sm.OLS(paper[tenor], paper_x).fit()
        metrics.append({
            "Tenor": tenor, "Actual (bp)": spot[tenor], "Fair value (bp)": value,
            "Gap (bp)": gap, "Gap Z (52w)": (gap - residual.tail(52).mean()) / residual.tail(52).std(),
            "R²": model.rsquared, "Fit RMSE (bp)": np.sqrt((residual**2).mean()),
            "OOS RMSE (bp)": np.sqrt((error**2).mean()),
            "OOS no-change RMSE": np.sqrt(((y - y.shift()) ** 2).loc[error.dropna().index].mean()),
            "Jun-25 refit R²": historical.rsquared,
            "Jun-25 refit gap (bp)": historical.resid.iloc[-1],
        })
        coefficients[tenor] = model.params
        history[tenor] = pd.DataFrame({"Observed": y, "Fair value": model.fittedvalues,
                                       "Residual": residual, "OOS forecast": predictions,
                                       "OOS error": error,
                                       "52-week OOS RMSE": np.sqrt(error.pow(2).rolling(52).mean())})
        shock = pd.Series([5.0, 0.0, -3.0, -0.6], index=FEATURES)
        scenarios[tenor] = model.params[FEATURES] * shock
    vif = pd.DataFrame({"Driver": FEATURES, "VIF": [variance_inflation_factor(x.to_numpy(), i)
                                                    for i in range(1, len(x.columns))]})
    return pd.DataFrame(metrics), pd.DataFrame(coefficients), history, pd.DataFrame(scenarios), vif


def plot_panels(frames, series, unit, colors):
    chart = make_subplots(rows=2, cols=2, subplot_titles=list(frames))
    for i, (label, frame) in enumerate(frames.items()):
        row, col = divmod(i, 2)
        for name, color in zip(series, colors):
            values = frame[name].dropna()
            chart.add_trace(go.Scatter(x=values.index, y=values, name=name, legendgroup=name,
                                       showlegend=i == 0, mode="lines", line={"color": color}),
                            row=row + 1, col=col + 1)
        chart.update_yaxes(title_text=unit[i] if isinstance(unit, list) else unit, row=row + 1, col=col + 1)
        if series == ["Residual"]:
            chart.add_hline(y=0, line_color="#8192a3", line_dash="dot", row=row + 1, col=col + 1)
    chart.update_layout(height=615, template="plotly_white", margin=dict(t=40, l=45, r=25, b=45),
                        legend=dict(orientation="h", y=-0.10))
    return chart


def seasonality(residual):
    """Show the paper's seasonal comparison using the replication's residuals."""
    weekly = residual.groupby([residual.index.year, residual.index.isocalendar().week]).median().unstack(0)
    historical = weekly.loc[:, 2014:2024].median(axis=1)
    chart = go.Figure(go.Scatter(x=historical.index, y=historical, name="2014–24 median",
                                 line={"color": "#12344d"}))
    for year, color in zip(sorted({2025, residual.index[-1].year}), ["#d97706", "#0f766e"]):
        if year in weekly:
            points = weekly[year].dropna()
            chart.add_scatter(x=points.index, y=points, name=str(year), line={"color": color})
    chart.update_layout(template="plotly_white", height=360, xaxis_title="ISO week",
                        yaxis_title="10Y residual (bp)", margin=dict(t=20, l=55, r=25, b=45))
    return chart


def render(weekly, spot, coverage, result, sources, rolling):
    stats, betas, history, scenario, vif = result
    dates = f"{weekly.index.min():%d %b %Y} to {weekly.index.max():%d %b %Y}"
    paper = pd.DataFrame({"Tenor": ["2Y", "5Y", "10Y", "30Y"], "Published R²": [.75, .74, .81, .66],
                          "Published gap (bp)": [-10, -16, -18, -16],
                          "Published fit RMSE (bp)": [9.9, 8.9, 8.9, 11.0],
                          "Published OOS RMSE (bp)": [11.3, 10.0, 10.8, 13.6]})
    paper = paper.merge(stats[["Tenor", "Jun-25 refit R²", "Jun-25 refit gap (bp)"]], on="Tenor")
    table = lambda frame: df_to_html_table(frame, fmt="{:.2f}")
    overview = stats.drop(columns=["Jun-25 refit R²", "Jun-25 refit gap (bp)"])
    inputs = {name: weekly[[name]].rename(columns={name: "Weekly input"}) for name in FEATURES}
    latest = pd.DataFrame({"Driver": FEATURES, "Latest model input": spot[FEATURES].to_numpy()})
    source_dates = pd.DataFrame([{"Input": name, "Date": f"{when:%d %b %Y}"} for name, when in coverage.items()])
    scenario.loc["Total change (bp)"] = scenario.sum()
    days = (spot.name - coverage["Repo (observed)"]).days
    repo_label = escape(sources["repo"])
    repo_note = (" STOXX GC Pooling uses the broader ECB collateral basket. The German-specific "
                 "Bloomberg candidates did not supply usable history."
                 if sources["repo"] == "SGCPON Index" else "")
    fiscal_note = (f" IMF WEO vintages fill {sources['fiscal_fallback_days']:,} market dates where "
                   "Bloomberg lacked a forecast pair." if sources["fiscal_fallback_days"] else "")
    source = {key: escape(str(value)) for key, value in sources.items()}
    rolling_latest = pd.DataFrame({tenor: series.iloc[-1] for tenor, series in rolling.items()}).T
    rolling_latest = rolling_latest.rename_axis("Tenor").rename(columns={
        "Observed": "Actual (bp)", "Fair value": "Fair value (bp)", "Residual": "Residual (bp)"})
    sections = [
        ("Latest valuation", f"<p>Spread = €STR OIS minus German yield. A negative gap means cash is cheap versus swaps. "
         f"The latest mark carries the last four-week repo reading, which is {days} calendar days old.</p>"
         + df_to_html_table(overview, gradient_cols=["Gap (bp)", "Gap Z (52w)"], fmt="{:.2f}")),
        (f"{ROLLING_DAYS}-day rolling fair value",
         f"<p>Each close is fitted using the four drivers and the trailing {ROLLING_DAYS} daily observations, "
         "including that close. Residual is actual spread minus fitted spread. Positive means cash is rich "
         "versus swaps. The Z-score divides the residual by the standard deviation of the same window's fitted residuals.</p>"
         + df_to_html_table(rolling_latest, gradient_cols=["Residual (bp)", "Residual Z"], fmt="{:.2f}")),
        ("Historical fit", plot_panels(history, ["Observed", "Fair value"], "bp", ["#12344d", "#d97706"])),
        ("Residual history", plot_panels(history, ["Residual"], "bp", ["#2563eb"])),
        ("10Y residual seasonality", seasonality(history["10Y"]["Residual"])),
        ("Walk-forward evaluation", "<p>Each forecast uses a 156-week training window and the prior week's drivers. "
         "The no-change benchmark uses the prior week's spread. GDP and purchase data are the latest revised vintages.</p>"),
        ("Paper comparison", "<p>Published June 2025 figures are from Exhibits 1–2. The June 2025 refit uses the "
         "available common sample and the monitor's data definitions.</p>" + table(paper)),
        ("Drivers and coefficients", table(latest) + table(betas) + table(vif)
         + "<p>Coefficients are in bp per unit of input. VIF checks collinearity; the four published drivers are retained.</p>"),
        ("Scenario sensitivity", "<p>Illustrative shocks inspired by the paper: repo +5 bp, CISS unchanged, "
         "QE/GDP −3 percentage points and fiscal balance −0.6 percentage points. Each cell is the fitted spread change in bp.</p>"
         + table(scenario)),
        ("Data sources and timing", table(source_dates) + f"""
        <p><strong>Bloomberg market data.</strong> PX_LAST on EESWE and GTDEM for 2Y, 5Y, 10Y and 30Y.
        GTDEM benchmark yields can roll; the paper used interpolated constant-maturity par yields.
        Before October 2019, EUSWE EONIA swaps and the EONIA overnight fixing are adjusted by −8.5 bp.</p>
        <p><strong>Repo.</strong> Bloomberg {repo_label}.{repo_note} The model uses a 28-calendar-day average of matched repo minus
        €STR observations from {source['estr']}. Bloomberg histories use PX_LAST.
        <a href="https://www.stoxx.com/document/Indices/Common/Indexguide/stoxx_reference_rates_guide.pdf">STOXX methodology</a></p>
        <p><strong>Stress and QE.</strong> New CISS comes from {source['ciss']}.
        QE sums cumulative PSPP and PEPP net purchases and divides by trailing four-quarter nominal euro-area GDP.
        The respective series are {source['pspp']}, {source['pepp']} and {source['gdp']}.
        Month-end QE is lagged 10 days and quarter-end GDP 65 days to approximate availability.
        <a href="https://data.ecb.europa.eu/data/datasets/CISS">ECB CISS</a> ·
        <a href="https://data.ecb.europa.eu/data/datasets/OMO/OMO.M.I9.P.PSPP._Z.MNP._Z.EUR">PSPP</a> ·
        <a href="https://www.ecb.europa.eu/mopo/implement/pepp/html/index.en.html">PEPP</a></p>
        <p><strong>Fiscal.</strong> Current- and next-calendar-year German general government balance forecasts,
        weighted by the fraction of the calendar year elapsed. Latest source: {source['fiscal_spot']}.{fiscal_note}
        <a href="https://data.mendeley.com/datasets/259h4x738v/1">IMF forecast archive</a></p>
        <p><strong>Reference.</strong> Testa, Salford and Russo, <em>Long-Term German Swap Spread Fair Value Model</em>,
        Morgan Stanley, 26 June 2025. The spot model follows the paper's full-sample weekly OLS.
        The scenario shows model sensitivities; the paper also used proprietary issuance assumptions and market forwards.</p>"""),
    ]
    walk = plot_panels(history, ["Observed", "OOS forecast"], "bp", ["#12344d", "#d97706"])
    rmse = plot_panels(history, ["52-week OOS RMSE"], "bp", ["#a21caf"])
    drivers = plot_panels(inputs, ["Weekly input"], ["bp", "%", "%", "%"], ["#0f766e"])
    rolling_fit = plot_panels(rolling, ["Observed", "Fair value"], "bp", ["#12344d", "#d97706"])
    rolling_resid = plot_panels(rolling, ["Residual"], "bp", ["#2563eb"])
    extras = {f"{ROLLING_DAYS}-day rolling fair value": [rolling_fit, rolling_resid],
              "Walk-forward evaluation": [walk, rmse], "Drivers and coefficients": [drivers]}
    inline = True
    blocks = []
    for title, content in sections:
        blocks.append(f"<section><h2>{title}</h2>")
        figures = extras.get(title, [])
        if isinstance(content, str):
            blocks.append(content)
        else:
            figures = [content]
        for figure in figures:
            blocks.append(pio.to_html(figure, full_html=False, include_plotlyjs=inline,
                                      config={"responsive": True, "displaylogo": False}))
            inline = False
        blocks.append("</section>")
    description = f"Market close {spot.name:%d %b %Y} · Weekly fit {dates} · {len(weekly):,} observations"
    return page_template(REPORT_TITLE, description, "".join(blocks))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--as-of", default=datetime.now(ZoneInfo("Asia/Hong_Kong")).date().isoformat())
    parser.add_argument("--fiscal-csv", type=Path, default=OUTPUT / "germany_weo_fiscal_vintages.csv",
                        help="Released fiscal vintages with publication_date, target_year and forecast_value")
    parser.add_argument("--repo-ticker", help="Override the preferred Bloomberg repo ticker, quoted in percent")
    args = parser.parse_args()
    weekly, daily, spot, coverage, sources = build_panel(pd.Timestamp(args.as_of), args.fiscal_csv, args.repo_ticker)
    result = fit(weekly, spot)
    rolling = rolling_fair_value(daily)
    report = render(weekly, spot, coverage, result, sources, rolling)
    OUTPUT.mkdir(exist_ok=True)
    path = OUTPUT / f"German_Swap_Spread_Fair_Value_{spot.name:%Y%m%d}.html"
    temporary = path.with_suffix(".tmp")
    temporary.write_text(report, encoding="utf-8")
    temporary.replace(path)
    print("Predictor sources:", sources)
    print(result[0].round(2).to_string(index=False))
    print(path)


if __name__ == "__main__":
    main()
