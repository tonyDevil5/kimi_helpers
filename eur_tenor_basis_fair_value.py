"""Replicate the monthly EUR tenor-basis fair-value models in Exhibits 43–44."""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import QuantLib as ql
import statsmodels.api as sm
from plotly.subplots import make_subplots

import eur_forward_basis_monitor as curves
from eur_forward_basis_history import atomic_csv, fingerprint, read_csv
from html_report_utils import df_to_html_table, page_template
from swap_spread_report import _normalize_bdh

OUTPUT = Path(__file__).with_name("eur_tenor_basis_fair_value_output")
HISTORY = OUTPUT / "history"
ISSUANCE_WORKBOOK = OUTPUT / "Reverse_Yankee_Issuance.xlsx"
FORWARD_CACHE_VERSION = "forward-floating-basis-v1"
FORWARDS = ((1, 1), (3, 2), (5, 5), (15, 15))
ROLLING_DAYS = 120
HISTORY_OVERLAP = pd.Timedelta(days=7)
CREDIT = "iTraxx Crossover (bp)"
LIQ = "Excess liquidity (€tn)"
ISSUANCE = "Reverse Yankee share (%)"
MONTH_END_ISSUANCE = "Month-end Reverse Yankee share (%)"
SLOPE = "EUR swap 10s30s (bp)"
TICKERS = {CREDIT: "ITRX XOVER CDSI GEN 5Y Corp", LIQ: "ECBLXLIQ Index"}
PAPER_SPECS = {
    ("3s6s", "1Y1Y"): (CREDIT, LIQ),
    ("3s6s", "5Y5Y"): (ISSUANCE, SLOPE),
    ("3s6s", "15Y15Y"): (ISSUANCE, SLOPE),
    ("€STR/Euribor", "1Y1Y"): (CREDIT, LIQ),
    ("€STR/Euribor", "5Y5Y"): (CREDIT, SLOPE),
    ("€STR/Euribor", "15Y15Y"): (CREDIT, SLOPE),
}
SPECS = {
    (family, tenor): (tuple(dict.fromkeys(PAPER_SPECS[family, "1Y1Y"] + PAPER_SPECS[family, "5Y5Y"]))
                      if tenor == "3Y2Y" else PAPER_SPECS[family, tenor])
    for family in ("3s6s", "€STR/Euribor")
    for tenor in ("1Y1Y", "3Y2Y", "5Y5Y", "15Y15Y")
}
BASIS_FIELDS = {"3s6s": "float_3s6s_bp", "€STR/Euribor": "float_estr_eur3m_bp"}
PAPER_DATE = pd.Timestamp("2025-10-31")
# Published R², residual S.E., observed level, fitted level and coefficients.
PAPER_RESULTS = {
    ("3s6s", "1Y1Y"): (.50, 1.8, 8.2, 7.1, (8.41, .01, -1.71)),
    ("3s6s", "5Y5Y"): (.85, 4.2, 1.9, 4.6, (-2.26, .23, .10)),
    ("3s6s", "15Y15Y"): (.92, 3.5, -4.1, -2.7, (-7.58, .07, .14)),
    ("€STR/Euribor", "1Y1Y"): (.55, 3.2, 13.2, 13.2, (8.79, .04, -2.45)),
    ("€STR/Euribor", "5Y5Y"): (.45, 4.2, 9.3, 14.6, (-2.52, .05, .10)),
    ("€STR/Euribor", "15Y15Y"): (.65, 3.5, 8.3, 10.2, (2.01, .02, .15)),
}


def load_market(start, asof):
    from xbbg import blp

    tickers = [template.format(n=n) for n in curves.TENORS for template in curves.TEMPLATES.values()]
    tickers += list(TICKERS.values())
    print(f"Bloomberg quotes: {start} to {asof}", flush=True)
    raw = _normalize_bdh(blp.bdh(tickers=tickers, flds=["PX_LAST"], start_date=start, end_date=asof))
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    missing = sorted(set(tickers) - set(raw))
    if missing:
        raise ValueError(f"Missing Bloomberg PX_LAST series: {', '.join(missing)}")
    raw.index = pd.to_datetime(raw.index)
    return raw[tickers].apply(pd.to_numeric, errors="coerce").sort_index()


def update_market(path, start, asof, offline):
    cached = read_csv(path)
    if not cached.empty:
        cached = cached.set_index("date")
        cached.index = pd.to_datetime(cached.index)
    if offline:
        if cached.empty:
            raise ValueError("No saved Bloomberg history. Run once with Bloomberg connected.")
        return cached.loc[start:asof]

    eligible = cached.loc[:asof] if not cached.empty else cached
    refresh_start = start if eligible.empty else max(start, eligible.index[-1] - HISTORY_OVERLAP)
    fresh = load_market(refresh_start.date().isoformat(), asof.date().isoformat())
    if not eligible.empty and start + HISTORY_OVERLAP < eligible.index[0]:
        earlier = load_market(start.date().isoformat(), eligible.index[0].date().isoformat())
        fresh = fresh.combine_first(earlier)
    merged = fresh.combine_first(cached).sort_index()
    atomic_csv(merged.rename_axis("date").reset_index(), path)
    return merged.loc[start:asof]


def curve_quotes(raw, day):
    return [dict(tenor_years=n, **{name + "_pct": raw.at[day, template.format(n=n)]
                                   for name, template in curves.TEMPLATES.items()}) for n in curves.TENORS]


def price_snapshot(quotes, day, forwards):
    qdate = ql.DateParser.parseISO(day.date().isoformat())
    calibrated, fits = curves.build_curves(quotes, qdate)
    max_error = max(abs(fit["error_bps"]) for fit in fits)
    return [{"calibration_max_error_bp": max_error,
             **curves.forward_rates(calibrated, qdate, start, length, include_float_basis=True)}
            for start, length in forwards]


def cached_forward_marks(raw, dates, cache_path):
    existing = read_csv(cache_path)
    cache = {}
    if not existing.empty:
        for day, group in existing.groupby("date", sort=False):
            pairs = set(zip(group["start_years"], group["tenor_years"]))
            if (len(group) == len(pairs) and pairs.issubset(FORWARDS)
                    and group["curve_hash"].nunique() == 1
                    and group["cache_version"].eq(FORWARD_CACHE_VERSION).all()):
                cache[pd.Timestamp(day)] = group

    updated, selected = [], []
    extended = 0
    for day in dates:
        quotes = curve_quotes(raw, day)
        digest = fingerprint(quotes)
        stored = cache.get(day)
        if stored is not None and stored["curve_hash"].iat[0] != digest:
            stored = None
        available = set(zip(stored["start_years"], stored["tenor_years"])) if stored is not None else set()
        missing = [pair for pair in FORWARDS if pair not in available]
        if not missing:
            selected.append(stored)
            continue
        priced = pd.DataFrame(price_snapshot(quotes, day, missing)).assign(
            date=day.date().isoformat(), curve_hash=digest, cache_version=FORWARD_CACHE_VERSION)
        if stored is not None:
            extended += 1
            priced = pd.concat([stored, priced], ignore_index=True)
        updated.append(priced)
        selected.append(priced)
    if updated:
        fresh = pd.concat(updated, ignore_index=True)
        retained = existing.loc[~existing["date"].isin(fresh["date"])] if not existing.empty else existing
        atomic_csv(pd.concat([retained, fresh], ignore_index=True)
                   .sort_values(["date", "start_years", "tenor_years"]), cache_path)
    result = pd.concat(selected, ignore_index=True).drop(columns=["curve_hash", "cache_version"])
    result["date"] = pd.to_datetime(result["date"])
    return result.sort_values(["date", "start_years", "tenor_years"]), {
        "priced": len(updated) - extended, "extended": extended, "reused": len(dates) - len(updated)}


def issuance_share(path, asof):
    """Aggregate an IG EUR corporate/financial deal export with explicit coverage dates."""
    deals = pd.read_csv(path, dtype={"deal_id": str, "issuer_country": str})
    required = {"deal_id", "issue_date", "issuer_country", "amount_eur"}
    if required.difference(deals):
        raise ValueError(f"Issuance export requires columns {', '.join(sorted(required))}")
    deals["issue_date"] = pd.to_datetime(deals["issue_date"], errors="raise").dt.normalize()
    deals["amount_eur"] = pd.to_numeric(deals["amount_eur"], errors="raise")
    deals["issuer_country"] = deals["issuer_country"].str.strip().str.upper()
    if (deals[list(required)].isna().any().any() or deals["deal_id"].str.strip().eq("").any()
            or deals["deal_id"].duplicated().any() or not np.isfinite(deals["amount_eur"]).all()
            or deals["amount_eur"].le(0).any()
            or not deals["issuer_country"].str.fullmatch("[A-Z]{2}").all()):
        raise ValueError("Issuance rows need unique deal IDs, ISO alpha-2 countries and finite positive euro amounts")
    deals = deals.loc[deals["issue_date"] <= asof].copy()
    if deals.empty:
        raise ValueError("No issuance in the export as of the requested date")
    deals["us_amount"] = deals["amount_eur"].where(deals["issuer_country"] == "US", 0)
    first = deals["issue_date"].min().to_period("M")
    last = deals["issue_date"].max().to_period("M")
    # Require the export to bracket the 12-month window. Drop its first and last
    # months because the first and last recorded deals do not establish full coverage.
    periods = pd.period_range(first + 1, last - 1, freq="M")
    flows = deals.groupby(deals["issue_date"].dt.to_period("M"))[["amount_eur", "us_amount"]].sum()
    flows = flows.reindex(periods, fill_value=0)
    share = (100 * flows["us_amount"].div(flows["amount_eur"].replace(0, np.nan))).rolling(12).mean().dropna()
    if share.empty:
        raise ValueError("Issuance export lacks 12 complete months with positive total issuance")
    share.index = share.index.to_timestamp(how="end").normalize()
    return share


def workbook_issuance_share(path, asof):
    """Read the saved Excel predictor and check its cached values against the totals."""
    frame = pd.read_excel(path, sheet_name="Issuance", header=6, usecols="B:F")
    frame.columns = ["month", "us_issued", "total_issued", "monthly_share", "rolling_share"]
    frame = frame.loc[frame["month"].notna()].copy()
    frame.index = pd.to_datetime(frame.pop("month")).dt.to_period("M")
    if frame.index.has_duplicates:
        raise ValueError("Issuance workbook contains duplicate months")
    if frame.empty:
        return pd.Series(dtype=float, index=pd.DatetimeIndex([]))
    frame = frame.reindex(pd.period_range(frame.index.min(), frame.index.max(), freq="M"))
    frame = frame.loc[frame.index.to_timestamp(how="end").normalize() <= asof]
    flows = frame[["us_issued", "total_issued"]].apply(pd.to_numeric, errors="raise")
    invalid = ((flows["us_issued"] < 0) | (flows["total_issued"] < 0)
               | (flows["us_issued"] > flows["total_issued"]))
    if invalid.any() or np.isinf(flows.to_numpy()).any():
        raise ValueError("Issuance workbook amounts must be finite and 0 <= US issuance <= total issuance")
    expected = flows["us_issued"].div(flows["total_issued"].where(flows["total_issued"] > 0)).rolling(12).mean()
    saved = pd.to_numeric(frame["rolling_share"].replace("n.a.", np.nan), errors="raise")
    if not np.allclose(saved.to_numpy(dtype=float), expected.to_numpy(dtype=float),
                       rtol=0, atol=1e-10, equal_nan=True):
        raise ValueError("Saved Excel rolling shares do not match the issuance totals. Recalculate and save the workbook.")
    result = saved.dropna() * 100
    result.index = result.index.to_timestamp(how="end").normalize()
    return result


def market_snapshots(raw, asof, issuance, cache_path):
    calendar = ql.TARGET()
    pillar_tickers = [template.format(n=n) for n in curves.TENORS for template in curves.TEMPLATES.values()]
    valid = raw[pillar_tickers].dropna()
    valid = valid.loc[[calendar.isBusinessDay(ql.DateParser.parseISO(d.date().isoformat())) for d in valid.index]]
    if valid.empty:
        raise ValueError("No complete TARGET-day Bloomberg curve snapshots")
    last = valid.index[-1]
    monthly = valid.groupby(valid.index.to_period("M")).tail(1)
    month_end = pd.DatetimeIndex([
        pd.Timestamp(calendar.adjust(ql.DateParser.parseISO((d + pd.offsets.MonthEnd(0)).date().isoformat()),
                                     ql.Preceding).ISO()) for d in monthly.index])
    monthly = monthly.loc[(month_end <= asof) & ((month_end - monthly.index).days <= 7)]
    if len(monthly) < 36:
        raise ValueError(f"Need at least 36 completed month-end snapshots, got {len(monthly)}")

    dates = valid.index
    inputs = pd.DataFrame({
        name: raw[ticker].dropna().reindex(dates, method="ffill", tolerance=pd.Timedelta(days=7))
        for name, ticker in TICKERS.items()
    })
    inputs[LIQ] /= 1e6
    inputs[SLOPE] = (raw[curves.TEMPLATES["eur6m"].format(n=30)]
                     - raw[curves.TEMPLATES["eur6m"].format(n=10)]).reindex(dates) * 100
    if issuance is not None:
        inputs[ISSUANCE] = issuance.reindex(dates, method="ffill", tolerance=pd.Timedelta(days=62))
        # Historical monthly fits align by month; daily marks use only the
        # share from a month that had closed by the quote date.
        period_share = issuance.set_axis(issuance.index.to_period("M"))
        inputs[MONTH_END_ISSUANCE] = period_share.reindex(dates.to_period("M")).to_numpy()

    marks, audit = cached_forward_marks(raw, dates, cache_path)
    marks["monthly_fit"] = marks["date"].isin(monthly.index)
    snapshots = marks.join(inputs, on="date", validate="many_to_one")
    return snapshots, last, audit


def fit_models(snapshots, latest):
    stats, coefficients, comparison, histories = [], [], [], {}
    fitted_drivers = {}
    for (family, tenor), spec in SPECS.items():
        response = BASIS_FIELDS[family]
        panel = snapshots.loc[snapshots["forward"] == tenor].set_index("date")
        month_end = panel.loc[panel["monthly_fit"]].copy()
        if MONTH_END_ISSUANCE in month_end:
            month_end[ISSUANCE] = month_end[MONTH_END_ISSUANCE]
        drivers = list(spec)
        if ISSUANCE in drivers and (ISSUANCE not in panel or pd.isna(panel.loc[latest, ISSUANCE])
                                    or len(month_end[drivers].dropna()) < 36):
            drivers.remove(ISSUANCE)
        fitted_drivers[family, tenor] = drivers
        sample = month_end[[response, *drivers]].dropna()
        if len(sample) < 36:
            raise ValueError(f"{family} {tenor} has only {len(sample)} complete months")
        x = sm.add_constant(sample[drivers], has_constant="add")
        if np.linalg.matrix_rank(x) != x.shape[1]:
            raise ValueError(f"{family} {tenor} model has collinear predictors")
        model = sm.OLS(sample[response], x).fit()
        scoring = panel.loc[:, drivers].dropna()
        fitted = model.predict(sm.add_constant(scoring, has_constant="add"))
        historical_fits = model.fittedvalues.drop(index=latest, errors="ignore")
        fitted = historical_fits.combine_first(fitted)
        actual = panel[response]
        residual = actual - fitted
        if latest not in fitted.index:
            raise ValueError(f"{family} {tenor} has missing latest predictors")
        residual_se = np.sqrt(model.mse_resid)
        label = f"{family} {tenor}"
        published = PAPER_RESULTS.get((family, tenor))
        paper_r2, paper_se, paper_mark, paper_fit, paper_coeff = published or (None, None, None, None, ())
        near = actual.loc[latest - pd.DateOffset(months=3):]
        stats.append({"Basis": family, "Forward": tenor,
                      "Specification": ", ".join(drivers),
                      "Actual (bp)": actual.at[latest], "Fair value (bp)": fitted.at[latest],
                      "Residual (bp)": residual.at[latest], "Residual Z": residual.at[latest] / residual_se,
                      "3m low (bp)": near.min(), "3m high (bp)": near.max(), "R²": model.rsquared,
                      "Paper R²": paper_r2, "Residual S.E. (bp)": residual_se,
                      "Paper S.E. (bp)": paper_se, "Months": str(len(sample)),
                      "Fit sample": f"{sample.index.min():%b %Y} – {sample.index.max():%b %Y}"})
        paper_beta = dict(zip(["const", *spec], paper_coeff))
        for predictor in ["const", *spec]:
            coefficients.append({"Model": label, "Term": predictor, "Estimated beta": model.params.get(predictor),
                                 "p-value": model.pvalues.get(predictor), "Exhibit 43 beta": paper_beta.get(predictor)})
        vintage = sample.loc[:PAPER_DATE]
        if published and len(vintage) >= 36 and vintage.index[-1].to_period("M") == PAPER_DATE.to_period("M"):
            vintage_x = x.loc[vintage.index]
            refit = sm.OLS(vintage[response], vintage_x).fit()
            comparison.append({"Model": label, "Paper observed (bp)": paper_mark,
                               "QuantLib observed (bp)": vintage[response].iloc[-1],
                               "Paper fair value (bp)": paper_fit, "Refit fair value (bp)": refit.fittedvalues.iloc[-1],
                               "Paper R²": paper_r2, "Refit R²": refit.rsquared})
        chart_dates = panel.index[panel["monthly_fit"] | (panel.index >= latest - pd.DateOffset(months=3))]
        histories[label] = pd.DataFrame({"Observed": actual, "Fair value": fitted,
                                        "Residual": residual}).reindex(chart_dates)
    return pd.DataFrame(stats), pd.DataFrame(coefficients), pd.DataFrame(comparison), histories, fitted_drivers


def rolling_models(snapshots, fitted_drivers):
    latest_rows, histories = [], {}
    for (family, tenor), drivers in fitted_drivers.items():
        response = BASIS_FIELDS[family]
        panel = snapshots.loc[snapshots["forward"] == tenor].set_index("date")
        sample = panel[[response, *drivers]].dropna()
        x = sm.add_constant(sample[drivers], has_constant="add").to_numpy()
        y = sample[response].to_numpy()
        fits = []
        for end in range(ROLLING_DAYS, len(sample) + 1):
            window = slice(end - ROLLING_DAYS, end)
            beta, _, rank, _ = np.linalg.lstsq(x[window], y[window], rcond=None)
            if rank < x.shape[1]:
                fits.append((np.nan, np.nan, np.nan))
                continue
            predicted = x[window] @ beta
            errors = y[window] - predicted
            scale = errors.std()
            fits.append((predicted[-1], errors[-1], errors[-1] / scale if scale > 1e-12 else np.nan))
        history = pd.DataFrame(fits, index=sample.index[ROLLING_DAYS-1:],
                               columns=["Fair value", "Residual", "Residual Z"]).reindex(panel.index)
        history["Observed"] = panel[response]
        last = history.iloc[-1]
        latest_rows.append({"Basis": family, "Forward": tenor, "Specification": ", ".join(drivers),
                            "Actual (bp)": last["Observed"], "Fair value (bp)": last["Fair value"],
                            "Residual (bp)": last["Residual"], "Residual Z": last["Residual Z"]})
        histories[f"{family} {tenor}"] = history
    return pd.DataFrame(latest_rows), histories


def basis_chart(histories, columns=("Observed", "Fair value"), inline=False):
    chart = make_subplots(rows=2, cols=len(FORWARDS), subplot_titles=list(histories), vertical_spacing=.18)
    colors = {"Residual": "#2563eb", "Residual Z": "#7c3aed", "Observed": "#12344d", "Fair value": "#d97706"}
    for i, frame in enumerate(histories.values()):
        row, col = divmod(i, len(FORWARDS))
        for name in columns:
            chart.add_trace(go.Scatter(x=frame.index, y=frame[name], name=name, legendgroup=name,
                                       showlegend=i == 0, line={"color": colors[name]}, mode="lines"),
                            row=row + 1, col=col + 1)
        if len(columns) == 1:
            chart.add_hline(y=0, line_dash="dot", line_color="#8192a3", row=row + 1, col=col + 1)
        chart.update_yaxes(title_text="Z-score" if "Residual Z" in columns else "bp", row=row + 1, col=col + 1)
    chart.update_layout(height=600, template="plotly_white", margin=dict(t=35, l=48, r=25, b=50),
                        legend=dict(orientation="h", y=-.11))
    return pio.to_html(chart, full_html=False, include_plotlyjs=inline,
                       config={"responsive": True, "displaylogo": False})


def predictor_chart(snapshots):
    drivers = [(CREDIT, "bp"), (LIQ, "€tn"), (ISSUANCE, "%"), (SLOPE, "bp")]
    values = snapshots.drop_duplicates("date").set_index("date")
    chart = make_subplots(rows=2, cols=2, shared_xaxes=True,
                          subplot_titles=[name for name, _ in drivers], vertical_spacing=.16)
    for i, (name, unit) in enumerate(drivers):
        row, col = divmod(i, 2)
        series = values.get(name, pd.Series(np.nan, index=values.index))
        chart.add_scatter(x=series.index, y=series, name=name, mode="lines", showlegend=False,
                          line={"color": "#12344d", "shape": "hv" if name == ISSUANCE else "linear"},
                          hovertemplate=f"%{{x|%d %b %Y}}<br>%{{y:.2f}} {unit}<extra></extra>",
                          row=row + 1, col=col + 1)
        chart.update_yaxes(title_text=unit, row=row + 1, col=col + 1)
        if not series.notna().any():
            chart.add_annotation(text="No observations", x=.5, y=.5, xref="x domain", yref="y domain",
                                 showarrow=False, row=row + 1, col=col + 1)
    chart.update_layout(height=560, template="plotly_white", margin=dict(t=40, l=54, r=25, b=45))
    return pio.to_html(chart, full_html=False, include_plotlyjs=False,
                       config={"responsive": True, "displaylogo": False})


def report(snapshots, latest, result, rolling, issuance_path, issuance):
    stats, betas, comparison, histories, fitted_drivers = result
    rolling_stats, rolling_histories = rolling
    today = snapshots.loc[snapshots["date"] == latest]
    rates = today[["forward", "estr_pct", "eur3m_pct", "eur6m_pct",
                   "float_3s6s_bp", "float_estr_eur3m_bp",
                   "eur6m_minus_eur3m_bps", "eur3m_minus_estr_bps"]].rename(columns={
        "forward": "Forward", "estr_pct": "€STR (%)", "eur3m_pct": "3M Euribor (%)",
        "eur6m_pct": "6M Euribor (%)", "float_3s6s_bp": "3s6s basis (bp)",
        "float_estr_eur3m_bp": "€STR/Euribor basis (bp)", "eur6m_minus_eur3m_bps": "6M − 3M par (bp)",
        "eur3m_minus_estr_bps": "3M − €STR par (bp)"})
    fields = [CREDIT, LIQ, SLOPE] + ([ISSUANCE] if ISSUANCE in today else [])
    current = pd.DataFrame({"Driver": fields, "Latest": today.iloc[0][fields].to_numpy()})
    table = df_to_html_table
    if issuance is None:
        note = ("The issuance workbook has no usable saved 12-month share."
                if issuance_path else "The regression has no issuance input.")
    else:
        note = f"Issuance source is {escape(issuance_path.name)}, through {issuance.index[-1]:%B %Y}."
    reduced = [f"{family} {tenor}" for (family, tenor), drivers in fitted_drivers.items()
               if ISSUANCE in SPECS[family, tenor] and ISSUANCE not in drivers]
    if reduced:
        note += f" Issuance was unavailable for {', '.join(reduced)}. The table lists the drivers used."
    sections = [
        ("Latest fair value", f"<p>{note}</p><p>Residual equals observed minus fitted basis. "
         "Negative means the basis is tighter than fair value. Residual Z divides the gap by the fit's residual standard error.</p>"
         + table(stats, gradient_cols=["Residual (bp)", "Residual Z"], fmt="{:.2f}")),
        ("120-day rolling fair value",
         "<p>Each fit uses 120 complete daily observations including the marked close, with the same "
         "predictors as the monthly model. Daily issuance uses the latest completed month. Residual is "
         "observed minus fitted. Z divides it by the standard deviation of residuals in the same window. "
         "Windows with collinear predictors have no estimate.</p>"
         + table(rolling_stats, gradient_cols=["Residual (bp)", "Residual Z"], fmt="{:.2f}")),
        ("120-day rolling residuals", basis_chart(rolling_histories, ("Residual",), inline=True)),
        ("120-day rolling residual Z-scores", basis_chart(rolling_histories, ("Residual Z",))),
        ("Observed versus fair value", basis_chart(histories)),
        ("Residuals", basis_chart(histories, ("Residual",))),
        ("Forward swap rates", table(rates, fmt="{:.4f}")),
        ("October 2025 paper comparison", "<p>Refit through the date used by Exhibit 44. "
         "Model specifications match the latest fair-value table.</p>"
         + (table(comparison, fmt="{:.2f}") if not comparison.empty else "<p>Outside the available fit period.</p>")),
        ("Drivers and estimated coefficients", table(current, fmt="{:.3f}") + table(betas, fmt="{:.3f}")),
        ("Predictor history", "<p>Daily values aligned to Bloomberg curve dates. Reverse Yankee issuance "
         "shows the 12-month average from the latest completed month at each date.</p>"
         + predictor_chart(snapshots)),
        ("Method and Bloomberg inputs", f"""
        <p>Exhibit 43 monthly OLS specifications are estimated on the last valid TARGET close in each
        completed month from 2016. The charts add recent daily marks computed with the same monthly-fit coefficients.
        The 5Y5Y €STR/Euribor regression includes 10s30s as shown in the Exhibit 43 coefficient table.
        Each 3Y2Y regression uses the combined predictor set of its 1Y1Y and 5Y5Y models.</p>
        <p>QuantLib {ql.__version__} bootstraps a €STR OIS discount curve and separate 3M and 6M Euribor
        projection curves from 45 Bloomberg PX_LAST spot swap quotes. It prices forward-starting swaps
        from TARGET spot (T+2) using their dated cashflows. Spot pillars (years) are {', '.join(map(str, curves.TENORS))}.
        The max absolute repricing error across all snapshots was {snapshots['calibration_max_error_bp'].max():.8f} bp.</p>
        <p>Bloomberg curve tickers are EESWE{{n}} BGN Curncy, EUSW{{n}}V3 BGN Curncy and EUSA{{n}} BGN Curncy.
        The pre-October 2019 EESWE history is Bloomberg's €STR-equivalent back history, checked against
        EONIA OIS less 8.5 bp on sample dates. The regression uses curve-implied floating-leg margins.
        For 3s6s, equate 6M Euribor PV to 3M Euribor PV plus a spread on the quarterly 3M leg.
        For €STR/Euribor, equate 3M Euribor PV to compounded €STR PV plus a spread on the annual €STR leg.
        Both use common €STR discounting. The paper does not specify the exact leg conventions.
        The forward-rate table also shows the simple par-rate differences, which reflect the fixed-leg day counts.</p>
        <p>Credit is ITRX XOVER CDSI GEN 5Y Corp in bp. ECBLXLIQ Index is divided by one million to express
        Eurosystem excess liquidity in €tn and the last available release is used. EUR 10s30s is EUSA30 minus
        EUSA10 in bp. The reverse-Yankee input, when present, is a trailing 12-month mean of monthly US-parent
        gross EUR issuance shares. The workbook defines US issuers by country of incorporation. The legacy
        deal CSV accepts ultimate-parent country. The universe is EUR investment-grade corporate and financial deals,
        including matured bonds. It measures issuance and cannot verify the hedges attached to each deal.</p>
        <p>Reference: Morgan Stanley, <em>2026 European Rates Outlook</em>, “Tenor basis: 3s6s and €STR/Euribor”,
        pages 25–27, Exhibits 41–47.</p>"""),
    ]
    content = "".join(f"<section><h2>{heading}</h2>{body}</section>" for heading, body in sections)
    return page_template("EUR Tenor Basis Fair Value", f"Bloomberg close {latest:%d %b %Y} · Monthly OLS · QuantLib forwards", content)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default="2016-01-01")
    parser.add_argument("--asof", default=datetime.now(timezone(timedelta(hours=8))).date().isoformat())
    parser.add_argument("--offline", action="store_true", help="Use local market quotes without querying Bloomberg")
    issuance_options = parser.add_mutually_exclusive_group()
    issuance_options.add_argument("--issuance-xlsx", type=Path,
                                  help="Workbook with saved values on the Issuance tab; uses the local workbook by default")
    issuance_options.add_argument("--issuance-csv", type=Path,
                        help="Bloomberg export filtered to gross EUR IG corporate and financial deals, with "
                             "deal_id, issue_date, issuer_country (ultimate parent, ISO alpha-2), amount_eur")
    args = parser.parse_args()
    start = pd.Timestamp(args.start)
    asof = pd.Timestamp(args.asof)
    issuance_path = args.issuance_csv or args.issuance_xlsx
    if issuance_path is None and ISSUANCE_WORKBOOK.exists():
        issuance_path = ISSUANCE_WORKBOOK
    if args.issuance_csv:
        issuance = issuance_share(issuance_path, asof)
    elif issuance_path:
        issuance = workbook_issuance_share(issuance_path, asof)
        if issuance.empty:
            issuance = None
    else:
        issuance = None
    HISTORY.mkdir(parents=True, exist_ok=True)
    raw = update_market(HISTORY / "bloomberg_quotes.csv", start, asof, args.offline)
    snapshots, latest, audit = market_snapshots(raw, asof, issuance, HISTORY / "quantlib_forwards.csv")
    result = fit_models(snapshots, latest)
    rolling = rolling_models(snapshots, result[-1])
    document = report(snapshots, latest, result, rolling, issuance_path, issuance)
    OUTPUT.mkdir(exist_ok=True)
    date_tag = f"{latest:%Y%m%d}"
    raw_used = raw.loc[pd.DatetimeIndex(snapshots["date"].unique())].rename_axis("date").reset_index()
    atomic_csv(raw_used, OUTPUT / f"EUR_Tenor_Basis_Bloomberg_Inputs_{date_tag}.csv")
    atomic_csv(snapshots, OUTPUT / f"EUR_Tenor_Basis_QuantLib_Forwards_{date_tag}.csv")
    path = OUTPUT / f"EUR_Tenor_Basis_Fair_Value_{date_tag}.html"
    temporary = path.with_suffix(".html.tmp")
    temporary.write_text(document, encoding="utf-8")
    temporary.replace(path)
    print(f"QuantLib curve dates: {audit['priced']} priced, {audit['extended']} extended, {audit['reused']} reused")
    for frame in (result[0], rolling[0]):
        text = frame.to_string(index=False, float_format="{:.2f}".format)
        try:
            print(text)
        except UnicodeEncodeError:
            print(text.encode("ascii", "replace").decode("ascii"))
    print(path)


if __name__ == "__main__":
    main()
