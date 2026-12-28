"""Fixed-income carry and efficient frontier monitor."""

import argparse
from dataclasses import dataclass
from html import escape
from pathlib import Path
from socket import create_connection

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy.optimize import minimize

from swap_spread_report import _normalize_bdh


HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "efficient_frontier_output"
UST_CACHE = HERE / "ust_swap_spread_fair_value_output/v2/bloomberg_history.csv"
JPM_WORKBOOK = HERE.parent / "mbs_data/mbs_rv.xlsx"
TENORS = (2, 5, 7, 10)
USD_CASH = 4.20
TRADING_DAYS_PER_YEAR = 252
CMO_TICKER = "GNR 2025-188 FC Mtge"
CMO_YIELD_FIELD = "YLD_YTM_MID"
CMO_YIELD_COLUMN = f"{CMO_TICKER} | {CMO_YIELD_FIELD}"
GOVERNMENT_BONDS = {
    "10Y UST": ("GT10 Govt", None),
    "10Y JGB": ("GTJPY10Y Govt", "MUTKCALM Index"),
    "10Y Bund": ("GTDEM10Y Govt", "ESTRON Index"),
    "10Y AUD": ("GACGB10 Index", "RBACOR Index"),
}


@dataclass
class Instrument:
    name: str
    level: pd.Series
    carry: pd.Series
    risk_level: pd.Series
    duration: float | pd.Series
    source: str
    quote_type: str = "Yield (%)"
    spread_position: bool = False
    price_position: bool = False

    def daily_moves(self, dates):
        marks = self.risk_level.reindex(dates)
        if self.price_position:
            return marks.pct_change(fill_method=None) * 100
        duration = self.duration
        if isinstance(duration, pd.Series):
            duration = duration.reindex(dates).shift()
        return marks.diff() * duration * (1 if self.spread_position else -1)


def market_tickers():
    tickers = {CMO_TICKER}
    for tenor in TENORS:
        tickers.update((f"USSFCT{tenor:02d} BGN Curncy", f"EESWE{tenor} Curncy",
                        f"GTFRF{tenor}Y Govt", f"GT{tenor} Govt", f"USOSFR{tenor} Curncy"))
    for bond, funding in GOVERNMENT_BONDS.values():
        tickers.add(bond)
        if funding:
            tickers.add(funding)
    return sorted(tickers)


def clean_history(frame):
    frame = frame.copy()
    frame.index = pd.to_datetime(frame.index, errors="raise").normalize()
    if frame.index.has_duplicates:
        raise ValueError("History contains duplicate dates")
    return frame.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).sort_index()


def bloomberg_history(as_of, lookback):
    # Test the Desktop API listener before starting xbbg's connection retries.
    with create_connection(("127.0.0.1", 8194), timeout=2):
        pass
    from xbbg import blp

    start = as_of - pd.offsets.BDay(lookback + 5)
    dates = {"start_date": start.strftime("%Y-%m-%d"), "end_date": as_of.strftime("%Y-%m-%d")}

    def fetch(tickers, field):
        history = _normalize_bdh(blp.bdh(tickers=tickers, flds=[field], **dates))
        if isinstance(history.columns, pd.MultiIndex):
            history.columns = history.columns.get_level_values(0)
        return clean_history(history)

    price_history = fetch(market_tickers(), "PX_LAST")
    cmo_yield_history = fetch([CMO_TICKER], CMO_YIELD_FIELD).rename(
        columns={CMO_TICKER: CMO_YIELD_COLUMN}
    )
    return price_history.join(cmo_yield_history, how="outer")


def load_market(args, as_of):
    history = pd.DataFrame(index=pd.DatetimeIndex([]))
    notes = []
    cache = args.output / "market_history.csv"
    for path in (UST_CACHE, cache, args.market_csv):
        if path is not None and path.is_file():
            newer = clean_history(pd.read_csv(path, index_col=0))
            history = newer.combine_first(history)
            notes.append(f"Read {path.name}")
        elif path == args.market_csv and path is not None:
            raise FileNotFoundError(path)
    if not args.offline:
        try:
            fresh = bloomberg_history(as_of, args.lookback_days)
            if fresh.dropna(how="all").empty:
                notes.append("Bloomberg returned no quotes. Using available local history.")
            else:
                history = fresh.combine_first(history)
                history.to_csv(cache, index_label="date")
                notes.append(f"Bloomberg returned {fresh.dropna(axis=1, how='all').shape[1]} series.")
        except OSError as exc:
            notes.append(f"Bloomberg Desktop API unavailable ({exc}). Using available local history.")
    else:
        notes.append("Offline run using local history.")
    return history.reindex(columns=[*market_tickers(), CMO_YIELD_COLUMN]).loc[:as_of], notes


def par_duration(yield_pct, years):
    """Approximate modified duration of a par bond with semiannual coupons."""
    half_year_yield = yield_pct / 200
    periods = 2 * years
    duration = sum((1 + half_year_yield) ** (-period) for period in range(1, periods + 1)) / 2
    return duration.where(half_year_yield > -1)


def build_instruments(market, jpm, agency):
    instruments = []
    for tenor in TENORS:
        quote = f"USSFCT{tenor:02d} BGN Curncy"
        treasury = f"GT{tenor} Govt"
        swap = f"USOSFR{tenor} Curncy"
        if market[quote].notna().any():
            spread = market[quote] / 100
            source = quote
        else:
            spread = market[swap] - market[treasury]
            source = f"{swap} − {treasury}"
        instruments.append(Instrument(f"{tenor}Y UST swap spread", spread * 100, -spread, spread,
                                      par_duration(market[treasury], tenor), source,
                                      "Spread (bp)", spread_position=True))
    for tenor in TENORS:
        swap, bond = f"EESWE{tenor} Curncy", f"GTFRF{tenor}Y Govt"
        spread = market[swap] - market[bond]
        instruments.append(Instrument(f"{tenor}Y OAT vs €STR", spread * 100, -spread, spread,
                                      par_duration(market[bond], tenor), f"{swap} − {bond}",
                                      "Spread (bp)", spread_position=True))
    for name, (bond, funding) in GOVERNMENT_BONDS.items():
        yield_pct = market[bond]
        # Limit funding carry-forward to a week for holidays and slower fixings.
        funded_at = USD_CASH
        if funding and len(market):
            calendar = pd.date_range(market.index.min(), market.index.max())
            funded_at = market[funding].reindex(calendar).ffill(limit=7).reindex(market.index)
        source = f"{bond} / {funding or '4.20% USD cash assumption'}"
        instruments.append(Instrument(name, yield_pct, yield_pct - funded_at, yield_pct,
                                      par_duration(yield_pct, 10), source))
    tba_yield, tba_price = jpm[f"{agency} 6 Yield"], jpm[f"{agency} 6 Price"]
    instruments.append(Instrument(f"{agency} 6.0 TBA", tba_yield, tba_yield - USD_CASH,
                                  tba_price.where(tba_price.gt(0)), 1.0,
                                  f"JPM {agency} 6 Yield / Price", price_position=True))
    cmo_yield = market[CMO_YIELD_COLUMN]
    cmo_price = market[CMO_TICKER]
    instruments.append(Instrument(CMO_TICKER, cmo_yield, cmo_yield - USD_CASH,
                                  cmo_price.where(cmo_price.gt(0)), 1.0,
                                  f"Bloomberg {CMO_YIELD_FIELD} / PX_LAST", price_position=True))
    return instruments


def collect_snapshot(instruments, as_of, lookback, min_days, max_age):
    dates = pd.bdate_range(end=as_of, periods=lookback + 1)
    rows = []
    returns = {}
    for instrument in instruments:
        level = instrument.level.dropna()
        carry = instrument.carry.dropna()
        risk = instrument.risk_level.dropna()
        quote_date = level.index[-1] if len(level) else pd.NaT
        risk_date = risk.index[-1] if len(risk) else pd.NaT
        moves = instrument.daily_moves(dates).iloc[1:]
        current_carry = carry.reindex([quote_date]).iloc[0]
        if level.empty:
            status = "Missing quote"
        elif pd.notna(quote_date) and (as_of - quote_date).days > max_age:
            status = "Stale quote"
        elif pd.isna(current_carry):
            status = "Missing funding at quote date"
        elif pd.isna(risk_date) or (as_of - risk_date).days > max_age:
            status = "Missing or stale risk history"
        elif moves.count() < min_days:
            status = "Insufficient daily history"
        elif moves.std() <= 1e-10:
            status = "No observed risk variation"
        else:
            status = "Included"
            returns[instrument.name] = moves
        rows.append({
            "Instrument": instrument.name, "Quote": level.iloc[-1] if len(level) else np.nan,
            "Units": instrument.quote_type, "Quote date": quote_date, "Risk date": risk_date,
            "Price": risk.iloc[-1] if instrument.price_position and len(risk) else np.nan,
            "Annual carry (%)": current_carry, "Modeled return (%)": USD_CASH + current_carry,
            "Standalone vol (%)": moves.std() * np.sqrt(TRADING_DAYS_PER_YEAR),
            "Daily moves": moves.count(),
            "Status": status, "Source": instrument.source,
        })
    return pd.DataFrame(rows).set_index("Instrument"), pd.DataFrame(returns, index=dates[1:]).dropna()


def efficient_frontier(snapshot, daily, min_days, points=45):
    if daily.shape[1] < 2 or len(daily) < min_days:
        return pd.DataFrame(), pd.DataFrame()
    labels = daily.columns
    means = snapshot.loc[labels, "Modeled return (%)"].to_numpy()
    covariance = daily.cov().to_numpy() * TRADING_DAYS_PER_YEAR
    count = len(labels)
    bounds = [(0, 1)] * count
    total_weight = {"type": "eq", "fun": lambda w: w.sum() - 1,
                    "jac": lambda w: np.ones(count)}
    variance = lambda w: float(w @ covariance @ w)
    gradient = lambda w: 2 * covariance @ w
    minimum = minimize(variance, np.ones(count) / count, jac=gradient, method="SLSQP",
                       bounds=bounds, constraints=[total_weight], options={"ftol": 1e-12})
    if not minimum.success:
        raise RuntimeError(f"Minimum variance calculation failed: {minimum.message}")
    weights = [minimum.x]
    lowest = float(minimum.x @ means)
    highest = float(means.max())
    if highest > lowest + 1e-8:
        max_return = np.eye(count)[means.argmax()]
        for target in np.linspace(lowest, highest, points)[1:]:
            fraction = (target - lowest) / (highest - lowest)
            initial = (1 - fraction) * minimum.x + fraction * max_return
            return_floor = {"type": "ineq", "fun": lambda w: w @ means - target,
                            "jac": lambda w: means}
            result = minimize(variance, initial, jac=gradient, method="SLSQP", bounds=bounds,
                              constraints=[total_weight, return_floor], options={"ftol": 1e-12})
            if not result.success or abs(result.x.sum() - 1) > 1e-7 or result.x @ means < target - 1e-7:
                raise RuntimeError(f"Frontier calculation failed at {target:.4f}%: {result.message}")
            weights.append(result.x)
    allocations = pd.DataFrame(weights, columns=labels)
    frontier = pd.DataFrame({
        "Annual vol (%)": np.sqrt([max(variance(w), 0) for w in weights]),
        "Modeled return (%)": allocations.to_numpy() @ means,
    })
    return frontier, allocations


def tangency_weights(snapshot, daily):
    """Maximize positive carry Sharpe for long-only, fully invested weights."""
    carry = snapshot.loc[daily.columns, "Annual carry (%)"].to_numpy()
    best_carry = int(carry.argmax())
    if carry[best_carry] <= 0:
        return None
    covariance = daily.cov().to_numpy() * TRADING_DAYS_PER_YEAR
    # Fix scaled excess return at one, minimize variance, then normalize the weights.
    target = carry / carry[best_carry]
    initial = np.zeros(len(carry))
    initial[best_carry] = 1
    result = minimize(
        lambda w: float(w @ covariance @ w), initial,
        jac=lambda w: 2 * covariance @ w, method="SLSQP",
        bounds=[(0, None)] * len(carry),
        constraints=[{"type": "eq", "fun": lambda w: w @ target - 1, "jac": lambda w: target}],
        options={"ftol": 1e-12},
    )
    if not result.success or abs(result.x @ target - 1) > 1e-7:
        raise RuntimeError(f"Tangency portfolio calculation failed: {result.message}")
    return pd.Series(result.x / result.x.sum(), index=daily.columns)


def render(snapshot, daily, frontier, allocations, as_of, notes, args):
    included = snapshot["Status"].eq("Included")
    table = snapshot.reset_index().copy()
    for col in ("Quote date", "Risk date"):
        table[col] = table[col].dt.strftime("%Y-%m-%d").fillna("—")
    universe = table.to_html(index=False, na_rep="—", border=0, float_format=lambda x: f"{x:.2f}")
    coverage = f"{included.sum()} of {len(snapshot)} instruments eligible"
    if len(daily):
        coverage += f" · {len(daily)} common daily moves through {daily.index[-1]:%d %b %Y}"
    chart = ""
    portfolios = ""
    if not frontier.empty:
        covariance_vol = daily.std() * np.sqrt(TRADING_DAYS_PER_YEAR)
        individual = snapshot.loc[daily.columns]
        tangent = tangency_weights(snapshot, daily)
        plot_points = frontier.copy()
        plot_points["Weights"] = [
            "<br>".join(f"{name} {weight:.1%}" for name, weight in row.items() if weight >= 0.001)
            for _, row in allocations.iterrows()
        ]
        fig = go.Figure()
        if tangent is not None:
            covariance = daily.cov() * TRADING_DAYS_PER_YEAR
            tangent_vol = np.sqrt(max(float(tangent @ covariance @ tangent), 0))
            tangent_return = float(tangent @ individual["Modeled return (%)"])
            if tangent_vol > 1e-10:
                sharpe = (tangent_return - USD_CASH) / tangent_vol
                tangent_details = "<br>".join(
                    f"{name} {weight:.1%}" for name, weight in tangent.items() if weight >= 0.001
                )
                # Include the separately optimized point in the drawn frontier.
                plot_points.loc[len(plot_points)] = [tangent_vol, tangent_return, tangent_details]
                plot_points = plot_points.sort_values("Annual vol (%)")
                line_end = 2 * tangent_vol
                fig.add_scatter(x=[0, line_end], y=[USD_CASH, USD_CASH + sharpe * line_end],
                                mode="lines+markers", name="Cash tangent line",
                                line=dict(color="#a55308", width=2, dash="dash"),
                                marker=dict(size=[7, 0]),
                                hovertemplate=f"Cash baseline {USD_CASH:.2f}% · Sharpe {sharpe:.2f}<extra></extra>")
        fig.add_scatter(x=plot_points["Annual vol (%)"], y=plot_points["Modeled return (%)"],
                        mode="lines+markers", name="Efficient frontier", text=plot_points["Weights"],
                        line=dict(color="#00866a", width=3), marker=dict(size=5),
                        hovertemplate="Vol %{x:.2f}% · Return %{y:.2f}%<br>%{text}<extra></extra>")
        fig.add_scatter(x=covariance_vol, y=individual["Modeled return (%)"], mode="markers",
                        name="Individual instruments", text=individual.index, marker=dict(color="#456ba5", size=9),
                        hovertemplate="%{text}<br>Vol %{x:.2f}% · Return %{y:.2f}%<extra></extra>")
        if tangent is not None and tangent_vol > 1e-10:
            fig.add_scatter(x=[tangent_vol], y=[tangent_return], mode="markers+text",
                            name="Tangency portfolio", text=[f"Max Sharpe {sharpe:.2f}"],
                            textposition="top right", customdata=[tangent_details],
                            marker=dict(color="#a55308", size=13, symbol="diamond",
                                        line=dict(color="white", width=1)),
                            hovertemplate="%{text}<br>Vol %{x:.3f}% · Return %{y:.3f}%"
                                          "<br>%{customdata}<extra></extra>")
        fig.update_layout(template="plotly_white", height=470, xaxis_title="Annualized volatility from daily returns (%)",
                          yaxis_title="Modeled annual return (%)", legend=dict(orientation="h"),
                          margin=dict(l=65, r=25, t=25, b=60))
        chart = fig.to_html(full_html=False, include_plotlyjs=True, config={"displaylogo": False})
        samples = {
            "Minimum variance": 0,
            "Midpoint return target": len(frontier) // 2,
            "Highest modeled return": len(frontier) - 1,
        } if len(frontier) > 1 else {"Minimum variance": 0}
        sample_weights = {
            name: allocations.iloc[index] * 100 for name, index in samples.items()
        }
        if tangent is not None and tangent_vol > 1e-10:
            sample_weights["Tangency portfolio"] = tangent * 100
        portfolios = "<h2>Portfolio weights</h2>" + pd.DataFrame(sample_weights).to_html(
            border=0, float_format=lambda x: f"{x:.1f}%"
        )
    else:
        chart = (f'<p class="notice">A frontier requires at least two eligible instruments and '
                 f'{args.min_days} common daily moves. This run has {daily.shape[1]} eligible '
                 f'instruments and {len(daily)} common daily moves.</p>')

    data_notes = "".join(f"<li>{escape(note)}</li>" for note in notes)
    heading = "Partial universe" if not included.all() else "Full universe"
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Fixed-income efficient frontier</title>
<style>
body{{background:#f3f6fa;color:#17283a;font:15px system-ui,sans-serif;margin:0}}
main{{max-width:1300px;margin:auto;padding:36px 24px 52px}}
h1{{font-size:clamp(28px,4vw,42px);margin:0 0 8px;letter-spacing:-.035em}}
h2{{font-size:21px;margin:0 0 15px}}p,li{{line-height:1.55}}
.meta{{color:#465975;margin:0 0 22px}}section{{background:#fff;padding:22px;margin:16px 0;
border:1px solid #dbe4ef;border-radius:12px;overflow-x:auto}}
.notice{{background:#fff1d7;color:#714b0b;padding:12px 14px;border-radius:8px}}
table{{border-collapse:collapse;width:100%;font-size:13px;text-align:right}}
td,th{{padding:9px 10px;border-bottom:1px solid #dde5ef;white-space:nowrap}}
thead{{background:#eaf0f7}}th:first-child,td:first-child,td:last-child{{text-align:left}}
</style></head><body><main>
<h1>Fixed-income efficient frontier</h1>
<p class="meta">{as_of:%d %b %Y} · {heading} · {coverage}</p>
<section><h2>Carry and risk</h2>{chart}{portfolios}</section>
<section><h2>Instrument coverage</h2>{universe}</section>
<section><h2>Methodology and data</h2>
<p>Modeled annual return is 4.20% USD cash plus the carry shown above. This is a static carry
estimate. Government bond carry is yield less local overnight funding, with 4.20% used for USD.
For non-USD bonds, this approximates USD-hedged carry at interest rate parity and omits FX basis
and hedge costs. TBA carry uses the JPM deliverable coupon yield less 4.20%.</p>
<p>Swap spread quotes are swap rate minus government yield. Positions are long the benchmark
bond and pay fixed on a same-tenor swap sized to approximately match DV01. Carry is approximated
by the negative of the quoted spread and mark-to-market return by par duration times the spread
change. Repo specialness, roll-down, transaction costs and financing or margin constraints are omitted.</p>
<p>Government bond mark-to-market uses negative par duration times the yield change. TBA risk
uses unhedged JPM price returns, which can include front-month roll effects. The {CMO_TICKER}
carry estimate uses Bloomberg {CMO_YIELD_FIELD} less the 4.20% USD cash assumption. Its risk
uses daily percentage changes in observed Bloomberg PX_LAST prices. Price changes
exclude coupon cash flows. Infrequent or evaluated prices can understate CMO risk.</p>
<p>Daily risk uses consecutive weekday marks. A missing mark leaves both adjacent
returns blank. The covariance uses days with valid moves for every eligible instrument in the
trailing {args.lookback_days} weekdays and is annualized by {TRADING_DAYS_PER_YEAR}.
Standalone volatility uses each instrument’s available days. Different market close times
can affect daily correlations across regions.
Quotes and risk marks older than {args.max_age_days} calendar days are ineligible. Allocations are
long-only, sum to 100%, and use the government cash leg as the exposure base for swap spread
positions. The chart uses common-day volatilities and shows weights on hover.</p>
<p>The dashed cash tangent line starts at 4.20% return and zero volatility. The tangency
portfolio maximizes the ratio of modeled return above cash to annualized volatility under
the same long-only allocation constraints as the frontier.</p>
<ul>{data_notes}</ul></section></main></body></html>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--as-of", default=pd.Timestamp.today().strftime("%Y-%m-%d"))
    parser.add_argument("--offline", action="store_true", help="Skip the Bloomberg Desktop API request")
    parser.add_argument("--market-csv", type=Path, help="Wide date-indexed Bloomberg market history")
    parser.add_argument("--jpm-workbook", type=Path, default=JPM_WORKBOOK)
    parser.add_argument("--agency", choices=("FN", "G2"), default="FN")
    parser.add_argument("--lookback-days", type=int, default=TRADING_DAYS_PER_YEAR,
                        help="Number of weekdays in the daily risk window")
    parser.add_argument("--min-days", type=int, default=126,
                        help="Minimum valid daily moves per instrument and across the universe")
    parser.add_argument("--max-age-days", type=int, default=7)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if not 2 <= args.min_days <= args.lookback_days or args.max_age_days < 0:
        parser.error("Require 2 <= min-days <= lookback-days and nonnegative max-age-days")
    as_of = pd.Timestamp(args.as_of).normalize()
    args.output.mkdir(parents=True, exist_ok=True)
    market, notes = load_market(args, as_of)
    jpm = clean_history(pd.read_excel(args.jpm_workbook, index_col=0)).loc[:as_of]
    notes.append(f"JPM source workbook is {args.jpm_workbook.name}, first worksheet.")
    instruments = build_instruments(market, jpm, args.agency)
    snapshot, daily = collect_snapshot(
        instruments, as_of, args.lookback_days, args.min_days, args.max_age_days
    )
    frontier, allocations = efficient_frontier(snapshot, daily, args.min_days)
    snapshot.to_csv(args.output / "instrument_snapshot.csv")
    daily.to_csv(args.output / "common_daily_moves_pct.csv", index_label="date")
    pd.concat([frontier, allocations.add_suffix(" weight")], axis=1).to_csv(
        args.output / "frontier.csv", index=False
    )
    destination = args.output / "efficient_frontier.html"
    destination.write_text(render(snapshot, daily, frontier, allocations, as_of, notes, args), encoding="utf-8")
    print(f"{(snapshot['Status'] == 'Included').sum()}/{len(snapshot)} instruments eligible")
    print(f"{len(daily)} common daily moves, {len(frontier)} frontier points")
    print(destination)


if __name__ == "__main__":
    main()
