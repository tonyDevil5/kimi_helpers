"""Eurex-vs-LCH Euribor 6M forward-curve basis monitor.

Builds an ESTR discount curve (EESWE OIS quotes) and two Euribor 6M
projection curves: LCH-clearing par swaps (EUSA quotes) and Eurex-clearing
par swaps derived as EUSA - EULCEX (EULCEX is the quoted LCH minus Eurex
basis in bp; Eurex = LCH - basis). Forward par rates from the separate venue
projection curves give the forward clearing basis, quoted as LCH - Eurex (bp),
matching the EULCEX sign convention.

Run with .venv/Scripts/python.exe. Bloomberg par rates are percent;
CCP basis quotes are basis points.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path

import QuantLib as ql


TENORS = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 20, 25, 30)
FORWARD_STARTS = tuple(range(0, 11))
SWAP_TENORS = (1, 2, 3, 4, 5, 10)
FORWARDS = [(start, tenor) for start in FORWARD_STARTS for tenor in SWAP_TENORS]
ESTR_TEMPLATE = 'EESWE{n} BGN Curncy'


def write_csv(path, rows):
    rows = list(rows)
    with Path(path).open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def validate_quotes(rows):
    indexed = {}
    for row in rows:
        n = int(row["tenor_years"])
        if n in indexed:
            raise ValueError("Duplicate tenor: {}Y".format(n))
        estr = float(row["estr_rate_pct"])
        rate = float(row["lch_rate_pct"])
        basis = float(row["basis_bps"])
        if not all(math.isfinite(x) for x in (estr, rate, basis)):
            raise ValueError("Non-finite quote at {}Y".format(n))
        if not -5 < estr < 30 or not -5 < rate < 30 or abs(basis) > 500:
            raise ValueError("Implausible quote at {}Y; check percent/bp units".format(n))
        indexed[n] = dict(row, tenor_years=n, estr_rate_pct=estr,
                          lch_rate_pct=rate, basis_bps=basis)
    if set(indexed) != set(TENORS):
        raise ValueError("Supply exactly one quote for each supported tenor: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 20, 25, 30")
    return [indexed[n] for n in TENORS]


def load_bloomberg(args):
    """Exact-date historical snapshot; missing pillars never silently filled."""
    from xbbg import blp
    import pandas as pd

    triples = [(n, ESTR_TEMPLATE.format(n=n), args.lch_template.format(n=n),
                args.basis_template.format(n=n)) for n in TENORS]
    tickers = [t for _, estr, lch, basis in triples for t in (estr, lch, basis)]
    if len(set(tickers)) != len(tickers):
        raise ValueError("Ticker templates must generate distinct securities")
    if args.latest:
        frame = blp.bdp(tickers=tickers, flds=[args.field])
    else:
        frame = blp.bdh(tickers=tickers, flds=[args.field],
                        start_date=args.asof, end_date=args.asof)
    if not isinstance(frame, pd.DataFrame):
        frame = frame.to_pandas()
    values = {}
    if args.latest:
        if {"ticker", "field", "value"}.issubset(frame.columns):
            for row in frame.to_dict("records"):
                if str(row["field"]).lower() == args.field.lower():
                    values[row["ticker"]] = float(row["value"])
        else:
            columns = [c for c in frame.columns if str(c).lower() == args.field.lower()]
            if columns:
                values = {t: float(frame.loc[t, columns[0]]) for t in tickers if t in frame.index}
    elif {"ticker", "date", "field", "value"}.issubset(frame.columns):
        for row in frame.to_dict("records"):
            if (str(row["field"]).lower() == args.field.lower()
                    and str(pd.Timestamp(row["date"]).date()) == args.asof):
                values[row["ticker"]] = float(row["value"])
    else:
        frame = frame.loc[pd.to_datetime(frame.index).strftime("%Y-%m-%d") == args.asof]
        for ticker in tickers:
            if isinstance(frame.columns, pd.MultiIndex):
                cols = [c for c in frame.columns if c[0] == ticker
                        and str(c[-1]).lower() == args.field.lower()]
                if cols and not frame.empty:
                    values[ticker] = float(frame[cols[0]].iloc[-1])
            elif ticker in frame.columns and not frame.empty:
                values[ticker] = float(frame[ticker].iloc[-1])
    missing = [t for t in tickers if t not in values or not math.isfinite(values[t])]
    if missing:
        raise ValueError("Missing quotes on {} (check source/date/ticker): {}".format(
            args.asof, ", ".join(missing)))
    return [dict(tenor_years=n, estr_rate_pct=values[estr], lch_rate_pct=values[lch],
                 basis_bps=values[basis], estr_ticker=estr, lch_ticker=lch,
                 basis_ticker=basis, status="Quoted") for n, estr, lch, basis in triples]


def build_curves(rows, asof, basis_sign=-1, settlement_days=2):
    """ESTR discount curve plus LCH and Eurex Euribor 6M projection curves.

    EULCEX is quoted as LCH - Eurex (bp), so with the default basis_sign=-1:
    Eurex par rate = LCH par rate - basis.
    """
    rows = validate_quotes(rows)
    ql.Settings.instance().evaluationDate = asof
    calendar = ql.TARGET()
    ois_helpers = [ql.OISRateHelper(
        settlement_days, ql.Period(row["tenor_years"], ql.Years),
        ql.QuoteHandle(ql.SimpleQuote(row["estr_rate_pct"] / 100)), ql.Estr(),
        ql.YieldTermStructureHandle(), True, 2,
        ql.ModifiedFollowing, ql.Annual, calendar, endOfMonth=False)
        for row in rows]
    estr = ql.PiecewiseLogLinearDiscount(asof, ois_helpers, ql.Actual365Fixed())
    estr.discount(estr.maxDate())  # Force the lazy bootstrap; no extrapolation.
    discount = ql.YieldTermStructureHandle(estr)
    curves, helper_sets, curve_rates = {'estr': estr}, {'estr': ois_helpers}, {}
    for venue in ("LCH", "Eurex"):
        rates = [row["lch_rate_pct"] / 100
                 + (basis_sign if venue == "Eurex" else 0) * row["basis_bps"] / 10000
                 for row in rows]
        curve_rates[venue] = rates
        helpers = [ql.SwapRateHelper(
            ql.QuoteHandle(ql.SimpleQuote(rate)),
            ql.Period(row["tenor_years"], ql.Years), calendar,
            ql.Annual, ql.ModifiedFollowing, ql.Thirty360(ql.Thirty360.BondBasis),
            ql.Euribor6M(), ql.QuoteHandle(), ql.Period(0, ql.Days), discount,
            settlement_days, ql.Pillar.LastRelevantDate, ql.Date(), False)
            for row, rate in zip(rows, rates)]
        curve = ql.PiecewiseLogLinearDiscount(asof, helpers, ql.Actual365Fixed())
        curve.discount(curve.maxDate())
        curves[venue] = curve
        helper_sets[venue] = helpers
    calibration = []
    for venue, helpers in helper_sets.items():
        inputs = [row["estr_rate_pct"] / 100 for row in rows] if venue == 'estr' else curve_rates[venue]
        for row, helper, rate in zip(rows, helpers, inputs):
            implied = helper.impliedQuote()
            error = (implied - rate) * 10000
            if abs(error) > 1e-5:
                raise ValueError("{} {}Y calibration error: {} bp".format(
                    venue, row["tenor_years"], error))
            calibration.append(dict(venue=venue, tenor_years=row["tenor_years"],
                                    input_rate_pct=rate * 100,
                                    repriced_rate_pct=implied * 100, error_bps=error,
                                    pillar_date=helper.latestDate().ISO()))
    return curves, calibration


def forward_rate(curves, asof, venue, start_years, length_years, settlement_days=2):
    """Forward par fixed rate of a Euribor 6M swap cleared at `venue`."""
    ql.Settings.instance().evaluationDate = asof
    calendar = ql.TARGET()
    spot = calendar.advance(asof, settlement_days, ql.Days)
    start = calendar.advance(spot, ql.Period(start_years, ql.Years), ql.ModifiedFollowing)
    discount = ql.YieldTermStructureHandle(curves['estr'])
    index = ql.Euribor6M(ql.YieldTermStructureHandle(curves[venue]))
    swap = ql.MakeVanillaSwap(ql.Period(length_years, ql.Years), index, 0.0,
                              ql.Period(0, ql.Days), effectiveDate=start,
                              fixedLegTenor=ql.Period(1, ql.Years),
                              fixedLegDayCount=ql.Thirty360(ql.Thirty360.BondBasis),
                              fixedLegCalendar=calendar, floatingLegCalendar=calendar,
                              fixedLegConvention=ql.ModifiedFollowing,
                              floatingLegConvention=ql.ModifiedFollowing,
                              fixedLegTerminationDateConvention=ql.ModifiedFollowing,
                              floatingLegTerminationDateConvention=ql.ModifiedFollowing,
                              fixedLegEndOfMonth=False, floatingLegEndOfMonth=False)
    swap.setPricingEngine(ql.DiscountingSwapEngine(discount))
    if max(cf.date() for cf in swap.fixedLeg() + swap.floatingLeg()) > curves[venue].maxDate():
        raise ValueError("Forward payments extend beyond the curve")
    return swap.fairRate(), start.ISO(), swap.maturityDate().ISO()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--quotes-csv", type=Path)
    source.add_argument("--demo", action="store_true", help="Synthetic data; no Bloomberg")
    parser.add_argument("--asof", default=datetime.now(timezone(timedelta(hours=8))).date().isoformat())
    parser.add_argument("--lch-template", default="EUSA{n} BGN Curncy")
    parser.add_argument("--basis-template", default="EULCEX{n} Curncy")
    parser.add_argument("--latest", action="store_true", help="Use latest available Bloomberg BDP quotes; individual quotes may be stale")
    parser.add_argument("--history", action="store_true", help="Update persistent historical quotes and forwards")
    parser.add_argument("--history-years", type=int, default=3)
    parser.add_argument("--rebuild-history", action="store_true")
    parser.add_argument("--field", default="PX_LAST")
    parser.add_argument("--basis-sign", type=int, choices=[-1, 1], default=-1,
                        help="Eurex = LCH + sign * basis; default -1 (EULCEX = LCH - Eurex)")
    parser.add_argument("--settlement-days", type=int, default=2)
    parser.add_argument("--output-dir", type=Path,
                        default=Path(__file__).resolve().parent / "euribor_forward_ccp_output")
    args = parser.parse_args()
    if args.history and (args.demo or args.quotes_csv or args.history_years < 1):
        parser.error('History requires Bloomberg inputs and a positive history window')
    if args.latest and (args.demo or args.quotes_csv):
        parser.error("--latest is only valid for Bloomberg input")
    if args.latest and args.asof != datetime.now(timezone(timedelta(hours=8))).date().isoformat():
        parser.error("--latest requires today's valuation date; use BDH for historical dates")
    if args.settlement_days < 0:
        parser.error("Settlement days must be nonnegative")
    asof = ql.DateParser.parseISO(args.asof)
    calendar = ql.TARGET()
    if args.history and not calendar.isBusinessDay(asof):
        asof = calendar.adjust(asof, ql.Preceding)
        args.asof = asof.ISO()
        args.latest = False
    if not calendar.isBusinessDay(asof):
        parser.error("--asof must be a TARGET business day")
    history, history_failures = [], []
    if args.history:
        import euribor_forward_ccp_basis as core
        from euribor_forward_ccp_history import update
        history, history_failures = update(core, args)
        # Use the latest complete historical snapshot, keeping display and cache aligned.
        args.asof = max(r['date'] for r in history)
        asof = ql.DateParser.parseISO(args.asof)
        import pandas as pd
        quotes = pd.read_csv(args.output_dir / 'history' / 'input_quotes.csv', float_precision='round_trip')
        rows = quotes.loc[quotes.date == args.asof].to_dict('records')
    elif args.demo:
        rows = [dict(tenor_years=n, estr_rate_pct=2.55 + 0.03*n,
                     lch_rate_pct=3.28 + 0.008*n,
                     basis_bps=0.2 + 0.16*n) for n in TENORS]
    elif args.quotes_csv:
        with args.quotes_csv.open(newline="", encoding="utf-8-sig") as stream:
            rows = list(csv.DictReader(stream))
    else:
        rows = load_bloomberg(args)
    rows = validate_quotes(rows)
    curves, checks = build_curves(rows, asof, args.basis_sign, args.settlement_days)
    forwards = []
    for start, length in FORWARDS:
        lch, effective, maturity = forward_rate(curves, asof, "LCH", start, length,
                                                args.settlement_days)
        eurex, _, _ = forward_rate(curves, asof, "Eurex", start, length,
                                   args.settlement_days)
        forwards.append(dict(forward="{}y{}y".format(start, length),
                             effective_date=effective, maturity_date=maturity,
                             lch_rate_pct=lch*100, eurex_rate_pct=eurex*100,
                             lch_minus_eurex_bps=(lch-eurex)*10000))
    output = args.output_dir / (args.asof + ("_demo" if args.demo else ""))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "input_quotes.csv", rows)
    write_csv(output / "calibration.csv", checks)
    write_csv(output / "forward_rates.csv", forwards)
    write_csv(output / "curve_nodes.csv", [
        dict(venue=venue, date=d.ISO(), discount_factor=df)
        for venue, curve in curves.items() for d, df in curve.nodes()])
    metadata = dict(asof=args.asof, synthetic=args.demo, quantlib_version=ql.__version__,
                    source=str(args.quotes_csv) if args.quotes_csv else ("demo" if args.demo else ("Bloomberg BDP latest available (individual quotes may be stale)" if args.latest else "Bloomberg BDH")),
                    retrieved_at=datetime.now(timezone(timedelta(hours=8))).isoformat(),
                    missing_quote_policy="Reject missing quotes; use only the 15 supported market maturities",
                    pillar_tenors=list(TENORS),
                    estr_template=ESTR_TEMPLATE, lch_template=args.lch_template,
                    basis_template=args.basis_template,
                    field=args.field, basis_sign=args.basis_sign,
                    eurex_formula="LCH decimal rate + basis_sign * basis_bps / 10000",
                    settlement_days=args.settlement_days,
                    calendar="TARGET", fixed_leg="Annual 30/360 Bond Basis",
                    floating_index="Euribor 6M",
                    discount_curve="ESTR OIS from EESWE quotes",
                    business_day="Modified Following",
                    interpolation="Log-linear discount factors", first_pillar="1Y",
                    model="Shared ESTR discount curve; separate LCH and Eurex Euribor 6M projection curves")
    if args.history:
        metadata.update(source='Bloomberg BDH exact-date history', history_years=args.history_years,
                        history_failed_dates=len(history_failures))
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    from euribor_forward_ccp_monitor import write_monitor
    dod_history = []
    if not args.history and not args.demo:
        # Reuse the persistent history cache so the heatmap can show day-over-day changes.
        cache = args.output_dir / 'history' / 'forward_rates.csv'
        if cache.exists():
            import pandas as pd
            cached = pd.read_csv(cache, float_precision='round_trip')
            cached = cached.loc[cached.date < args.asof]
            latest = cached.date.max() if not cached.empty else None
            if latest:
                dod_history = cached.loc[cached.date == latest].to_dict('records')
    write_monitor(output / "monitor.html", forwards, rows, checks, metadata,
                  history=history, dod_history=dod_history)
    print("SYNTHETIC DEMO" if args.demo else "Market quote-implied forwards: " + args.asof)
    print("Assumption: Eurex = LCH {:+d} * basis (bp); reported basis = LCH - Eurex".format(args.basis_sign))
    print("{:<8} {:>12} {:>12} {:>17}".format("Forward", "LCH (%)", "Eurex (%)", "LCH-Eurex (bp)"))
    for row in forwards:
        print("{forward:<8} {lch_rate_pct:>12.6f} {eurex_rate_pct:>12.6f} {lch_minus_eurex_bps:>17.6f}".format(**row))
    print("Saved to {}".format(output))
    print("HTML monitor: {}".format(output / "monitor.html"))


if __name__ == "__main__":
    main()
