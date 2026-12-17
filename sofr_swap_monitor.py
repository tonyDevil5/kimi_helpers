"""Price forward swaps, cache daily values in Excel and build an offline monitor."""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import QuantLib as ql
from plotly.offline import get_plotlyjs

from swap_monitor_markets import MARKETS, price_forward_swaps

HERE = Path(__file__).resolve().parent
OUTPUT = HERE / 'sofr_swap_monitor_output'
STARTS = (1, 1.5, *range(2, 11))
START_LABELS = {start: f'{int(start)}Y' if start == int(start) else f'{int(start * 12)}M' for start in STARTS}
TENORS = (1, 2, 3, 5, 7, 10, 15, 20)
STRUCTURES = [(start, tenor) for start in STARTS for tenor in TENORS]
LABELS = [f'{START_LABELS[start]}{tenor}Y' for start, tenor in STRUCTURES]
SUPPORTED_LABELS = (LABELS, *(
    [label for (start, tenor), label in zip(STRUCTURES, LABELS) if start != 1.5 and tenor not in missing]
    for missing in (set(), {1}, {1, 3})
))
SOFR = MARKETS['sofr']


def load_bloomberg(start, end, market=SOFR):
    from xbbg import blp
    from ust_technical_monitor import _normalize_bdh

    tickers = market.tickers
    print(f'{market.name} Bloomberg PX_LAST: {start.date()} through {end.date()}', flush=True)
    raw = blp.bdh(tickers=tickers, flds=['PX_LAST'],
                  start_date=start.date().isoformat(), end_date=end.date().isoformat())
    quotes = _normalize_bdh(raw, tickers)
    if isinstance(quotes.columns, pd.MultiIndex):
        quotes.columns = quotes.columns.get_level_values(0)
    quotes = quotes.reindex(columns=tickers).apply(pd.to_numeric, errors='coerce')
    if quotes.dropna(how='all').empty:
        raise RuntimeError(f'Bloomberg returned no {market.name} quotes')
    return quotes


def read_cache(path, market=SOFR):
    with pd.ExcelFile(path) as workbook:
        sheets = workbook.parse(sheet_name=['Spot quotes', 'Forward rates'],
                                header=5, index_col='Date',
                                usecols=lambda name: not name.startswith('Unnamed:'))
        model = workbook.parse('Forward rates', header=None, usecols='B', nrows=5).iloc[4, 0]
    spot, rates = sheets['Spot quotes'], sheets['Forward rates']
    for frame, valid_columns in [(spot, (market.tickers,)), (rates, SUPPORTED_LABELS)]:
        frame.index = pd.to_datetime(frame.index)
        if (list(frame.columns) not in valid_columns or not frame.index.is_unique
                or not frame.index.is_monotonic_increasing):
            raise ValueError(f'Unexpected workbook columns or dates in {path}')
        if not np.isfinite(frame.to_numpy(dtype=float)).all():
            raise ValueError(f'Invalid numeric values in {path}')
    if not spot.index.equals(rates.index):
        raise ValueError(f'Spot quotes and forwards have different dates in {path}')
    return spot * 100, rates * 100, model


def save_cache(path, spot, rates, node, market=SOFR):
    def sheet_data(frame):
        return {
            'columns': list(frame.columns),
            'dates': frame.index.strftime('%Y-%m-%d').tolist(),
            'rates': (frame / 100).to_numpy().tolist(),
        }

    payload = dict(title=market.name, model=market.model, spot=sheet_data(spot), forwards=sheet_data(rates))
    with TemporaryDirectory(dir=path.parent, prefix='.workbook-') as work:
        workbook = Path(work)/path.name
        _write_workbook_openpyxl(workbook, spot, rates, market)
        stored_spot, stored_rates, stored_model = read_cache(workbook, market)
        if (stored_model != market.model or not stored_spot.index.equals(spot.index)
                or not stored_rates.columns.equals(rates.columns)
                or not np.allclose(stored_spot, spot, rtol=0, atol=1e-11)
                or not np.allclose(stored_rates, rates, rtol=0, atol=1e-11)):
            raise RuntimeError('Excel cache failed its round-trip check')
        workbook.replace(path)


def _write_workbook_openpyxl(path, spot, rates, market):
    """Write the Excel cache without the Node/@oai/artifact-tool dependency."""
    from openpyxl import Workbook

    wb = Workbook()
    wb.remove(wb.active)
    for name, title, frame in (
        ('Spot quotes', market.name, spot),
        ('Forward rates', market.name, rates),
    ):
        ws = wb.create_sheet(name)
        ws['B2'] = title
        ws['B3'] = name
        ws['B5'] = market.model or ''
        ws.append(['Date', *frame.columns])
        for day, row in (frame / 100).iterrows():
            ws.append([day.to_pydatetime(), *row.tolist()])
    wb.save(path)


def price_curve(day, quotes, market=SOFR, structures=STRUCTURES):
    asof = ql.DateParser.parseISO(day.date().isoformat())
    return price_forward_swaps(market, asof, quotes.tolist(), structures)


def price_history(spot, market, structures, labels):
    rows = []
    for i, (day, quotes) in enumerate(spot.iterrows(), 1):
        rows.append(price_curve(day, quotes, market, structures))
        if i % 250 == 0:
            print(f'Priced {i} of {len(spot)} curves for {len(labels)} structures', flush=True)
    return pd.DataFrame(rows, index=spot.index, columns=labels, dtype=float)


def update(spot, rates, fresh, start, model, market=SOFR):
    if fresh.index.has_duplicates:
        raise ValueError('Bloomberg returned duplicate historical dates')
    fresh = fresh.sort_index()
    fresh = fresh.loc[[market.calendar.isBusinessDay(ql.DateParser.parseISO(day.date().isoformat()))
                       for day in fresh.index]]
    complete = fresh.notna().all(axis=1) & fresh.gt(-5).all(axis=1) & fresh.lt(30).all(axis=1)
    skipped = fresh.index[~complete].strftime('%Y-%m-%d').tolist()
    usable = fresh.loc[complete]
    merged = pd.concat([spot.loc[~spot.index.isin(usable.index)], usable]).sort_index().loc[start:]
    previous = spot.reindex(merged.index)
    unchanged = np.isclose(merged, previous, rtol=0, atol=1e-11).all(axis=1)
    reuse = merged.index[unchanged & merged.index.isin(rates.index)] if model == market.model else []
    calculate = merged.loc[~merged.index.isin(reuse)]
    computed = price_history(calculate, market, STRUCTURES, LABELS)
    reused = rates.loc[reuse]
    missing = [(structure, label) for structure, label in zip(STRUCTURES, LABELS) if label not in reused.columns]
    count = len(calculate)
    if missing and not reused.empty:
        structures, labels = zip(*missing)
        backfilled = price_history(merged.loc[reuse], market, structures, labels)
        reused = reused.join(backfilled)
        count += len(backfilled)
    rates = pd.concat([reused, computed]).sort_index().reindex(columns=LABELS)
    return merged, rates, count, skipped


def default_output(market):
    return OUTPUT if market == SOFR else OUTPUT/market.key


def render(path, spot, rates, requested_end, market=SOFR):
    spot_tickers = [market.ticker_template.format(n=tenor) for tenor in TENORS]
    spot_rates = spot.loc[rates.index, spot_tickers].set_axis(
        [f'Spot {tenor}Y' for tenor in TENORS], axis='columns'
    )
    rates = spot_rates.join(rates)
    std = rates.std(ddof=1).replace(0, np.nan)
    zscores = (rates.iloc[-1] - rates.mean()) / std
    volatility = rates.tail(251).diff().tail(250).std(ddof=1) * 100
    navigation = []
    if path.parent.resolve() == default_output(market):
        for other in MARKETS.values():
            prefix = '' if market == SOFR else '../'
            directory = '' if other == SOFR else f'{other.key}/'
            filename = f'{other.file_prefix}_Swap_Monitor.html'
            if other == market or (default_output(other)/filename).exists():
                navigation.append({'name': other.name, 'href': f'{prefix}{directory}{filename}',
                                   'active': other == market})
    ticker_families = [market.ticker_template]
    if market.discount_market:
        ticker_families.append(MARKETS[market.discount_market].ticker_template)
    weekdays = pd.bdate_range(requested_end - pd.DateOffset(years=5), requested_end)
    missing_days = weekdays.difference(rates.index)
    missing_count = sum(market.calendar.isBusinessDay(ql.DateParser.parseISO(day.date().isoformat()))
                        for day in missing_days)
    payload = {
        'market': market.name, 'convention': market.convention, 'navigation': navigation,
        'tickers': ', '.join(ticker_families), 'workbook': f'{market.file_prefix}_Swap_History.xlsx',
        'starts': (0, *STARTS), 'startLabels': ['Spot', *(START_LABELS[start] for start in STARTS)],
        'tenors': TENORS, 'labels': list(rates.columns),
        'dates': rates.index.strftime('%Y-%m-%d').tolist(),
        'series': rates.to_numpy().T.tolist(),
        'z': zscores.astype(object).where(zscores.notna(), None).tolist(),
        'vol': volatility.astype(object).where(volatility.notna(), None).tolist(),
        'end': requested_end.date().isoformat(), 'missing': missing_count,
    }
    template = (HERE/'sofr_swap_monitor_template.html').read_text(encoding='utf-8')
    document = template.replace('/*__PLOTLY__*/', get_plotlyjs()).replace(
        '/*__MARKET_DATA__*/', json.dumps(payload, allow_nan=False, separators=(',', ':')))
    with TemporaryDirectory(dir=path.parent, prefix='.report-') as work:
        pending = Path(work)/path.name
        pending.write_text(document, encoding='utf-8')
        pending.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--market', choices=MARKETS, default='sofr')
    parser.add_argument('--asof', type=lambda value: pd.Timestamp(value).normalize(),
                        help='Last requested valuation date. Defaults to the previous local market day.')
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--offline', action='store_true',
                        help='Use saved Excel curves, pricing only structures missing from the cache')
    source.add_argument('--quotes-csv', type=Path, help='Import Bloomberg PX_LAST data with Date and ticker columns')
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--node', default='node', help='Node executable with access to @oai/artifact-tool')
    args = parser.parse_args()
    market = MARKETS[args.market]
    asof = args.asof if args.asof is not None else datetime.now(ZoneInfo(market.timezone)).date() - timedelta(days=1)
    end = pd.Timestamp(market.calendar.adjust(ql.DateParser.parseISO(asof.isoformat()[:10]), ql.Preceding).ISO())
    start = end - pd.DateOffset(years=5)
    output = args.output_dir or default_output(market)
    output.mkdir(parents=True, exist_ok=True)
    workbook = output/f'{market.file_prefix}_Swap_History.xlsx'
    if workbook.exists():
        spot, rates, model = read_cache(workbook, market)
    else:
        dates = pd.DatetimeIndex([], name='Date')
        spot = pd.DataFrame(index=dates, columns=market.tickers, dtype=float)
        rates = pd.DataFrame(index=dates, columns=LABELS, dtype=float)
        model = None

    computed, skipped = 0, []
    if args.offline:
        if model != market.model:
            raise ValueError('Refresh the Excel cache with this pricing model before using --offline')
        if list(rates.columns) != LABELS:
            spot, rates, computed, skipped = update(spot, rates, spot.iloc[:0], spot.index.min(), model, market)
            save_cache(workbook, spot, rates, args.node, market)
    else:
        last = spot.loc[:end].index.max()
        fetch_start = start if pd.isna(last) or model != market.model else max(start, last - pd.Timedelta(days=7))
        if args.quotes_csv:
            fresh = pd.read_csv(args.quotes_csv, index_col='Date', parse_dates=True)
            fresh = fresh.reindex(columns=market.tickers).apply(pd.to_numeric, errors='coerce')
        else:
            fresh = load_bloomberg(fetch_start, end, market)
        previous_index = rates.index
        spot, rates, computed, skipped = update(spot, rates, fresh.sort_index().loc[start:end], start, model, market)
        if rates.empty:
            raise ValueError(f'No complete {market.name} input curves. Required Bloomberg tickers: {", ".join(market.tickers)}')
        if computed or not rates.index.equals(previous_index):
            save_cache(workbook, spot, rates, args.node, market)
    display = rates.loc[start:end]
    if display.empty:
        raise ValueError('The Excel workbook has no priced curves in the requested five-year window')
    report = output/f'{market.file_prefix}_Swap_Monitor.html'
    render(report, spot, display, end, market)
    print(f'{market.name}: {len(display)} report dates, {computed} curves priced, {len(skipped)} incomplete input dates')
    print(f'Excel: {workbook}\nReport: {report}')


if __name__ == '__main__':
    main()
