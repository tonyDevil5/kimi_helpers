"""One MBS report: RV, perf regression, month-end seasonality, TBA 1M CPR, origination, TBA, JPM mean reversion, MBS/credit and 120d fair value.

Run in mercury_env: python mbs_combined_report.py
Use --from-existing to combine saved reports without refreshing the analyses.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import subprocess
import sys

from ust_combined_report import build_report, latest_report

ROOT = Path(__file__).resolve().parent
DEFAULT_BACKTEST_ROOT = ROOT.parent/'BackTestingTool'
DEFAULT_OUTPUT = ROOT/'mbs_combined_output'/'MBS_Combined_Report.html'


def latest_mbs_rv(folder: Path) -> Path:
    candidates = []
    for path in folder.glob('MBS_RV_Report*.html'):
        match = re.search(r'_(\d{8})(?:_\d{6})?$', path.stem)
        if match:
            candidates.append((match.group(1), 'Interactive' in path.stem, path.name, path))
    if not candidates:
        raise FileNotFoundError(f'No MBS RV HTML in {folder}; run without --from-existing first.')
    return max(candidates)[-1]


def latest_perf_regression(folder: Path) -> Path:
    candidates = []
    for path in folder.glob('MBS_Perf_Regression*.html'):
        match = re.search(r'_(\d{8})(?:_\d{6})?$', path.stem)
        if match:
            candidates.append((match.group(1), path.name, path))
    if not candidates:
        raise FileNotFoundError(f'No MBS perf regression HTML in {folder}; run without --from-existing first.')
    return max(candidates)[-1]


def latest_month_end(folder: Path) -> Path:
    candidates = []
    for path in folder.glob('MBS_MonthEnd_Perf*.html'):
        match = re.search(r'_(\d{8})(?:_\d{6})?$', path.stem)
        if match:
            candidates.append((match.group(1), path.name, path))
    if not candidates:
        raise FileNotFoundError(f'No MBS month-end perf HTML in {folder}; run without --from-existing first.')
    return max(candidates)[-1]


def latest_tba_cpr(folder: Path) -> Path:
    candidates = []
    for path in folder.glob('MBS_TBA_CPR_Monitor*.html'):
        match = re.search(r'_(\d{8})(?:_\d{6})?$', path.stem)
        if match:
            candidates.append((match.group(1), path.name, path))
    if not candidates:
        raise FileNotFoundError(f'No TBA CPR monitor HTML in {folder}; run without --from-existing first.')
    return max(candidates)[-1]


def report_sources(backtest_root: Path):
    examples = backtest_root/'strategy_example'
    return [
        ('mbs-rv', 'MBS RV', latest_mbs_rv(ROOT/'mbs_rv_output')),
        ('mbs-perf-regression', 'MBS performance regression', latest_perf_regression(ROOT/'mbs_perf_regression_output')),
        ('mbs-month-end-perf', 'MBS month-end seasonality', latest_month_end(ROOT/'mbs_month_end_output')),
        ('mbs-tba-cpr', 'TBA 1M CPR', latest_tba_cpr(ROOT/'mbs_tba_cpr_output')),
        ('mbs-origination', 'MBS origination', latest_report(ROOT/'mbs_origination_output', 'MBS_Origination*.html')),
        ('tba-strategies', 'TBA strategies', examples/'tba_strategy_output'/'tba_strategy_analysis.html'),
        ('jpm-mean-reversion', 'JPM performance mean reversion', examples/'jpm_coupon_mean_reversion_output'/'jpm_coupon_mean_reversion.html'),
        ('mbs-credit', 'MBS vs credit', examples/'mbs_credit_output'/'mbs_credit_basis_report_interactive.html'),
        ('fair-value-120', '120d fair value', examples/'fair_value_120_output'/'fair_value_120_backtest.html'),
    ]


def refresh_reports(backtest_root: Path):
    # Keep imports tied to this checkout when the backtesting scripts refer to a
    # differently named monitor checkout on another computer.
    env = os.environ.copy()
    env['PYTHONPATH'] = os.pathsep.join([str(ROOT), str(backtest_root), env.get('PYTHONPATH', '')])
    jobs = [
        (ROOT, ['mbs_rv_report.py', '--format', 'interactive']),
        (ROOT, ['mbs_perf_regression.py']),
        (ROOT, ['mbs_month_end_perf.py']),
        (ROOT, ['mbs_tba_cpr_monitor.py']),
        (ROOT, ['mbs_origination_analysis.py']),
        (backtest_root, ['strategy_example/tba_strategy_backtest.py', '--update']),
        (backtest_root, ['strategy_example/jpm_coupon_mean_reversion.py']),
        (backtest_root, ['strategy_example/mbs_credit_basis_backtest.py', '--update']),
        (backtest_root, ['strategy_example/fair_value_120_backtest.py', '--update']),
    ]
    for cwd, args in jobs:
        print(f'Refreshing {args[0]}...', flush=True)
        subprocess.run([sys.executable, '-u', *args], cwd=cwd, env=env, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--from-existing', action='store_true', help='Combine existing HTML without running the underlying analyses')
    parser.add_argument('--backtest-root', type=Path, default=DEFAULT_BACKTEST_ROOT)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if not args.from_existing:
        refresh_reports(args.backtest_root)
    from plotly.offline import get_plotlyjs
    return build_report(report_sources(args.backtest_root), args.output,
        title='MBS Research & Strategies', inline_plotly_js=get_plotlyjs())


if __name__ == '__main__':
    main()
