"""Interactive HTML report: month-end seasonality of MBS coupon performance.

For each FN/G2 coupon (2.0-6.5), takes every month-end in the sample (last
CALENDAR day of each month, e.g. Nov 30) and extracts the window of -15 to +15
CALENDAR days around it.  Daily JPM DataQuery performance (32nds) is converted
into a cumulative path starting at 0 on day -15; dates with no JPM print
(weekends, holidays, gaps) contribute 0, so the cumulative line is flat on
those days.  Month-ends whose full calendar window runs past the data edge are
skipped.

Paths are aggregated (a) across all month-ends and (b) by calendar month, with
average and median cumulative paths.  Output is a single self-contained Plotly
HTML file with a coupon dropdown, an all-months average path chart with median
and +/-1 sigma band, a per-calendar-month average path chart, a
calendar-month x coupon heatmap of cumulative perf at key offsets (0/+5/+10),
and a sortable per-coupon summary table.  Follows the report conventions of
mbs_perf_regression.py.

Run: .venv/Scripts/python.exe mbs_month_end_perf.py
"""

from __future__ import annotations

import calendar
import html
from datetime import date
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
from plotly.offline import get_plotlyjs

import mbs_rv_report as rv

REPORT_TITLE = "MBS Month-End Performance Seasonality"
OUTPUT_DIR = Path(__file__).parent / "mbs_month_end_output"

AGENCIES = rv.COUPON_BASIS_AGENCIES          # ["FN", "G2"]
WINDOW = 15                                 # calendar days each side of month-end
OFFSETS = list(range(-WINDOW, WINDOW + 1))
KEY_OFFSETS = [-5, 0, 5, 10]                # offsets shown in summary table
MIN_OBS = 250                               # minimum history for a coupon

_MONTH_COLORS = [
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b",
    "#e377c2", "#7f7f7f", "#bcbd22", "#17becf", "#aec7e8", "#ffbb78",
]


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
def build_perf_dataset() -> pd.DataFrame:
    """Daily perf per FN/G2 coupon (32nds), sorted by date."""
    dat = rv.load_mbs_rv(rv.FNAME)
    frames = []
    for agency in AGENCIES:
        for col in rv.get_block_columns(dat, agency, "Perf"):
            frames.append(pd.to_numeric(dat[col], errors="coerce").rename(col))
    df = pd.concat(frames, axis=1).dropna(how="all").sort_index()
    print(f"Perf dataset: {df.shape[0]} rows x {df.shape[1]} cols, "
          f"{df.index[0].date()} to {df.index[-1].date()}")
    return df


def perf_structures(df: pd.DataFrame) -> List[str]:
    cols = [c for c in df.columns if str(c).endswith(" Perf")]
    cols = [c for c in cols if df[c].dropna().shape[0] >= MIN_OBS]
    return sorted(cols, key=rv.coupon_sort_key)


# ---------------------------------------------------------------------------
# Window extraction / aggregation
# ---------------------------------------------------------------------------
def month_end_anchors(index: pd.DatetimeIndex) -> List[pd.Timestamp]:
    """Calendar month-end dates (last calendar day) covered by the data range."""
    periods = pd.period_range(index[0].to_period("M"), index[-1].to_period("M"), freq="M")
    return [pd.Timestamp(p.year, p.month, 1) + pd.offsets.MonthEnd(0) for p in periods]


def extract_windows(df: pd.DataFrame, col: str) -> List[Tuple[pd.Timestamp, np.ndarray]]:
    """Cumulative perf paths around each calendar month-end.

    Offsets are calendar days -15..+15 around the last calendar day of the
    month; dates without a JPM print contribute 0 (flat cumulative line).
    Month-ends whose full calendar window runs past the data edge are skipped.
    """
    series = df[col]
    first, last = series.index[0], series.index[-1]
    windows = []
    for anchor in month_end_anchors(series.index):
        win_start = anchor - pd.Timedelta(days=WINDOW)
        win_end = anchor + pd.Timedelta(days=WINDOW)
        if win_start < first or win_end > last:
            continue
        idx = pd.date_range(win_start, win_end, freq="D")
        vals = series.reindex(idx).fillna(0.0).values
        path = np.concatenate([[0.0], np.cumsum(vals[1:])])
        windows.append((anchor, path))
    return windows


def aggregate_paths(windows: List[Tuple[pd.Timestamp, np.ndarray]]):
    """All-months stats and per-calendar-month stats for one coupon."""
    if not windows:
        return None
    paths = np.array([p for _, p in windows])
    all_stats = {
        "mean": np.nanmean(paths, axis=0),
        "median": np.nanmedian(paths, axis=0),
        "std": np.nanstd(paths, axis=0, ddof=1),
        "n": len(paths),
    }
    by_month: Dict[int, Dict[str, np.ndarray]] = {}
    for month in range(1, 13):
        sel = [p for d, p in windows if d.month == month]
        if sel:
            arr = np.array(sel)
            by_month[month] = {
                "mean": np.nanmean(arr, axis=0),
                "median": np.nanmedian(arr, axis=0),
                "n": len(sel),
            }
    return all_stats, by_month


# ---------------------------------------------------------------------------
# HTML helpers (conventions mirror mbs_perf_regression.py)
# ---------------------------------------------------------------------------
class _FigBuilder:
    """Embeds figures as JSON blocks; charts render lazily on first visibility."""

    def __init__(self):
        self._count = 0

    def fig_block(self, fig: go.Figure, hidden: bool = False, select: str = "", value: int = 0) -> str:
        self._count += 1
        fid = f"fig-{self._count:03d}"
        js = pio.to_json(fig).replace("</", "<\\/")
        attrs = ""
        if select:
            attrs = f' data-select="{select}" data-value="{value}"'
        style = ' style="display:none"' if hidden else ""
        return (
            f'<div class="chart" id="{fid}"{attrs}{style}></div>'
            f'<script type="application/json" class="plotly-fig" data-target="{fid}">{js}</script>'
        )


def _apply_layout(fig: go.Figure, title: str, height: int = 560, subtitle: Optional[str] = None) -> go.Figure:
    title_text = title.replace("\n", "<br>")
    if subtitle:
        title_text += f'<br><span style="font-size:12px;color:#64748b">{subtitle}</span>'
    fig.update_layout(
        template="plotly_white",
        title=dict(text=title_text, x=0.02, xanchor="left", font=dict(size=15)),
        height=height,
        margin=dict(l=60, r=40, t=90, b=50),
        legend=dict(font=dict(size=11)),
    )
    return fig


def _xaxis(fig: go.Figure) -> None:
    fig.update_xaxes(title="Calendar days relative to month-end", dtick=5,
                     zeroline=True, zerolinecolor="#94a3b8")
    fig.update_yaxes(title="Cumulative perf (32nds)", zeroline=True, zerolinecolor="#94a3b8")


def all_months_fig(name: str, stats) -> go.Figure:
    all_stats, _ = stats
    x = OFFSETS
    mean = all_stats["mean"]
    std = all_stats["std"]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=mean + std, mode="lines", name="+1σ",
                             line=dict(width=0), showlegend=False))
    fig.add_trace(go.Scatter(x=x, y=mean - std, mode="lines", name="±1σ band",
                             line=dict(width=0), fill="tonexty",
                             fillcolor="rgba(31,119,180,0.15)"))
    fig.add_trace(go.Scatter(x=x, y=mean, mode="lines+markers", name="Average",
                             line=dict(color="#1f77b4", width=2.4), marker=dict(size=4)))
    fig.add_trace(go.Scatter(x=x, y=all_stats["median"], mode="lines", name="Median",
                             line=dict(color="#d62728", width=1.6, dash="dash")))
    _apply_layout(fig, f"{name} average path around month-end (all months)",
                  subtitle=f"Cumulative JPM perf from day -{WINDOW}, n={all_stats['n']} month-ends; "
                           "band = ±1σ across month-ends")
    _xaxis(fig)
    return fig


def episode_overlays(df: pd.DataFrame, col: str):
    """Latest occurred month-end episode path and the in-progress current episode.

    Returns (completed, in_progress) where each is (label, offsets, path) or None.
    Offsets are calendar days around the calendar month-end date (last calendar
    day of the month); dates without a JPM print contribute 0 (flat line).
    "Completed" = most recent calendar month-end whose date has passed; its right
    tail is truncated at the latest data date when the full +15 window is not
    available yet (left-incomplete windows are skipped).  The in-progress episode
    is anchored to the next calendar month-end, so it only covers the
    pre-month-end part of the window; skipped gracefully when it has not started.
    """
    series = df[col]
    clean = series.dropna()
    last_date = clean.index[-1]
    first_date = series.index[0]

    def _path(anchor: pd.Timestamp, end: pd.Timestamp):
        start = anchor - pd.Timedelta(days=WINDOW)
        idx = pd.date_range(start, end, freq="D")
        vals = series.reindex(idx).fillna(0.0).values
        offs = [(d - anchor).days for d in idx]
        path = [0.0] + list(np.cumsum(vals[1:]))
        return offs, [float(v) for v in path]

    # Completed: most recent calendar month-end <= latest data date.
    anchor = pd.Timestamp(last_date.year, last_date.month, 1) + pd.offsets.MonthEnd(0)
    if anchor > last_date:
        anchor = anchor - pd.offsets.MonthEnd(1)
    completed = None
    if anchor - pd.Timedelta(days=WINDOW) >= first_date:
        end = min(anchor + pd.Timedelta(days=WINDOW), last_date)
        offs, path = _path(anchor, end)
        completed = (f"{calendar.month_abbr[anchor.month]} {anchor.year} (actual)", offs, path)

    # In progress: next calendar month-end after the latest data date.
    inprog_anchor = pd.Timestamp(last_date.year, last_date.month, 1) + pd.offsets.MonthEnd(0)
    if inprog_anchor <= last_date:
        inprog_anchor = inprog_anchor + pd.offsets.MonthEnd(1)
    inprog = None
    if inprog_anchor - pd.Timedelta(days=WINDOW) <= last_date:
        offs, path = _path(inprog_anchor, last_date)
        if len(offs) >= 2:
            inprog = (f"{calendar.month_abbr[inprog_anchor.month]} {inprog_anchor.year} (in progress)",
                      offs, path)
    return completed, inprog


def by_month_fig(name: str, stats, completed=None, inprog=None) -> go.Figure:
    _, by_month = stats
    x = OFFSETS
    fig = go.Figure()
    months = sorted(by_month)
    for month in months:
        st = by_month[month]
        fig.add_trace(go.Scatter(
            x=x, y=st["mean"], mode="lines",
            name=f"{calendar.month_abbr[month]} (n={st['n']})",
            line=dict(color=_MONTH_COLORS[month - 1], width=1.6)))
    if completed is not None:
        label, offs, path = completed
        fig.add_trace(go.Scatter(x=offs, y=path, mode="lines+markers", name=label,
                                 line=dict(color="#111827", width=2.2, dash="dash"),
                                 marker=dict(size=5)))
    if inprog is not None:
        label, offs, path = inprog
        fig.add_trace(go.Scatter(x=offs, y=path, mode="lines+markers", name=label,
                                 line=dict(color="#e11d48", width=2.2, dash="dashdot"),
                                 marker=dict(size=5)))
    # Dropdown 1: "All months" or a single calendar month
    month_buttons = []
    for i, label in enumerate(["All months"] + [calendar.month_name[m] for m in months]):
        if i == 0:
            active = [True] * len(months)
        else:
            active = [j == i - 1 for j in range(len(months))]
        month_buttons.append(dict(label=label, method="update", args=[{"visible": active}]))
    # Dropdown 2: Mean / Median stat toggle (restyles y of the month traces only)
    stat_buttons = [
        dict(label="Mean", method="restyle",
             args=[{"y": [[float(v) for v in by_month[m]["mean"]] for m in months]},
                   list(range(len(months)))]),
        dict(label="Median", method="restyle",
             args=[{"y": [[float(v) for v in by_month[m]["median"]] for m in months]},
                   list(range(len(months)))]),
    ]
    fig.update_layout(updatemenus=[
        dict(buttons=stat_buttons, direction="down", x=1.0, xanchor="right",
             y=1.14, yanchor="top", showactive=True,
             bgcolor="#ffffff", bordercolor="#b6c5cf"),
        dict(buttons=month_buttons, direction="down", x=0.86, xanchor="right",
             y=1.14, yanchor="top", showactive=True,
             bgcolor="#ffffff", bordercolor="#b6c5cf"),
    ])
    _apply_layout(fig, f"{name} cumulative path around month-end by calendar month",
                  subtitle="Mean or median cumulative JPM perf from day -15 for all month-ends in "
                           "each calendar month; dashed = latest completed episode, dash-dot = "
                           "current episode in progress (legend-clickable). "
                           "Dropdowns: switch stat (right) or isolate a month.")
    _xaxis(fig)
    return fig


def offset_heatmap_fig(structures: List[str], results: Dict[str, tuple]) -> go.Figure:
    """Coupon x calendar-month heatmap of cum perf; dropdowns pick offset and stat."""
    months = list(range(1, 13))
    labels = [c.replace(" Perf", "") for c in structures]
    offset_list = [0, 5, 10]
    stats_list = ["mean", "median"]

    def _z_text(stat: str, off: int):
        oi = OFFSETS.index(off)
        z, text = [], []
        for col in structures:
            _, by_month = results[col]
            row, trow = [], []
            for m in months:
                if m in by_month:
                    v = float(by_month[m][stat][oi])
                    row.append(v)
                    trow.append(f"{v:+.1f}")
                else:
                    row.append(np.nan)
                    trow.append("")
            z.append(row)
            text.append(trow)
        return z, text

    # Traces hold the MEAN z per offset; the stat toggle restyles z+text.
    traces = []
    for k, off in enumerate(offset_list):
        z, text = _z_text("mean", off)
        limit = float(np.nanmax(np.abs(z))) if np.isfinite(z).any() else 1.0
        traces.append(go.Heatmap(
            z=z, x=[calendar.month_abbr[m] for m in months], y=labels,
            text=text, texttemplate="%{text}",
            colorscale="RdBu", reversescale=True, zmid=0, zmin=-limit, zmax=limit,
            colorbar=dict(title="32nds"), visible=(k == 0)))
    fig = go.Figure(data=traces)
    offset_buttons = []
    for k, off in enumerate(offset_list):
        active = [j == k for j in range(len(offset_list))]
        offset_buttons.append(dict(label=f"Day {off:+d}", method="update",
                                   args=[{"visible": active}]))
    stat_buttons = [
        dict(label=stat.capitalize(), method="restyle",
             args=[{"z": [_z_text(stat, off)[0] for off in offset_list],
                    "text": [_z_text(stat, off)[1] for off in offset_list]}])
        for stat in stats_list
    ]
    fig.update_layout(updatemenus=[
        dict(buttons=stat_buttons, direction="down", x=1.0, xanchor="right",
             y=1.14, yanchor="top", showactive=True,
             bgcolor="#ffffff", bordercolor="#b6c5cf"),
        dict(buttons=offset_buttons, direction="down", x=0.86, xanchor="right",
             y=1.14, yanchor="top", showactive=True,
             bgcolor="#ffffff", bordercolor="#b6c5cf"),
    ])
    _apply_layout(fig, "Cumulative perf at key offsets: coupon × calendar month",
                  height=max(420, 26 * len(labels) + 160),
                  subtitle="Mean or median cumulative JPM perf (32nds) from day -15 to the given "
                           "offset, grouped by the calendar month of the month-end. "
                           "Dropdowns: switch stat (right) or offset.")
    fig.update_yaxes(autorange="reversed")
    return fig


def build_summary(structures: List[str], results: Dict[str, tuple]) -> pd.DataFrame:
    rows = []
    for col in structures:
        all_stats, _ = results[col]
        mean = all_stats["mean"]
        row = {"n_windows": all_stats["n"]}
        for off in KEY_OFFSETS:
            oi = OFFSETS.index(off)
            row[f"avg@{off:+d}"] = float(mean[oi])
            row[f"med@{off:+d}"] = float(all_stats["median"][oi])
        row["avg_swing"] = float(mean.max() - mean.min())
        row["avg_d-15->0"] = float(mean[OFFSETS.index(0)])
        row["avg_d0->+15"] = float(mean[-1] - mean[OFFSETS.index(0)])
        rows.append((col.replace(" Perf", ""), row))
    return pd.DataFrame(dict(rows)).T


def _rg_color(value: float, limit: float) -> str:
    if pd.isna(value):
        return "#ffffff"
    norm = max(-1.0, min(1.0, value / max(limit, 1e-9)))
    if norm >= 0:
        g, r_b = 180, int(255 - 155 * norm)
        return f"#{r_b:02x}{g:02x}{r_b:02x}"
    r, g_b = 220, int(255 - 155 * (-norm))
    return f"#{r:02x}{g_b:02x}{g_b:02x}"


def _summary_table_html(summary: pd.DataFrame) -> str:
    num_cols = [c for c in summary.columns if c != "n_windows"]
    limit = max(summary[num_cols].abs().max().max(), 0.01)
    headers = ["Agency-Coupon"] + list(summary.columns)
    parts = ['<div class="table-wrap"><table class="data-table"><thead><tr>']
    parts += [f"<th>{html.escape(h)}</th>" for h in headers]
    parts.append("</tr></thead><tbody>")
    for name, row in summary.iterrows():
        parts.append(f"<tr><td>{html.escape(name)}</td>")
        for col in summary.columns:
            v = row[col]
            if col == "n_windows":
                parts.append(f"<td>{int(v)}</td>")
            else:
                style = f' style="background:{_rg_color(v, limit)}"'
                parts.append(f"<td{style}>{v:+.1f}</td>")
        parts.append("</tr>")
    parts.append("</tbody></table></div>")
    return "".join(parts)


# ---------------------------------------------------------------------------
# Page assembly
# ---------------------------------------------------------------------------
_CSS = """
:root{--panel:#fff;--line:#dbe4ea;--muted:#64748b;--accent:#40466e}
*{box-sizing:border-box}body{font:14px Arial,sans-serif;color:#183247;background:#eef3f7;margin:0}
header{background:#12344d;color:#fff;padding:16px 22px}header h1{font-size:20px;margin:0 0 4px}
header .meta{color:#c7d7e3;font-size:12px;margin:0}
main{max-width:1380px;margin:0 auto;padding:16px}
.panel{background:var(--panel);border:1px solid var(--line);border-radius:10px;box-shadow:0 3px 12px rgba(15,23,42,.06);margin-bottom:22px;overflow:hidden}
.panel h2{font-size:15px;margin:0;padding:12px 15px;border-bottom:1px solid var(--line)}
.panel .body{padding:12px 15px}
.subtitle{font-size:12px;color:var(--muted);margin:2px 0 10px}
.chart{width:100%}
.table-wrap{overflow:auto;max-height:82vh;border:1px solid var(--line);border-radius:6px}
.data-table{border-collapse:collapse;font-size:12px;min-width:100%}
.data-table th{background:#40466e;color:#fff;padding:5px 18px 5px 7px;position:sticky;top:0;text-align:center;white-space:nowrap;cursor:pointer;user-select:none}
.data-table th::after{content:"↕";position:absolute;margin-left:5px;color:#b8c2d8;font-size:10px}
.data-table th.sort-asc::after{content:"▲";color:#fff}.data-table th.sort-desc::after{content:"▼";color:#fff}
.data-table td{border:1px solid #e2e8f0;padding:3px 7px;text-align:center;white-space:nowrap}
.data-table tbody tr:nth-child(even){background:#f0f0f0}
.dropdown-bar{margin:2px 0 12px;font-size:13px}
.dropdown-bar select{padding:6px 8px;border:1px solid #b6c5cf;border-radius:6px;font-size:13px;min-width:220px;background:#fff}
"""

_JS = """
const FIGS={};
document.querySelectorAll('script.plotly-fig').forEach(s=>{FIGS[s.dataset.target]=s.textContent;});
function renderChart(id){const el=document.getElementById(id);if(!el||el.dataset.rendered||!FIGS[id])return;const f=JSON.parse(FIGS[id]);el.dataset.rendered='1';Plotly.newPlot(el,f.data,f.layout,{responsive:true,displaylogo:false});}
const io=new IntersectionObserver(entries=>{entries.forEach(e=>{if(e.isIntersecting){renderChart(e.target.id);io.unobserve(e.target);}});},{rootMargin:'200px'});
document.querySelectorAll('.chart').forEach(el=>{if(el.style.display==='none')return;if(el.dataset.rendered)return;io.observe(el);});
document.querySelectorAll('select.dd-select').forEach(sel=>{sel.addEventListener('change',()=>{
document.querySelectorAll('.chart[data-select="'+sel.id+'"]').forEach(d=>{const on=d.dataset.value===sel.value;d.style.display=on?'':'none';if(on)renderChart(d.id);});});});
function cellNum(t){const n=parseFloat(t.replace(/,/g,''));return t!==''&&!isNaN(n)?n:null;}
document.querySelectorAll('.data-table').forEach(table=>{
const tbody=table.tBodies[0];if(!tbody)return;
table.querySelectorAll('th').forEach((th,col)=>{th.title='Click to sort';th.addEventListener('click',()=>{
const asc=!th.classList.contains('sort-asc');
table.querySelectorAll('th').forEach(h=>h.classList.remove('sort-asc','sort-desc'));
th.classList.add(asc?'sort-asc':'sort-desc');
const rows=[...tbody.rows];
rows.sort((a,b)=>{const ta=a.cells[col].textContent.trim(),tb=b.cells[col].textContent.trim();
const na=cellNum(ta),nb=cellNum(tb);
if(na!==null&&nb!==null)return asc?na-nb:nb-na;
return asc?ta.localeCompare(tb,undefined,{numeric:true}):tb.localeCompare(ta,undefined,{numeric:true});});
rows.forEach(r=>tbody.appendChild(r));});});});
"""


def _default_report_path() -> Path:
    report_path = OUTPUT_DIR / f"MBS_MonthEnd_Perf_{date.today().strftime('%Y%m%d')}.html"
    if report_path.exists():
        try:
            with open(report_path, "ab"):
                pass
        except PermissionError:
            from datetime import datetime
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            report_path = OUTPUT_DIR / f"MBS_MonthEnd_Perf_{date.today().strftime('%Y%m%d')}_{ts}.html"
    return report_path


def build_report(output: Optional[Path] = None) -> Tuple[Path, pd.DataFrame]:
    df = build_perf_dataset()
    structures = perf_structures(df)
    if not structures:
        raise ValueError("No coupon perf series with sufficient history.")

    results: Dict[str, tuple] = {}
    overlays: Dict[str, tuple] = {}
    for col in structures:
        windows = extract_windows(df, col)
        agg = aggregate_paths(windows)
        if agg is not None:
            results[col] = agg
            overlays[col] = episode_overlays(df, col)
    structures = [c for c in structures if c in results]
    summary = build_summary(structures, results)
    fb = _FigBuilder()

    table_panel = (
        '<div class="panel"><h2>Per-coupon summary around month-end</h2><div class="body">'
        f'<p class="subtitle">Cumulative daily JPM perf (32nds) from day -{WINDOW} around every '
        "month-end (last calendar day of each month); dates with no JPM print count as 0; "
        "windows running past the data edge are skipped. "
        "avg/med@k = cumulative perf at calendar-day offset k; avg_swing = max-min of the "
        "average path; d-15→0 = pre-month-end drift; d0→+15 = post-month-end drift. "
        "Click headers to sort.</p>"
        + _summary_table_html(summary) + "</div></div>"
    )

    options = "".join(
        f'<option value="{i}">{html.escape(c.replace(" Perf", ""))}</option>'
        for i, c in enumerate(structures)
    )
    avg_parts = [
        '<div class="panel"><h2>Average path around month-end (all months)</h2><div class="body">'
        '<div class="dropdown-bar"><label>Coupon: '
        f'<select class="dd-select" id="sel-avg">{options}</select></label></div>'
    ]
    for i, col in enumerate(structures):
        avg_parts.append(fb.fig_block(all_months_fig(col.replace(" Perf", ""), results[col]),
                                      hidden=i != 0, select="sel-avg", value=i))
    avg_parts.append("</div></div>")

    month_parts = [
        '<div class="panel"><h2>Average path by calendar month</h2><div class="body">'
        '<div class="dropdown-bar"><label>Coupon: '
        f'<select class="dd-select" id="sel-month">{options}</select></label></div>'
    ]
    for i, col in enumerate(structures):
        completed, inprog = overlays[col]
        month_parts.append(fb.fig_block(by_month_fig(col.replace(" Perf", ""), results[col],
                                                     completed=completed, inprog=inprog),
                                        hidden=i != 0, select="sel-month", value=i))
    month_parts.append("</div></div>")

    heatmap_panel = (
        '<div class="panel"><h2>Calendar-month × coupon heatmap</h2><div class="body">'
        + fb.fig_block(offset_heatmap_fig(structures, results)) + "</div></div>"
    )

    if output is None:
        output = _default_report_path()
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)

    latest = df.index[-1].date()
    n_windows = int(summary["n_windows"].iloc[0])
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
<header><h1>{html.escape(REPORT_TITLE)}</h1>
<p class="meta">Latest data {latest} · {len(structures)} coupon series · window ±{WINDOW} calendar days · {n_windows} month-ends per coupon</p></header>
<main>
{table_panel}
{''.join(avg_parts)}
{''.join(month_parts)}
{heatmap_panel}
</main>
<script>{_JS}</script>
</body></html>"""
    output.write_text(document, encoding="utf-8")
    print(f"Report saved to: {output}")
    return output, summary


def print_console_summary(summary: pd.DataFrame) -> None:
    ranked = summary.sort_values("avg_swing", ascending=False)
    print("\nStrongest month-end effect (avg_swing = max-min of average cumulative path, 32nds):")
    for name, row in ranked.head(5).iterrows():
        print(f"  {name:10s} swing={row['avg_swing']:+.1f}  d-15->0={row['avg_d-15->0']:+.1f}  "
              f"d0->+15={row['avg_d0->+15']:+.1f}  (n={int(row['n_windows'])})")
    print("Weakest:")
    for name, row in ranked.tail(3).iterrows():
        print(f"  {name:10s} swing={row['avg_swing']:+.1f}  d-15->0={row['avg_d-15->0']:+.1f}  "
              f"d0->+15={row['avg_d0->+15']:+.1f}")


def main():
    _, summary = build_report()
    print_console_summary(summary)


if __name__ == "__main__":
    main()
