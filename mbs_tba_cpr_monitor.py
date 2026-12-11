"""Interactive HTML report: TBA 1M CPR by coupon and the G2/FN CPR regression.

Loads 1M CPR per FN/G2 coupon from the TBA_1mCPR sheet of the Citi MBS RV
workbook and per-coupon prices from mbs_rv.xlsx (via mbs_rv_report loaders),
then reports:

  - 1M CPR levels per coupon (FN solid / G2 dashed, same color per coupon)
  - rolling OLS of (G2 - FN) price diff (32nds) on (G2 - FN) 1M CPR diff over
    30/60/120d windows, with a mkt/mdl/residual/250d-z summary table
  - per-coupon detail dropdown: rolling betas and the 120d residual history

Run: .venv/Scripts/python.exe mbs_tba_cpr_monitor.py
"""

from __future__ import annotations

import html
import re
from datetime import date
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
from plotly.offline import get_plotlyjs
from plotly.subplots import make_subplots

import mbs_rv_report as rv

REPORT_TITLE = "TBA 1M CPR Monitor"
OUTPUT_DIR = Path(__file__).parent / "mbs_tba_cpr_output"

COUPONS = rv.COUPONS                            # 2.0 ... 6.5
CITI_FNAME = rv.CITI_FNAME
TBA_CPR_SHEET = "TBA_1mCPR"
BETA_WINDOWS = [30, 60, 120]
BETA_COLORS = {30: "#2563eb", 60: "#d97706", 120: "#059669"}
RESID_Z_WINDOW = 250
MIN_OBS = 150  # aligned obs needed for the 120d fit to be meaningful

# Same color-per-coupon convention as the RV report performance views:
# FN solid, G2 dashed, one color per coupon.
COUPON_COLORS = {
    "2": "#1f77b4", "2.5": "#ff7f0e", "3": "#2ca02c", "3.5": "#d62728",
    "4": "#9467bd", "4.5": "#8c564b", "5": "#e377c2", "5.5": "#7f7f7f",
    "6": "#bcbd22", "6.5": "#17becf",
}


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load_tba_1m_cpr(fpath: str | Path = CITI_FNAME) -> pd.DataFrame:
    """Load 1M CPR per agency/coupon from the Citi workbook TBA_1mCPR sheet.

    The header is row index 1; the first column is the date (stored
    descending, re-sorted ascending). Series names look like
    ``RATES.MBS.MBS_FIXED_RATE.FNMA.MBS_CPN_2_0.30Y.1M_CPR - CLOSE`` for FNMA
    and GNMA_II coupons 2.0-6.5; columns are renamed to ``FN 2`` / ``G2 2``
    style. Missing values are kept as NaN (shown as gaps).
    """
    fpath = Path(fpath)
    if not fpath.exists():
        raise FileNotFoundError(f"Citi file not found: {fpath}")

    df = pd.read_excel(fpath, sheet_name=TBA_CPR_SHEET, header=1)
    df = df.rename(columns={df.columns[0]: "date"})
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"]).set_index("date").sort_index()

    rename_map = {}
    for col in df.columns:
        col_str = str(col)
        if "1M_CPR" not in col_str:
            continue
        if "FNMA" in col_str:
            agency = "FN"
        elif "GNMA_II" in col_str:
            agency = "G2"
        else:
            continue
        m = re.search(r"MBS_CPN_(\d+)_(\d+)", col_str)
        if m:
            rename_map[col] = f"{agency} {float(f'{m.group(1)}.{m.group(2)}'):g}"

    df = df[list(rename_map.keys())].rename(columns=rename_map)
    df = df.apply(pd.to_numeric, errors="coerce").dropna(how="all")
    print(f"Loaded TBA 1M CPR data: {df.shape[0]} rows x {df.shape[1]} cols, "
          f"{df.index[0].date()} to {df.index[-1].date()}")
    return df


def load_price_diffs() -> pd.DataFrame:
    """G2 - FN price diff per coupon in 32nds from the mbs_rv.xlsx workbook."""
    dat = rv.load_mbs_rv(rv.FNAME)
    frames = []
    for coupon in COUPONS:
        fn_px, g2_px = rv._col("FN", coupon, "Price"), rv._col("G2", coupon, "Price")
        if fn_px not in dat.columns or g2_px not in dat.columns:
            continue
        diff = (pd.to_numeric(dat[g2_px], errors="coerce")
                - pd.to_numeric(dat[fn_px], errors="coerce")) * 32.0
        frames.append(diff.rename(f"G2/FN {coupon:g}"))
    if not frames:
        raise ValueError("No FN/G2 price columns found in mbs_rv.xlsx.")
    df = pd.concat(frames, axis=1).dropna(how="all").sort_index()
    print(f"G2-FN price diffs: {df.shape[0]} rows x {df.shape[1]} cols, "
          f"{df.index[0].date()} to {df.index[-1].date()}")
    return df


# ---------------------------------------------------------------------------
# Regressions
# ---------------------------------------------------------------------------
def run_cpr_regression(
    cpr: pd.DataFrame, px_diffs: pd.DataFrame, coupon: float
) -> Optional[Dict]:
    """Rolling OLS of the G2-FN price diff (32nds) on the G2-FN 1M CPR diff.

    Each window's fit includes its endpoint, so the latest residual is
    in-sample for the latest fit. Returns per-window beta series plus the
    120d mkt/mdl/residual history, or None when inputs are missing/short.
    """
    label = f"G2/FN {coupon:g}"
    fn_cpr, g2_cpr = f"FN {coupon:g}", f"G2 {coupon:g}"
    if fn_cpr not in cpr.columns or g2_cpr not in cpr.columns or label not in px_diffs.columns:
        return None
    df = pd.concat(
        [px_diffs[label], cpr[g2_cpr] - cpr[fn_cpr]],
        axis=1, keys=["px_diff", "cpr_diff"],
    ).dropna()
    if len(df) < MIN_OBS:
        return None
    x = df["cpr_diff"].to_numpy()
    y = df["px_diff"].to_numpy()
    dates = df.index

    betas = {}
    resid_series = {}
    fits = {}
    for w in BETA_WINDOWS:
        beta_series = pd.Series(np.nan, index=dates)
        mdl = pd.Series(np.nan, index=dates)
        resid = pd.Series(np.nan, index=dates)
        r2_latest = np.nan
        for end in range(w, len(df) + 1):
            X = np.column_stack([np.ones(w), x[end - w:end]])
            y_win = y[end - w:end]
            coef, *_ = np.linalg.lstsq(X, y_win, rcond=None)
            beta_series.iloc[end - 1] = coef[1]
            mdl.iloc[end - 1] = coef[0] + coef[1] * x[end - 1]
            resid.iloc[end - 1] = y[end - 1] - mdl.iloc[end - 1]
            if end == len(df):
                ssr = float(((y_win - X @ coef) ** 2).sum())
                sst = float(((y_win - y_win.mean()) ** 2).sum())
                r2_latest = 1 - ssr / sst if sst > 1e-12 else np.nan
        betas[w] = beta_series
        resid = resid.dropna()
        resid_series[w] = resid
        tail = resid.iloc[-RESID_Z_WINDOW:]
        resid_std = float(tail.std(ddof=1))
        fits[w] = dict(
            mdl_latest=float(mdl.iloc[-1]),
            resid_latest=float(resid.iloc[-1]),
            r2_latest=r2_latest,
            resid_z=(
                (float(resid.iloc[-1]) - float(tail.mean())) / resid_std
                if len(tail) >= 30 and resid_std > 1e-10 else np.nan
            ),
        )

    w = max(BETA_WINDOWS)
    return dict(
        df=df, betas=betas,
        latest_beta={w: float(betas[w].iloc[-1]) for w in BETA_WINDOWS},
        fits=fits,
        resid=resid_series[w],
        mkt=float(y[-1]), mdl_latest=fits[w]["mdl_latest"],
        resid_latest=fits[w]["resid_latest"], resid_z=fits[w]["resid_z"],
        cpr_diff_latest=float(x[-1]),
    )


def build_summary(results: Dict[float, Dict], window: int) -> pd.DataFrame:
    """Latest-fit summary for one rolling window: mkt is window-independent."""
    rows = []
    for coupon in sorted(results):
        r = results[coupon]
        fit = r["fits"][window]
        rows.append(dict(
            mkt_32nds=r["mkt"],
            mdl_32nds=fit["mdl_latest"],
            resid_32nds=fit["resid_latest"],
            resid_z_250d=fit["resid_z"],
            beta=r["latest_beta"][window],
            r2=fit["r2_latest"],
            cpr_diff_latest=r["cpr_diff_latest"],
            obs=len(r["df"]),
        ))
    summary = pd.DataFrame(rows, index=[f"G2/FN {c:g}" for c in sorted(results)])
    summary.index.name = "coupon"
    return summary


# ---------------------------------------------------------------------------
# HTML helpers (conventions mirror mbs_perf_regression.py)
# ---------------------------------------------------------------------------
def _rg_color(value: float, limit: float) -> str:
    """Diverging red/green: negative red, positive green, white near zero."""
    if pd.isna(value):
        return "#ffffff"
    norm = max(-1.0, min(1.0, value / max(limit, 1e-9)))
    if norm >= 0:
        g, r_b = 180, int(255 - 155 * norm)
        return f"#{r_b:02x}{g:02x}{r_b:02x}"
    r, g_b = 220, int(255 - 155 * (-norm))
    return f"#{r:02x}{g_b:02x}{g_b:02x}"


def _summary_table_html(summary: pd.DataFrame) -> str:
    z_cols = ["resid_32nds", "resid_z_250d"]
    z_limit = max(summary[z_cols].abs().max().max(), 0.5)

    def fmt(col: str, v: float) -> str:
        if pd.isna(v):
            return ""
        if col == "obs":
            return f"{int(v)}"
        return f"{v:.2f}"

    headers = ["Coupon"] + list(summary.columns)
    parts = ['<div class="table-wrap"><table class="data-table"><thead><tr>']
    parts += [f"<th>{html.escape(h)}</th>" for h in headers]
    parts.append("</tr></thead><tbody>")
    for name, row in summary.iterrows():
        parts.append(f"<tr><td>{html.escape(name)}</td>")
        for col in summary.columns:
            style = ""
            if col in z_cols:
                style = f' style="background:{_rg_color(row[col], z_limit)}"'
            parts.append(f"<td{style}>{fmt(col, row[col])}</td>")
        parts.append("</tr>")
    parts.append("</tbody></table></div>")
    return "".join(parts)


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


def _xs(index) -> List[str]:
    return [pd.Timestamp(d).strftime("%Y-%m-%d") for d in index]


def _ys(series) -> List[Optional[float]]:
    return [None if pd.isna(v) else float(v) for v in series]


def _apply_layout(fig: go.Figure, title: str, height: int = 560, subtitle: Optional[str] = None) -> go.Figure:
    title_text = title.replace("\n", "<br>")
    if subtitle:
        title_text += f'<br><span style="font-size:12px;color:#64748b">{subtitle.replace(chr(10), "<br>")}</span>'
    fig.update_layout(
        template="plotly_white",
        title=dict(text=title_text, x=0.02, xanchor="left", font=dict(size=15)),
        height=height,
        margin=dict(l=60, r=40, t=90, b=50),
        legend=dict(font=dict(size=11)),
    )
    return fig


def _add_ct10_trace(fig: go.Figure, ust10y: Optional[pd.Series]) -> None:
    """UST 10Y (CT10) on a secondary right y-axis, light gray, behind CPR lines.

    Inserted as the first trace so the CPR lines draw on top.
    """
    if ust10y is None or ust10y.dropna().empty:
        return
    s = ust10y.dropna()
    fig.add_trace(go.Scatter(
        x=_xs(s.index), y=_ys(s), mode="lines",
        name=f"CT10: {float(s.iloc[-1]):.2f}%",
        line=dict(color="#cbd5e1", width=1.0),
        yaxis="y2", connectgaps=False,
        hovertemplate="%{x|%Y-%m-%d}<br>CT10: %{y:.2f}%<extra></extra>",
    ))
    fig.update_layout(
        yaxis2=dict(title="CT10 (%)", overlaying="y", side="right",
                    showgrid=False, zeroline=False)
    )


def cpr_levels_fig(cpr: pd.DataFrame, ust10y: Optional[pd.Series] = None) -> go.Figure:
    fig = go.Figure()
    _add_ct10_trace(fig, ust10y)
    coupons = sorted({str(c).split()[1] for c in cpr.columns}, key=float)
    for cpn in coupons:
        color = COUPON_COLORS.get(cpn, "#333333")
        for agency, dash, width in (("FN", "solid", 1.7), ("G2", "dash", 1.3)):
            col = f"{agency} {cpn}"
            if col not in cpr.columns:
                continue
            s = cpr[col].dropna()
            if s.empty:
                continue
            fig.add_trace(go.Scatter(
                x=_xs(s.index), y=_ys(s), mode="lines", connectgaps=False,
                name=f"{agency} {cpn}: {float(s.iloc[-1]):.1f}",
                legendgroup=cpn,
                line=dict(color=color, dash=dash, width=width),
                hovertemplate="%{x|%Y-%m-%d}<br>" + col + " 1M CPR: %{y:.2f}<extra></extra>",
            ))
    _apply_layout(
        fig, "TBA 1M CPR by coupon: FN (solid) vs G2 (dashed)", height=620,
        subtitle=f"Citi {TBA_CPR_SHEET} sheet; same color = same coupon; "
                 "click legend entries to toggle individual series.",
    )
    fig.update_layout(legend=dict(x=1.12, y=1, xanchor="left", yanchor="top"),
                      margin=dict(r=290))
    fig.update_layout(yaxis_title_text="1M CPR")
    fig.update_xaxes(rangeslider=dict(visible=True, thickness=0.07))
    return fig


def cpr_spread_fig(cpr: pd.DataFrame, ust10y: Optional[pd.Series] = None) -> go.Figure:
    """G2 - FN 1M CPR spread per coupon, aligned dates, NaN gaps preserved."""
    fig = go.Figure()
    _add_ct10_trace(fig, ust10y)
    coupons = sorted({str(c).split()[1] for c in cpr.columns}, key=float)
    for cpn in coupons:
        fn_col, g2_col = f"FN {cpn}", f"G2 {cpn}"
        if fn_col not in cpr.columns or g2_col not in cpr.columns:
            continue
        spread = (cpr[g2_col] - cpr[fn_col]).dropna()
        if spread.empty:
            continue
        fig.add_trace(go.Scatter(
            x=_xs(spread.index), y=_ys(spread), mode="lines", connectgaps=False,
            name=f"G2-FN {cpn}: {float(spread.iloc[-1]):+.2f}",
            line=dict(color=COUPON_COLORS.get(cpn, "#333333"), width=1.4),
            hovertemplate="%{x|%Y-%m-%d}<br>G2-FN " + cpn + " CPR spread: %{y:+.2f}<extra></extra>",
        ))
    fig.add_hline(0, line=dict(color="#64748b", width=1, dash="dash"))
    _apply_layout(
        fig, "TBA 1M CPR spread by coupon: G2 minus FN", height=620,
        subtitle=f"Citi {TBA_CPR_SHEET} sheet; one line per coupon; "
                 "positive = G2 prepaying faster than FN.",
    )
    fig.update_layout(legend=dict(x=1.12, y=1, xanchor="left", yanchor="top"),
                      margin=dict(r=290))
    fig.update_layout(yaxis_title_text="CPR spread (G2 - FN)")
    fig.update_xaxes(rangeslider=dict(visible=True, thickness=0.07))
    return fig


def coupon_detail_fig(coupon: float, result: Dict) -> go.Figure:
    label = f"G2/FN {coupon:g}"
    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, row_heights=[0.5, 0.5], vertical_spacing=0.08,
        subplot_titles=[
            f"{label}: rolling beta of G2-FN price diff on G2-FN 1M CPR diff",
            f"{label}: 120d-fit residual (mkt - mdl, 32nds)",
        ],
    )
    for w in BETA_WINDOWS:
        s = result["betas"][w].dropna()
        fig.add_trace(
            go.Scatter(x=_xs(s.index), y=_ys(s), mode="lines", name=f"beta {w}d",
                       line=dict(color=BETA_COLORS[w], width=1.3)),
            row=1, col=1,
        )
    fig.update_yaxes(title_text="Beta (32nds per CPR)", row=1, col=1)

    resid = result["resid"]
    sigma = float(resid.std(ddof=1))
    for level, name in ((2 * sigma, "+2 residual std"), (-2 * sigma, "-2 residual std")):
        fig.add_trace(
            go.Scatter(x=_xs(resid.index), y=[level] * len(resid), mode="lines",
                       name=name, line=dict(color="#94a3b8", dash="dash", width=1)),
            row=2, col=1,
        )
    fig.add_trace(
        go.Scatter(x=_xs(resid.index), y=_ys(resid), mode="lines", fill="tozeroy",
                   name="Residual: mkt - mdl (120d fit)",
                   line=dict(color="slateblue", width=1),
                   fillcolor="rgba(106, 90, 205, 0.15)"),
        row=2, col=1,
    )
    fig.add_hline(0, line=dict(color="black", width=0.8), row=2, col=1)
    fig.update_yaxes(title_text="Residual (32nds)", row=2, col=1)
    ztext = f"{result['resid_z']:+.2f}" if np.isfinite(result["resid_z"]) else "unavailable"
    _apply_layout(
        fig,
        f"{label}: TBA 1M CPR regression detail",
        height=780,
        subtitle=(f"mkt {result['mkt']:.2f} | mdl {result['mdl_latest']:.2f} | "
                  f"resid {result['resid_latest']:+.2f} 32nds | z {ztext} | "
                  f"beta 30/60/120d: {result['latest_beta'][30]:+.2f} / "
                  f"{result['latest_beta'][60]:+.2f} / {result['latest_beta'][120]:+.2f}\n"
                  "Beta windows 30/60/120 aligned days, each fit includes its endpoint; "
                  "+/-2 sigma bands use the full-sample std of the 120d residual series."),
    )
    fig.update_layout(margin=dict(t=150))
    return fig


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
.win-tabs{display:flex;align-items:center;gap:6px;margin:0 0 10px;font-size:13px}
.win-tabs-label{color:var(--muted)}
.win-tab,.view-tab{border:1px solid #b6c5cf;background:#fff;padding:6px 14px;border-radius:6px;cursor:pointer;font-size:12px}
.win-tab.active,.view-tab.active{background:#174a6e;color:#fff;border-color:#174a6e}
"""

_JS = """
const FIGS={};
document.querySelectorAll('script.plotly-fig').forEach(s=>{FIGS[s.dataset.target]=s.textContent;});
function renderChart(id){const el=document.getElementById(id);if(!el||el.dataset.rendered||!FIGS[id])return;const f=JSON.parse(FIGS[id]);el.dataset.rendered='1';Plotly.newPlot(el,f.data,f.layout,{responsive:true,displaylogo:false});}
const io=new IntersectionObserver(entries=>{entries.forEach(e=>{if(e.isIntersecting){renderChart(e.target.id);io.unobserve(e.target);}});},{rootMargin:'200px'});
document.querySelectorAll('.chart').forEach(el=>{if(el.style.display==='none')return;if(el.dataset.rendered)return;io.observe(el);});
document.querySelectorAll('select.dd-select').forEach(sel=>{sel.addEventListener('change',()=>{
document.querySelectorAll('.chart[data-select="'+sel.id+'"]').forEach(d=>{const on=d.dataset.value===sel.value;d.style.display=on?'':'none';if(on)renderChart(d.id);});});});
document.querySelectorAll('.win-tab').forEach(btn=>{btn.addEventListener('click',()=>{
const tabs=btn.closest('.win-tabs');tabs.querySelectorAll('.win-tab').forEach(b=>b.classList.remove('active'));btn.classList.add('active');
const body=tabs.parentElement;body.querySelectorAll('.win-table').forEach(t=>{t.style.display=t.dataset.window===btn.dataset.window?'':'none';});});});
document.querySelectorAll('.view-tab').forEach(btn=>{btn.addEventListener('click',()=>{
const tabs=btn.closest('.win-tabs');tabs.querySelectorAll('.view-tab').forEach(b=>b.classList.remove('active'));btn.classList.add('active');
const body=tabs.parentElement;body.querySelectorAll('.cpr-view').forEach(v=>{const on=v.id===btn.dataset.view;v.style.display=on?'':'none';
if(on)v.querySelectorAll('.chart').forEach(c=>{c.style.display='';renderChart(c.id);
if(c.dataset.rendered&&c.layout)Plotly.Plots.resize(c);});});});});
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
    report_path = OUTPUT_DIR / f"MBS_TBA_CPR_Monitor_{date.today().strftime('%Y%m%d')}.html"
    if report_path.exists():
        try:
            with open(report_path, "ab"):
                pass
        except PermissionError:
            from datetime import datetime
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            report_path = OUTPUT_DIR / f"MBS_TBA_CPR_Monitor_{date.today().strftime('%Y%m%d')}_{ts}.html"
    return report_path


def build_report(output: Optional[Path] = None) -> Tuple[Path, pd.DataFrame]:
    cpr = load_tba_1m_cpr(CITI_FNAME)
    px_diffs = load_price_diffs()
    ust10y = rv.load_ust_yield_vol_data(rv.FNAME)["10y"]

    results = {}
    for coupon in COUPONS:
        try:
            outcome = run_cpr_regression(cpr, px_diffs, coupon)
        except Exception as exc:
            print(f"CPR regression G2/FN {coupon:g} skipped: {exc}")
            outcome = None
        if outcome is not None:
            results[coupon] = outcome
    if not results:
        raise ValueError("No coupon with both CPR and price-diff history.")
    summaries = {w: build_summary(results, w) for w in BETA_WINDOWS}

    fb = _FigBuilder()

    levels_tabs = (
        '<div class="win-tabs"><span class="win-tabs-label">View:</span>'
        '<button type="button" class="view-tab active" data-view="cpr-view-levels">Levels</button>'
        '<button type="button" class="view-tab" data-view="cpr-view-spread">G2-FN spread</button></div>'
    )
    levels_panel = (
        '<div class="panel"><h2>1M CPR by coupon</h2><div class="body">'
        '<p class="subtitle">Levels: FN solid / G2 dashed, same color per coupon. '
        'G2-FN spread: one line per coupon, G2 1M CPR minus FN 1M CPR. '
        'Legend on the right toggles individual series. Missing prints are shown as gaps.</p>'
        + levels_tabs
        + '<div class="cpr-view" id="cpr-view-levels">' + fb.fig_block(cpr_levels_fig(cpr, ust10y)) + "</div>"
        + '<div class="cpr-view" id="cpr-view-spread" style="display:none">'
        + fb.fig_block(cpr_spread_fig(cpr, ust10y)) + "</div>"
        + "</div></div>"
    )

    win_tabs = "".join(
        f'<button type="button" class="win-tab{" active" if w == max(BETA_WINDOWS) else ""}" '
        f'data-window="{w}">{w}d</button>'
        for w in BETA_WINDOWS
    )
    table_parts = [
        '<div class="panel"><h2>G2-FN price diff vs G2-FN CPR diff: regression summary</h2><div class="body">'
        '<p class="subtitle">Rolling OLS of (G2 price - FN price) x 32 on (G2 1M CPR - FN 1M CPR), per coupon; '
        'each fit includes its endpoint; all values in 32nds except beta (32nds per CPR). '
        'Use the 30d/60d/120d toggle to switch the fit window for mdl / resid / resid z / beta '
        '(mkt is window-independent). resid_z_250d = (latest residual of the selected window\'s fit '
        '- mean of the trailing 250 daily residuals of that same window\'s fit) / sample std (ddof=1) '
        'of those 250 residuals. Positive residual = G2 rich vs FN relative to the CPR differential; '
        'cells colored red (negative) / green (positive).</p>'
        f'<div class="win-tabs"><span class="win-tabs-label">Fit window:</span>{win_tabs}</div>'
    ]
    for w in BETA_WINDOWS:
        hidden = "" if w == max(BETA_WINDOWS) else ' style="display:none"'
        table_parts.append(
            f'<div class="win-table" data-window="{w}"{hidden}>'
            + _summary_table_html(summaries[w]) + "</div>"
        )
    table_parts.append("</div></div>")
    table_panel = "".join(table_parts)

    options = "".join(
        f'<option value="{i}">G2/FN {c:g}</option>' for i, c in enumerate(sorted(results))
    )
    detail_parts = [
        '<div class="panel"><h2>Per-coupon detail: rolling beta and 120d residual</h2><div class="body">'
        '<div class="dropdown-bar"><label>G2/FN coupon: '
        f'<select class="dd-select" id="sel-cpr">{options}</select></label></div>'
    ]
    for i, coupon in enumerate(sorted(results)):
        detail_parts.append(
            fb.fig_block(coupon_detail_fig(coupon, results[coupon]), hidden=i != 0,
                         select="sel-cpr", value=i)
        )
    detail_parts.append("</div></div>")

    if output is None:
        output = _default_report_path()
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)

    latest = max(cpr.index[-1], px_diffs.index[-1]).date()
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
<p class="meta">Latest data {latest} · CPR history {cpr.index[0].date()} to {cpr.index[-1].date()} · price diffs {px_diffs.index[0].date()} to {px_diffs.index[-1].date()} · {len(results)} coupons</p></header>
<main>
{levels_panel}
{table_panel}
{''.join(detail_parts)}
</main>
<script>{_JS}</script>
</body></html>"""
    output.write_text(document, encoding="utf-8")
    print(f"Report saved to: {output}")
    return output, summaries[max(BETA_WINDOWS)]


def print_console_summary(summary: pd.DataFrame) -> None:
    ranked = summary.sort_values("resid_z_250d")
    print("\nG2/FN CPR-regression residual z (250d) - richest / cheapest:")
    for name, row in list(ranked.head(2).iterrows()) + list(ranked.tail(2).iterrows()):
        print(f"  {name:10s} resid={row['resid_32nds']:+.2f} 32nds (z={row['resid_z_250d']:+.2f}, "
              f"beta120={row['beta']:+.2f})")


def main():
    _, summary = build_report()
    print_console_summary(summary)


if __name__ == "__main__":
    main()
