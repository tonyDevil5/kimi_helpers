"""Build one portable, interactive swap/rates report from the existing monitors.

Run in mercury_env: python swap_combined_report.py
Use --from-existing to package existing HTML without refreshing Bloomberg.
"""
from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import html
import json
from pathlib import Path
import re
import subprocess
import sys
from datetime import datetime
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / 'swap_combined_output' / 'Swap_Combined_Report.html'
PLOTLY_SCRIPT = re.compile(r'<script\b[^>]*>(.*?)</script\s*>', re.I | re.S)
PLOTLY_SLOT = '<!-- SWAP_COMBINED_PLOTLY_LIBRARY -->'
FORWARD_SWAP_GROUP = 'forward-swaps'
FORWARD_SWAP_MARKETS = (
    ('sofr', 'SOFR', 'SOFR'),
    ('estr', '€STR', 'ESTR'),
    ('eur3m', 'Euribor 3M', 'EURIBOR_3M'),
    ('eur6m', 'Euribor 6M', 'EURIBOR_6M'),
    ('tonar', 'TONAR', 'TONAR'),
    ('sonia', 'SONIA', 'SONIA'),
)


def latest_report(folder: Path, pattern: str) -> Path:
    """Date-stamped names sort by report date rather than incidental file copies."""
    paths = sorted(folder.glob(pattern))
    if not paths:
        raise FileNotFoundError(f'No {pattern} in {folder}. Run without --from-existing first.')
    return paths[-1]


def latest_sofr_forward(folder: Path) -> Path:
    """The SOFR forward monitor writes <yyyy-mm-dd>/monitor.html date directories."""
    candidates = sorted(
        path for path in folder.glob('????-??-??/monitor.html')
        if re.fullmatch(r'20\d{2}-\d{2}-\d{2}', path.parent.name))
    if not candidates:
        raise FileNotFoundError(f'No <date>/monitor.html in {folder}. Run without --from-existing first.')
    return candidates[-1]


def refresh_reports() -> None:
    # Sequential: several scripts share the Bloomberg session.
    jobs = [
        # Persistent history rolls nonbusiness valuation dates back automatically.
        (['sofr_forward_curve.py', '--history'], True),
        *((['sofr_swap_monitor.py', '--market', market], False)
          for market, _, _ in FORWARD_SWAP_MARKETS),
        (['sofr_butterfly_monitor.py'], True),
        (['euribor_forward_ccp_basis.py', '--history'], False),
        (['eur_forward_basis_monitor.py'], True),
        (['estr_euribor_monitor.py'], True),
        (['estr_microstructure_monitor.py'], True),
        (['euribor_basis_html_report.py'], True),
        (['swaption_skew_report.py', '--format', 'interactive'], True),
        (['eur_tenor_basis_fair_value.py'], False),
    ]
    for args, required in jobs:
        job = ' '.join(args)
        print(f'Refreshing {job}...', flush=True)
        result = subprocess.run([sys.executable, '-u', *args], cwd=ROOT)
        if result.returncode != 0:
            if required:
                raise RuntimeError(f'{job} failed with exit code {result.returncode}')
            print(f'WARNING: {job} failed (exit {result.returncode}); '
                  f'packaging existing output instead.', flush=True)


def merged_eur_report() -> Path:
    """One EUR monitor, retaining each source's own methodology and data dates."""
    model_path = latest_report(ROOT / 'eur_forward_basis_output', 'EUR_Forward_Basis_Monitor_????????.html')
    quoted_path = latest_report(ROOT / 'estr_euribor_output', 'ESTR_Euribor_Forward_Basis_????????.html')
    model = model_path.read_text(encoding='utf-8')
    quoted = quoted_path.read_text(encoding='utf-8')
    section = ('<section id="quoted-estr-euribor"><h2>Workbook ESTR vs Euribor 6M forward basis</h2>'
        '<p>Citi workbook forward-basis monitoring, including component legs, changes and '
        'historical z-scores. These workbook spreads have their own source dates and conventions; '
        'the QuantLib matrices above show differences between model-implied forward par fixed rates.</p>'
        '<iframe title="Workbook ESTR versus Euribor 6M forward basis" '
        'style="width:100%;height:1150px;border:0" srcdoc="' + html.escape(quoted, quote=True) + '"></iframe></section>')
    if '<section id="inputs">' not in model or '</nav>' not in model:
        raise ValueError('EUR report layout changed; cannot insert workbook monitoring section')
    model = model.replace('</nav>', '<a href="#quoted-estr-euribor">Workbook ESTR / 6M basis</a></nav>', 1)
    model = model.replace('<section id="inputs">', section + '<section id="inputs">', 1)
    output = ROOT / 'eur_forward_basis_output' / 'EUR_Combined_Monitor.html'
    output.write_text(model, encoding='utf-8')
    return output


def forward_swap_report(market: str, prefix: str) -> Path:
    folder = ROOT / 'sofr_swap_monitor_output'
    if market != 'sofr':
        folder = folder / market
    return latest_report(folder, f'{prefix}_Swap_Monitor.html')


def report_sources() -> list[tuple[str, str, Path]]:
    candidates = [
        ('sofr-forward', 'LCH/CME fwd basis',
         lambda: latest_sofr_forward(ROOT / 'sofr_forward_output')),
        *((f'{FORWARD_SWAP_GROUP}-{market}', title,
           lambda market=market, prefix=prefix: forward_swap_report(market, prefix))
          for market, title, prefix in FORWARD_SWAP_MARKETS),
        ('euribor-forward-ccp', 'Eurex/LCH Euribor fwd basis',
         lambda: latest_sofr_forward(ROOT / 'euribor_forward_ccp_output')),
        ('sofr-butterfly', 'SOFR butterfly',
         lambda: latest_report(ROOT / 'sofr_butterfly_output', 'SOFR_Butterfly_Monitor*.html')),
        ('eur-forward-basis', 'EUR forward basis',
         merged_eur_report),
        ('estr-microstructure', 'ESTR microstructure',
         lambda: latest_report(ROOT / 'estr_microstructure_output', 'ESTR_Microstructure_Monitor_????????.html')),
        ('ccp-basis', 'Euribor/SOFR/TONAR CCP basis',
         lambda: latest_report(ROOT / 'euribor_basis_output', 'Basis_Report_????????.html')),
        ('swaptions', 'Swaption vol & skew',
         lambda: latest_report(ROOT / 'swaption_skew_output', 'Swaption_Skew_Report_Interactive_????????.html')),
        ('eur-tenor-basis', 'EUR tenor basis fair value',
         lambda: latest_report(ROOT / 'eur_tenor_basis_fair_value_output', 'EUR_Tenor_Basis_Fair_Value_????????.html')),
    ]
    sources = []
    for key, title, locate in candidates:
        try:
            sources.append((key, title, locate()))
        except FileNotFoundError as exc:
            print(f'WARNING: skipping {title}: {exc}', flush=True)
    if not sources:
        raise SystemExit('No source reports found. Run without --from-existing first.')
    return sources


def compress_text(value: str) -> str:
    return base64.b64encode(gzip.compress(value.encode('utf-8'), mtime=0)).decode('ascii')


def prepare_documents(sources: list[tuple[str, str, Path]]) -> dict:
    libraries: dict[str, str] = {}
    documents = []
    for key, title, path in sources:
        source = path.read_text(encoding='utf-8')
        original_digest = hashlib.sha256(source.encode('utf-8')).hexdigest()
        if not re.search(r'<html\b', source, re.I) or not re.search(r'</html\s*>', source, re.I):
            raise ValueError(f'Incomplete HTML report: {path}')
        library_ids = []

        def extract_library(match):
            script = match.group(1)
            if 'plotly.js v' not in script[:500]:
                return match.group(0)
            digest = hashlib.sha256(match.group(0).encode('utf-8')).hexdigest()
            libraries.setdefault(digest, compress_text(match.group(0)))
            library_ids.append(digest)
            return PLOTLY_SLOT

        document = PLOTLY_SCRIPT.sub(extract_library, source)
        dates = re.findall(r'20\d{6}', path.stem) or re.findall(r'20\d{2}-\d{2}-\d{2}', str(path.parent))
        source_label = (f'Report dated {dates[-1][:4]}-{dates[-1][4:6]}-{dates[-1][6:]}'
                        if dates and '-' not in dates[-1]
                        else f'Report dated {dates[-1]}' if dates else title)
        # Relative links in the original document retain their original meaning.
        if '<base ' not in document.lower():
            document = re.sub(r'(<head\b[^>]*>)', lambda m: m.group(0) +
                '<base href="' + html.escape(path.resolve().as_uri(), quote=True) + '">', document, count=1, flags=re.I)
        documents.append(dict(id=key, title=title, source=path.name, source_label=source_label,
            libraries=library_ids, data=compress_text(document),
            source_sha256=hashlib.sha256(source.encode('utf-8')).hexdigest(),
            original_source_sha256=original_digest))
    return dict(libraries=libraries, documents=documents)


def build_report(sources: list[tuple[str, str, Path]], output: Path = DEFAULT_OUTPUT,
                 title: str = 'Swap & Rates Research Monitor') -> Path:
    payload = prepare_documents(sources)
    payload['title'] = title
    generated = datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y-%m-%d %H:%M China time')
    def tab(key, label, panel_id):
        return (f'<a class="nav-link" role="tab" id="tab-{key}" aria-controls="panel-{panel_id}" '
                f'aria-selected="false" href="#{key}">{html.escape(label)}</a>')

    primary_tabs, market_tabs = [], []
    for doc in payload['documents']:
        key = doc['id']
        if key.startswith(f'{FORWARD_SWAP_GROUP}-'):
            if not market_tabs:
                primary_tabs.append(tab(FORWARD_SWAP_GROUP, 'Forward swap curves', key))
            market_tabs.append(tab(key, doc['title'], key))
            doc['group'] = FORWARD_SWAP_GROUP
        else:
            primary_tabs.append(tab(key, doc['title'], key))
    buttons = ''.join(primary_tabs)
    market_nav = ('<nav class="market-tabs" role="tablist" aria-label="Forward swap markets" hidden>'
                  + ''.join(market_tabs) + '</nav>') if market_tabs else ''
    panels = ''.join(f'<section class="report-panel" role="tabpanel" id="panel-{d["id"]}" '
        f'aria-labelledby="tab-{d["id"]}" hidden><iframe title="{html.escape(d["title"])}" '
        f'id="frame-{d["id"]}"></iframe></section>' for d in payload['documents'])
    page = '''<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>REPORT_TITLE</title><style>
*{box-sizing:border-box}html,body{height:100%;margin:0}body{font:14px Arial,sans-serif;color:#183247;background:#eef3f7;display:flex;flex-direction:column}
header{flex:none;background:#12344d;color:white;padding:15px 22px 0;box-shadow:0 2px 8px #0002}h1{font-size:22px;margin:0 0 5px}.meta{color:#c7d7e3;font-size:12px;margin:0 0 12px}
nav{display:flex;gap:8px;flex-wrap:wrap}.nav-link{padding:12px 18px;text-decoration:none;color:#e3edf5;border-radius:7px 7px 0 0;font-weight:bold;background:#ffffff13}.nav-link:hover,.nav-link:focus-visible{background:#ffffff30}.nav-link[aria-selected=true]{color:#12344d;background:#fff}
.market-tabs{flex:none;background:#fff;padding:8px 22px;border-bottom:1px solid #d6e1e8}.market-tabs[hidden]{display:none}.market-tabs .nav-link{padding:6px 12px;border-radius:5px;color:#12344d;background:#edf3f7}.market-tabs .nav-link[aria-selected=true]{color:#fff;background:#12344d}
.status-bar{flex:none;display:flex;align-items:center;justify-content:space-between;gap:15px;padding:9px 22px;background:white;border-bottom:1px solid #d6e1e8;color:#526574;font-size:12px}#status{margin:0}.help{white-space:nowrap}main{flex:1;min-height:0}.report-panel{height:100%}.report-panel[hidden]{display:none}iframe{border:0;width:100%;height:100%;display:block;background:white}
@media(max-width:650px){header{padding:12px 10px 0}h1{font-size:18px}.nav-link{padding:10px;font-size:12px}.status-bar{padding:8px 10px}.help{display:none}}
</style></head><body><header><h1>REPORT_TITLE</h1>
<p class="meta">One interactive report · Packaged GENERATED · Source dates shown below; packaging does not refresh market data.</p>
<nav role="tablist" aria-label="Report sections">BUTTONS</nav></header>
MARKET_NAV
<div class="status-bar"><p id="status" role="status" aria-live="polite">Loading report…</p><span class="help">Links can be bookmarked · Chart controls stay within each section</span></div>
<main>PANELS</main><noscript>Enable JavaScript to view the interactive analyses.</noscript>
<script type="application/json" id="report-data">PAYLOAD</script>
<script>
'use strict';
const DATA=JSON.parse(document.getElementById('report-data').textContent);
const LIBRARIES=new Map();
const LOADING=new Map();
let activeId=null;
async function unzip(encoded){
  if(typeof DecompressionStream==='undefined') throw new Error('Please open this report in a current version of Chrome, Edge, Firefox or Safari.');
  const bytes=Uint8Array.from(atob(encoded),c=>c.charCodeAt(0));
  return await new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'))).text();
}
async function loadDocument(doc){
  const libraries=doc.libraries.map(id=>{
    if(!LIBRARIES.has(id)) LIBRARIES.set(id,unzip(DATA.libraries[id]));
    return LIBRARIES.get(id);
  });
  const [source,...resolved]=await Promise.all([unzip(doc.data),...libraries]);
  let slot=0;
  const content=source.replace(/<!-- SWAP_COMBINED_PLOTLY_LIBRARY -->/g,()=>resolved[slot++]);
  const frame=document.getElementById('frame-'+doc.id);
  await new Promise((resolve,reject)=>{
    frame.onload=resolve;
    frame.onerror=()=>reject(new Error('Could not load '+doc.title));
    frame.srcdoc=content;
  });
}
function showStatus(doc){
  document.getElementById('status').textContent=doc.title+' · '+doc.source_label+' · '+doc.source;
}
async function selectSection(){
  const requested=location.hash.slice(1);
  const doc=DATA.documents.find(d=>d.id===requested)||DATA.documents.find(d=>d.group===requested)||DATA.documents[0];
  activeId=doc.id;
  document.querySelectorAll('.nav-link').forEach(link=>{
    const current=link.id==='tab-'+doc.id;
    const group=doc.group && link.id==='tab-'+doc.group;
    const selected=current || Boolean(group);
    link.setAttribute('aria-selected',String(selected));link.tabIndex=selected?0:-1;
    if(group)link.setAttribute('aria-controls','panel-'+doc.id);
  });
  const markets=document.querySelector('.market-tabs');
  if(markets)markets.hidden=!doc.group;
  DATA.documents.forEach(d=>{document.getElementById('panel-'+d.id).hidden=d.id!==doc.id;});
  document.title=doc.title+' | '+DATA.title;
  document.getElementById('status').textContent='Loading '+doc.title+'…';
  if(!LOADING.has(doc.id)) LOADING.set(doc.id,loadDocument(doc));
  try{
    await LOADING.get(doc.id);
    if(activeId===doc.id){
      showStatus(doc);
      // Resize charts after re-showing a previously hidden section.
      const win=document.getElementById('frame-'+doc.id).contentWindow;
      win.dispatchEvent(new win.Event('resize'));
    }
  }catch(error){
    LOADING.delete(doc.id);
    if(activeId===doc.id)document.getElementById('status').textContent='Unable to load '+doc.title+': '+error.message;
  }
}
document.querySelectorAll('nav[role="tablist"]').forEach(nav=>{
  nav.addEventListener('keydown',event=>{
    if(!['ArrowLeft','ArrowRight','Home','End'].includes(event.key))return;
    event.preventDefault();
    const links=Array.from(nav.querySelectorAll('.nav-link'));
    const i=links.findIndex(link=>link===event.target);
    const n=links.length;
    const next=event.key==='Home'?0:event.key==='End'?n-1:(i+(event.key==='ArrowRight'?1:-1)+n)%n;
    location.hash=links[next].hash;
    links[next].focus();
  });
});
window.addEventListener('hashchange',selectSection);
selectSection();
</script></body></html>'''
    page = (page.replace('REPORT_TITLE', html.escape(title)).replace('GENERATED', html.escape(generated))
            .replace('BUTTONS', buttons).replace('MARKET_NAV', market_nav).replace('PANELS', panels))
    page = page.replace('PAYLOAD', json.dumps(payload, separators=(',', ':')).replace('</', '<\\/'))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(page, encoding='utf-8')
    print(f'Combined report: {output} ({output.stat().st_size / 1024**2:.1f} MB)')
    for _, title, path in sources:
        print(f'  {title}: {path}')
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--from-existing', action='store_true', help='Package existing reports without querying Bloomberg')
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if not args.from_existing:
        refresh_reports()
    build_report(report_sources(), args.output)


if __name__ == '__main__':
    main()
