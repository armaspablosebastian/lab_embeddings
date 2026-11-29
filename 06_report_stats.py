import os
import sys
import io
import base64
import pickle

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from dotenv import load_dotenv
from loguru import logger

import paths

logger.remove()
logger.add(sys.stderr, level="INFO")

load_dotenv()

OUTPUT_HTML = 'stats_report.html'
LOCAL_REPORTS_DIR = os.path.join('data', 'reports')

CHART_BG = '#1e1e1e'
CHART_FG = '#e0e0e0'
CHART_ACCENT = '#5b9bd5'

PLATEAU_MIN_RUN = 4
LOW_CARDINALITY_MAX_DISTINCT = 8
EXTREME_TAIL_RATIO = 5


def load_stats():
    out_path = paths.get_stats_out_path()
    pcloud_path = paths.cloud_storage.parse_s3_path(out_path)
    body = paths.cloud_storage.s3_client.get_object(Bucket=pcloud_path.bucket, Key=pcloud_path.key)['Body'].read()
    return pickle.loads(body)


def fig_to_base64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight', dpi=110, facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode('ascii')


def style_axes(ax):
    ax.set_facecolor(CHART_BG)
    ax.tick_params(axis='x', colors=CHART_FG)
    ax.tick_params(axis='y', colors=CHART_FG)
    for spine in ax.spines.values():
        spine.set_color(CHART_FG)


def line_chart(x, y, title, xlabel, ylabel='value'):
    fig, ax = plt.subplots(figsize=(6.5, 3.5))
    fig.patch.set_facecolor(CHART_BG)
    ax.plot(x, y, color=CHART_ACCENT, marker='o', markersize=3)
    ax.set_title(title, color=CHART_FG)
    ax.set_xlabel(xlabel, color=CHART_FG)
    ax.set_ylabel(ylabel, color=CHART_FG)
    style_axes(ax)
    fig.tight_layout()
    return fig_to_base64(fig)


def detect_plateaus(values, min_run=PLATEAU_MIN_RUN):
    findings = []

    tail_val = values[-1]
    run = 1
    for v in values[-2::-1]:
        if v == tail_val:
            run += 1
        else:
            break
    if run >= min_run:
        findings.append(
            f'Los ultimos {run} cuantiles son exactamente {tail_val:,.0f} -- revisar si es un '
            f'valor centinela/tope artificial en el dato de origen.')

    head_val = values[0]
    run = 1
    for v in values[1:]:
        if v == head_val:
            run += 1
        else:
            break
    if run >= min_run:
        findings.append(
            f'Los primeros {run} cuantiles son exactamente {head_val:,.0f} -- hay una porcion '
            f'grande de valores en ese piso.')

    return findings


def detect_low_cardinality(values, max_distinct=LOW_CARDINALITY_MAX_DISTINCT):
    distinct = sorted(set(values))
    if len(distinct) > max_distinct:
        return None
    shown = ', '.join(f'{v:,.0f}' for v in distinct)
    return (f'Solo {len(distinct)} valores distintos en los {len(values)} cuantiles ({shown}) -- '
            f'probablemente un campo categorico/con valores fijos, no continuo. Las mesetas de '
            f'arriba y abajo son estructurales, no un problema de dato.')


def detect_extreme_tail(values, ratio_threshold=EXTREME_TAIL_RATIO):
    p99, p100 = values[-2], values[-1]
    if p99 > 0 and p100 / p99 >= ratio_threshold:
        return (f'El maximo (p100={p100:,.0f}) es {p100 / p99:,.1f}x mas grande que el p99 '
                f'({p99:,.0f}) -- revisar si es un valor real extremo o un error/centinela de dato.')
    return None


def detect_isolated_low_outlier(values, ratio_threshold=EXTREME_TAIL_RATIO):
    p0, p1, p5 = values[0], values[1], values[2]
    gap_low = p1 - p0
    gap_next = p5 - p1
    if gap_next > 0 and gap_low >= ratio_threshold * gap_next:
        return (f'El salto entre p0 ({p0:,.0f}) y p1 ({p1:,.0f}) es mucho mas grande que entre '
                f'p1 y p5 ({p5:,.0f}) -- p0 podria ser un outlier/error aislado, no parte de la '
                f'distribucion real.')
    return None


def analyze_field(values):
    low_card = detect_low_cardinality(values)
    if low_card:
        return [low_card]

    findings = detect_plateaus(values)

    extreme_tail = detect_extreme_tail(values)
    if extreme_tail:
        findings.append(extreme_tail)

    isolated_low = detect_isolated_low_outlier(values)
    if isolated_low:
        findings.append(isolated_low)

    return findings


def stats_table_html(stats):
    header = ''.join(f'<th>{col}</th>' for col in stats.columns)
    rows = ''.join(
        '<tr><td>{:.2f}</td>{}</tr>'.format(
            idx,
            ''.join(f'<td>{val:,.2f}</td>' for val in row)
        )
        for idx, row in stats.iterrows()
    )
    return f'<table><tr><th>quantile</th>{header}</tr>{rows}</table>'


def build_charts_and_findings(stats):
    charts_html = ''
    findings_by_field = {}

    for field in stats.columns:
        values = stats[field].tolist()
        chart = line_chart(stats.index.tolist(), values, field, 'quantile', field)
        charts_html += f'<div class="chart"><h3>{field}</h3><img src="data:image/png;base64,{chart}"/></div>'
        findings_by_field[field] = analyze_field(values)

    return charts_html, findings_by_field


def findings_html_block(findings_by_field):
    rows = ''.join(
        f'<li><strong>{field}</strong>: {finding}</li>'
        for field, findings in findings_by_field.items() for finding in findings
    )
    if not rows:
        return '<h2>Chequeos automaticos</h2><p>No se detecto nada raro con los chequeos actuales.</p>'
    return f'<h2>Chequeos automaticos</h2><ul>{rows}</ul>'


def build_stats_report():
    stats = load_stats()

    charts_html, findings_by_field = build_charts_and_findings(stats)
    findings_html = findings_html_block(findings_by_field)

    html = f'''<!doctype html>
<html>
<head>
<meta charset="utf-8">
<title>Reporte de estadisticas numericas</title>
<style>
body {{ font-family: -apple-system, Arial, sans-serif; margin: 2rem; background: #121212; color: #e0e0e0; }}
h1, h2, h3 {{ color: #f0f0f0; }}
h1 {{ margin-bottom: 0; }}
.subtitle {{ color: #999; margin-top: 0.25rem; }}
table {{ border-collapse: collapse; margin: 1rem 0; width: 100%; }}
td, th {{ border: 1px solid #3a3a3a; padding: 4px 10px; text-align: right; font-size: 0.85rem; }}
th:first-child, td:first-child {{ text-align: left; }}
.charts {{ display: flex; flex-wrap: wrap; gap: 1.5rem; }}
.chart {{ flex: 1 1 30%; min-width: 320px; }}
.chart img {{ max-width: 100%; }}
code {{ background: #1f2026; padding: 0.1rem 0.35rem; border-radius: 4px; }}
ul {{ line-height: 1.6; }}
</style>
</head>
<body>
<h1>Reporte de estadisticas numericas</h1>
<p class="subtitle">Cuantiles aproximados (reservoir sampling) sobre los campos numericos, calculados por build_quantiles.py</p>

<h2>Tabla de cuantiles</h2>
{stats_table_html(stats)}

<h2>Distribuciones</h2>
<div class="charts">
{charts_html}
</div>

{findings_html}

</body>
</html>
'''

    os.makedirs(LOCAL_REPORTS_DIR, exist_ok=True)
    local_path = os.path.join(LOCAL_REPORTS_DIR, OUTPUT_HTML)
    with open(local_path, 'w', encoding='utf-8') as f:
        f.write(html)
    logger.info(f'Reporte generado en {os.path.abspath(local_path)}')

    out_path = f'{paths.reports_path}/{OUTPUT_HTML}'
    paths.cloud_storage.upload_serialized(out_path, html.encode('utf-8'))
    logger.info(f'Reporte subido a {out_path}')

    return stats


def main():
    build_stats_report()


if __name__ == '__main__':
    main()
