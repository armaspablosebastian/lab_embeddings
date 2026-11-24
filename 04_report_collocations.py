import os
import sys
import io
import base64
import tempfile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from dotenv import load_dotenv
from loguru import logger

import paths
from tokenizer import Tokenizer

logger.remove()
logger.add(sys.stderr, level="INFO")

load_dotenv()

OUTPUT_HTML = 'collocations_report.html'
LOCAL_REPORTS_DIR = os.path.join('data', 'reports')

FIELDS = ['job_titles', 'field_of_study', 'degree', 'company_specialties']
LEVELS = ['bigram', 'trigram', 'tetragram']

# The collocations are uploaded keyed by the actual dict key of the field
# (see FIELD_KEYS in 03_collocations.py), which differs from 'job_titles' only.
FIELD_KEYS = {
    'job_titles': 'job_title_name',
    'field_of_study': 'field_of_study',
    'degree': 'degree',
    'company_specialties': 'company_specialties',
}

CHART_BG = '#1e1e1e'
CHART_FG = '#e0e0e0'
CHART_ACCENT = '#5b9bd5'

TOP_N_PHRASES = 15

EXAMPLE_PHRASES = {
    'job_titles': [
        'Software Engineer', 'Senior Software Engineer', 'Vice President of Sales',
        'Chief Executive Officer', 'Human Resources Manager', 'Project Manager',
        'Data Scientist', 'Customer Service Representative', 'Marketing Manager',
        'Registered Nurse',
    ],
    'field_of_study': [
        'Computer Science', 'Business Administration', 'Mechanical Engineering',
        'Electrical Engineering', 'International Business', 'Political Science',
        'Applied Mathematics', 'Civil Engineering', 'Marketing and Communications',
        'Psychology',
    ],
    'degree': [
        'Bachelor of Science', 'Master of Business Administration', 'Bachelor of Arts',
        'Master of Science', 'Doctor of Philosophy', 'Associate Degree',
        'Bachelor of Engineering', 'Master of Arts', 'Bachelor of Technology',
        'Juris Doctor',
    ],
    'company_specialties': [
        'Cloud Computing', 'Artificial Intelligence', 'Digital Marketing',
        'Software Development', 'Financial Services', 'Human Resources',
        'Supply Chain Management', 'Data Analytics', 'Customer Relationship Management',
        'Renewable Energy',
    ],
}


def load_tokenizer(field):
    colloc_path = paths.get_collocations_out_path(FIELD_KEYS[field])
    if not paths.cloud_storage.cloud_path_exists(colloc_path):
        logger.warning(f'No collocations found for {field} at {colloc_path}')
        return None
    with tempfile.NamedTemporaryFile(delete=True) as tmp:
        paths.cloud_storage.fetch_local(colloc_path, tmp.name)
        return Tokenizer.load(tmp.name)


def count_delimiter_leaks(phrasegrams):
    return sum(1 for key in phrasegrams if '(' in key or ')' in key)


def fig_to_base64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight', dpi=110, facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode('ascii')


def style_axes(ax):
    ax.set_facecolor(CHART_BG)
    ax.tick_params(axis='x', rotation=45, colors=CHART_FG)
    ax.tick_params(axis='y', colors=CHART_FG)
    for spine in ax.spines.values():
        spine.set_color(CHART_FG)


def bar_chart(labels, values, title, xlabel, ylabel='count'):
    fig, ax = plt.subplots(figsize=(8, 4))
    fig.patch.set_facecolor(CHART_BG)
    ax.bar(labels, values, color=CHART_ACCENT)
    ax.set_title(title, color=CHART_FG)
    ax.set_xlabel(xlabel, color=CHART_FG)
    ax.set_ylabel(ylabel, color=CHART_FG)
    style_axes(ax)
    fig.tight_layout()
    return fig_to_base64(fig)


def grouped_bar_chart(categories, series, title, ylabel='count'):
    fig, ax = plt.subplots(figsize=(9, 4.5))
    fig.patch.set_facecolor(CHART_BG)
    n_series = len(series)
    width = 0.8 / n_series
    x = range(len(categories))
    colors = ['#5b9bd5', '#70ad47', '#ffc000']
    for i, (name, values) in enumerate(series.items()):
        offsets = [xi + (i - n_series / 2 + 0.5) * width for xi in x]
        ax.bar(offsets, values, width=width, label=name, color=colors[i % len(colors)])
    ax.set_xticks(list(x))
    ax.set_xticklabels(categories)
    ax.set_title(title, color=CHART_FG)
    ax.set_ylabel(ylabel, color=CHART_FG)
    legend = ax.legend(facecolor=CHART_BG, edgecolor=CHART_FG, labelcolor=CHART_FG)
    style_axes(ax)
    fig.tight_layout()
    return fig_to_base64(fig)


def histogram_chart(values, title, xlabel, bins=20):
    fig, ax = plt.subplots(figsize=(6.5, 3.5))
    fig.patch.set_facecolor(CHART_BG)
    if values:
        ax.hist(values, bins=bins, color=CHART_ACCENT)
    ax.set_title(title, color=CHART_FG)
    ax.set_xlabel(xlabel, color=CHART_FG)
    ax.set_ylabel('count', color=CHART_FG)
    ax.tick_params(axis='x', colors=CHART_FG)
    ax.tick_params(axis='y', colors=CHART_FG)
    for spine in ax.spines.values():
        spine.set_color(CHART_FG)
    fig.tight_layout()
    return fig_to_base64(fig)


def analyze_field(field, tokenizer):
    models = {'bigram': tokenizer.bigram, 'trigram': tokenizer.trigram, 'tetragram': tokenizer.tetragram}

    vocab_sizes = {level: len(model.phrasegrams) for level, model in models.items()}
    score_values = {level: list(model.phrasegrams.values()) for level, model in models.items()}
    top_phrases = {
        level: sorted(model.phrasegrams.items(), key=lambda kv: -kv[1])[:TOP_N_PHRASES]
        for level, model in models.items()
    }
    delimiter_leaks = {level: count_delimiter_leaks(model.phrasegrams) for level, model in models.items()}

    examples = []
    merged_counts = {level: 0 for level in LEVELS}
    for phrase in EXAMPLE_PHRASES[field]:
        unigrams = tokenizer.simple_tokenize(phrase)
        bigrams = tokenizer.bigram_tokenize(phrase)
        trigrams = tokenizer.trigram_tokenize(phrase)
        tetragrams = tokenizer.tetragram_tokenize(phrase)

        if len(bigrams) < len(unigrams):
            merged_counts['bigram'] += 1
        if len(trigrams) < len(unigrams):
            merged_counts['trigram'] += 1
        if len(tetragrams) < len(unigrams):
            merged_counts['tetragram'] += 1

        examples.append(dict(phrase=phrase, unigrams=unigrams, bigrams=bigrams,
                              trigrams=trigrams, tetragrams=tetragrams))

    return dict(field=field, available=True, vocab_sizes=vocab_sizes, score_values=score_values,
                top_phrases=top_phrases, delimiter_leaks=delimiter_leaks, examples=examples,
                merged_counts=merged_counts, n_examples=len(EXAMPLE_PHRASES[field]))


def collect_field_reports():
    reports = []
    for field in FIELDS:
        logger.info(f'Loading collocations for {field}...')
        tokenizer = load_tokenizer(field)
        if tokenizer is None:
            reports.append(dict(field=field, available=False))
            continue
        reports.append(analyze_field(field, tokenizer))
    return reports


def phrase_rows_html(top_phrases_for_level):
    if not top_phrases_for_level:
        return '<tr><td colspan="2">(sin frases)</td></tr>'
    return ''.join(
        f'<tr><td>{phrase.replace("(", "_").replace(")", "_")}</td><td>{score:.4f}</td></tr>'
        for phrase, score in top_phrases_for_level
    )


def example_rows_html(examples):
    return ''.join(
        f'<tr><td>{ex["phrase"]}</td>'
        f'<td>{" ".join(ex["unigrams"])}</td>'
        f'<td>{" ".join(ex["bigrams"])}</td>'
        f'<td>{" ".join(ex["trigrams"])}</td>'
        f'<td>{" ".join(ex["tetragrams"])}</td></tr>'
        for ex in examples
    )


def render_field_section(report):
    field = report['field']

    if not report['available']:
        return f'''
<h2>{field}</h2>
<p class="warn">No hay collocations guardadas todavía para este campo en el bucket.</p>
'''

    vocab_sizes = report['vocab_sizes']
    delimiter_leaks = report['delimiter_leaks']
    merged_counts = report['merged_counts']
    n_examples = report['n_examples']

    summary_rows = ''.join(
        f'<tr><td>{level}</td><td>{vocab_sizes[level]:,}</td>'
        f'<td class="{"warn" if delimiter_leaks[level] else ""}">{delimiter_leaks[level]:,}</td>'
        f'<td>{merged_counts[level]}/{n_examples}</td></tr>'
        for level in LEVELS
    )

    histograms = ''.join(
        f'<div class="chart"><h3>Distribución de scores — {level}</h3>'
        f'<img src="data:image/png;base64,'
        f'{histogram_chart(report["score_values"][level], f"{field} · {level} scores", "npmi score")}"/></div>'
        for level in LEVELS
    )

    top_tables = ''.join(
        f'<div class="chart"><h3>Top {TOP_N_PHRASES} frases — {level}</h3>'
        f'<table><tr><th>Frase</th><th>Score</th></tr>{phrase_rows_html(report["top_phrases"][level])}</table></div>'
        for level in LEVELS
    )

    examples_table = example_rows_html(report['examples'])

    return f'''
<h2>{field}</h2>

<table class="summary">
<tr><th>Nivel</th><th>Vocabulario</th><th>Fuga de delimitador</th><th>Merges en ejemplos</th></tr>
{summary_rows}
</table>

<h3>Distribución de scores por nivel</h3>
<div class="charts">
{histograms}
</div>

<h3>Top frases por nivel</h3>
<div class="charts">
{top_tables}
</div>

<h3>Playground — 10 frases de ejemplo</h3>
<table>
<tr><th>Frase</th><th>Unigramas</th><th>Bigrama</th><th>Trigrama</th><th>Tetragrama</th></tr>
{examples_table}
</table>
'''


def render_html(reports):
    available = [r for r in reports if r['available']]

    overview_chart = ''
    if available:
        categories = [r['field'] for r in available]
        series = {level: [r['vocab_sizes'][level] for r in available] for level in LEVELS}
        overview_chart = (
            '<div class="chart" style="flex-basis:100%;">'
            '<h3>Tamaño de vocabulario por campo y nivel</h3>'
            f'<img src="data:image/png;base64,{grouped_bar_chart(categories, series, "Vocabulario aprendido")}"/>'
            '</div>'
        )

    field_sections = ''.join(render_field_section(r) for r in reports)

    return f'''<!doctype html>
<html>
<head>
<meta charset="utf-8">
<title>Reporte de collocations</title>
<style>
body {{ font-family: -apple-system, Arial, sans-serif; margin: 2rem; background: #121212; color: #e0e0e0; }}
h1, h2, h3 {{ color: #f0f0f0; }}
h1 {{ margin-bottom: 0; }}
.subtitle {{ color: #999; margin-top: 0.25rem; }}
table {{ border-collapse: collapse; margin: 1rem 0; width: 100%; }}
td, th {{ border: 1px solid #3a3a3a; padding: 4px 10px; text-align: left; font-size: 0.9rem; }}
.summary td:first-child {{ font-weight: 600; }}
.charts {{ display: flex; flex-wrap: wrap; gap: 1.5rem; }}
.chart {{ flex: 1 1 45%; min-width: 420px; }}
.chart img {{ max-width: 100%; }}
.chart table {{ font-size: 0.85rem; }}
.warn {{ color: #ff6b6b; font-weight: 600; }}
</style>
</head>
<body>
<h1>Reporte de collocations</h1>
<p class="subtitle">Chequeos de salud sobre los modelos ya entrenados en {paths.collocations_path}</p>

<h2>Overview</h2>
<div class="charts">
{overview_chart}
</div>

{field_sections}

</body>
</html>
'''


def build_collocations_report():
    reports = collect_field_reports()
    html = render_html(reports)

    os.makedirs(LOCAL_REPORTS_DIR, exist_ok=True)
    local_path = os.path.join(LOCAL_REPORTS_DIR, OUTPUT_HTML)
    with open(local_path, 'w', encoding='utf-8') as f:
        f.write(html)
    logger.info(f'Reporte generado en {os.path.abspath(local_path)}')

    out_path = f'{paths.reports_path}/{OUTPUT_HTML}'
    paths.cloud_storage.upload_serialized(out_path, html.encode('utf-8'))
    logger.info(f'Reporte subido a {out_path}')

    return reports


def main():
    build_collocations_report()


if __name__ == '__main__':
    main()
