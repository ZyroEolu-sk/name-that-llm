"""Informe HTML local de la influencia de los fragmentos de texto."""

from html import escape


def render_case(text, predicted, a, b, margin, blocks, *, true_model=None,
                row_id=None, prompt_id=None, recomputed_prediction=None):
    scale = max((abs(delta) for _, _, delta in blocks if delta is not None), default=0)
    marked, rows = [], []
    last = 0
    for start, end, delta in blocks:
        marked.append(escape(text[last:start]))
        words = escape(text[start:end])
        if delta is None:
            title = "Retirar este fragmento dejaría el texto sin tokens"
            color = "#e2e6e8"
            without = change = "Sin medida"
        else:
            change, without = f"{delta:+.4f}", f"{margin - delta:+.4f}"
            title = f"Margen sin el fragmento {without} · Δ {change}"
            rgb = "38,144,106" if delta > 0 else "217,116,37"
            alpha = 0.6 * abs(delta) / scale if scale else 0
            color = f"rgba({rgb},{alpha:.3f})"
        marked.append(f'<span title="{title}" style="background:{color}">{words}</span>')
        rows.append(f'<tr><td>{words}</td><td>{without}</td><td>{change}</td></tr>')
        last = end
    notes = []
    if last < len(text):
        marked.append(f'<span class="unseen" title="Fuera de la entrada evaluada">{escape(text[last:])}</span>')
        if text[last:].strip():
            notes.append("El texto final en gris queda fuera de la entrada evaluada.")
    if any(delta is None for _, _, delta in blocks):
        notes.append("Un fragmento queda sin medida si retirarlo dejaría la entrada sin tokens.")
    if recomputed_prediction is not None and predicted != recomputed_prediction:
        notes.append(f"La nueva inferencia dio <b>{escape(recomputed_prediction)}</b>. "
                     "La pareja comparada corresponde a la predicción guardada. "
                     "Los márgenes proceden de la nueva inferencia.")

    outcome = "Sin etiqueta"
    if true_model is not None:
        outcome = "Acierto" if predicted == true_model else "Error"
    real = escape(true_model) if true_model is not None else "Desconocido"
    body = f"""<dl><div><dt>Modelo real</dt><dd>{real}</dd></div>
<div><dt>Modelo predicho</dt><dd>{escape(predicted)}</dd></div>
<div><dt>Resultado</dt><dd>{outcome}</dd></div></dl>
<p><b class="model-a">A · {escape(a)}</b> frente a <b class="model-b">B · {escape(b)}</b>.
Margen original A − B <strong>{margin:+.4f}</strong>.</p>
<div class="passage">{''.join(marked)}</div>
{''.join(f'<p class="note">{note}</p>' for note in notes)}
<details class="breakdown"><summary>Ver valores por fragmento ({len(rows)})</summary>
<table><thead><tr><th scope="col">Fragmento retirado</th><th scope="col">Margen sin el fragmento</th>
<th scope="col">Δ de margen</th></tr></thead><tbody>{''.join(rows)}</tbody></table></details>"""
    if row_id is None:
        return f'<section class="single">{body}</section>'
    prompt = f" · Prompt {escape(prompt_id)}" if prompt_id is not None else ""
    search = escape(" ".join(v for v in (row_id, prompt_id, true_model, predicted, a, b) if v))
    return f"""<details class="case" data-outcome="{outcome}" data-search="{search}">
<summary><b>{escape(row_id)}</b>{prompt} · {outcome} · {escape(predicted)}</summary>
<div class="content">{body}</div></details>"""


_STYLE = """
*{box-sizing:border-box}body{max-width:65rem;margin:auto;padding:1.5rem;color:#1e3541;background:#fafcfb;
font:1rem/1.55 Inter,Arial,sans-serif}h1{line-height:1.12;font-size:2rem;margin:1.5rem 0 1rem}
summary{cursor:pointer;padding:.75rem 0}summary:focus-visible,input:focus-visible,select:focus-visible{outline:3px solid #347c94}
.filters{display:flex;align-items:end;flex-wrap:wrap;gap:.8rem;margin:1.5rem 0}.filters[hidden],.case[hidden]{display:none}
label{display:grid;gap:.25rem}input,select{font:inherit;color:inherit;background:white;border:1px solid #83969b;
border-radius:.25rem;padding:.3rem .55rem}input{width:min(19rem,82vw)}
.case{border-top:1px solid #c6d1d2}.case>summary{overflow-wrap:anywhere}.content,.single{padding:.2rem 0 1rem}
dl{display:flex;flex-wrap:wrap;gap:.6rem 2rem;margin:.45rem 0}dt{font-size:.85rem;color:#455962}dd{font-weight:650;margin:0}
.model-a,.model-b{padding:.12rem .3rem;border-radius:.22rem}.model-a{background:#c4e5d8}.model-b{background:#f9d6b9}
.passage{white-space:pre-wrap;overflow-wrap:anywhere;background:white;padding:1rem;border:1px solid #d0dddd;
font-size:1.09rem;line-height:1.85}.unseen,.note{color:#57666d}.note{margin:.4rem 0}
table{border-collapse:collapse;width:100%;table-layout:fixed;margin-bottom:1rem}td,th{padding:.45rem .5rem;text-align:right;
border-bottom:1px solid #d0dddd;overflow-wrap:anywhere;font-variant-numeric:tabular-nums}
th:first-child,td:first-child{width:50%;text-align:left}td:first-child{white-space:pre-wrap}th{background:#eaf2f1}
"""

_FILTERS = """<div class="filters" id="filters" hidden>
<label>Buscar por ID, prompt, modelo o texto <input id="search" type="search"></label>
<label>Resultado <select id="outcome"><option value="">Todos</option>
<option value="Acierto">Aciertos</option><option value="Error">Errores</option></select></label>
<output id="count" aria-live="polite"></output></div>"""

_SCRIPT = """<script>
const cases = Array.from(document.querySelectorAll('.case'), element => ({
    element, search: (element.dataset.search + ' ' + element.querySelector('.passage').textContent).toLowerCase()
}));
const search = document.getElementById('search'), outcome = document.getElementById('outcome');
function filterCases() {
    const query = search.value.trim().toLowerCase();
    let visible = 0;
    for (const item of cases) {
        const matches = item.search.includes(query) && (!outcome.value || item.element.dataset.outcome === outcome.value);
        item.element.hidden = !matches;
        if (matches) visible++;
    }
    const unit = cases.length === 1 ? ' texto' : ' textos';
    document.getElementById('count').textContent = visible + ' de ' + cases.length + unit;
}
search.addEventListener('input', filterCases);
outcome.addEventListener('change', filterCases);
document.getElementById('filters').hidden = false;
filterCases();
</script>"""


def render_report(case_html, *, total=1, bulk=False):
    title = "Influencia de los fragmentos en la predicción"
    count = f"<p>{total} {'texto' if total == 1 else 'textos'} de validación</p>" if bulk else ""
    return f"""<!doctype html>
<html lang="es"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title><style>{_STYLE}</style></head><body><main><h1>{title}</h1>{count}
<p>Para cada texto se calcula el margen entre los logits de A y B. Cada Δ es el margen original
menos el margen al retirar solo ese fragmento. El verde (Δ positivo) favorece a A y el naranja
(Δ negativo) favorece a B. La intensidad se ajusta por separado en cada texto.</p>
<p>Retirar el fragmento final también cambia el último token que lee el clasificador.</p>
{_FILTERS if bulk else ''}{case_html}</main>{_SCRIPT if bulk else ''}</body></html>"""
