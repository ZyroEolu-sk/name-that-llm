"""Build an evidence-linked idea inventory and full table, preserving negative results."""
from pathlib import Path
from datetime import datetime, timezone
import json
import numpy as np
import pandas as pd
from bs4 import BeautifulSoup
from evaluate import ROOT, read, sha, save

OUT = ROOT / "reports/classification_overview_20261115"
OUT.mkdir(parents=True, exist_ok=True)
catalog_notes = {
1: ("Propuesta", "DNA-GPT / continuaciones: sin ablación propia completa de esta receta."),
2: ("Propuesta", "Variantes de uso de continuaciones; ninguna ganancia aislada demostrada."),
3: ("Propuesta", "Elegir puntos de corte con libertad de continuación; sin ensayo controlado."),
4: ("Propuesta", "Ponderar fragmentos distintivos frente a genéricos; sin ensayo controlado."),
5: ("Parcial / pendiente", "Adaptador generativo por autor: componente likelihood heredado en Reliable; falta ablación propia independiente de esta propuesta."),
6: ("Propuesta", "Sorpresa y continuaciones con referencias locales; sin ganancia propia medida."),
7: ("Propuesta", "Especialistas de confusiones: falta evaluar su aportación y errores hacia terceras clases."),
8: ("Propuesta", "Medir imitación del prefijo mediante intervenciones; pendiente."),
9: ("Propuesta", "Contraejemplos contra atajos: pendiente de generación y comparación controlada."),
10: ("Metodología", "Prioridades; no es una arquitectura independiente ni una ganancia medible."),
11: ("Parcial", "Aumento de respuestas completas probado. Aumento por continuaciones bajo prefijo común, pendiente. Qwen v005 low: +1,30 pp; cambia el lote además del razonamiento."),
12: ("Probada", "Triplet con ModernBERT originales hasta meseta: +0,19 pp, media emparejada de 3 semillas; sin mejora convincente."),
13: ("Propuesta", "Vector de compatibilidad con continuaciones de distintos generadores: pendiente."),
14: ("Propuesta", "Destilar compatibilidad/generación a un clasificador: pendiente."),
15: ("Propuesta", "Factorizar autor del prefijo y autor de continuación: pendiente."),
16: ("Propuesta", "Piloto de 480 continuaciones: propuesta concreta, no resultado ejecutado."),
17: ("Metodología", "Partición por prompt y procedencia; requisito para interpretar las métricas, no una mejora aislada."),
18: ("Probada en variantes", "Estilometría + TF-IDF histórico +3,15 pp; rama explícita ModernBERT originales hasta meseta -2,16 pp. No trasladar una ganancia entre arquitecturas."),
19: ("Parcial", "POS como entrada tiene ajuste detenido sin reserva. Las ramas gramaticales posteriores no aíslan esa prueba."),
20: ("Metodología", "Selección de variables lingüísticas; sus aportaciones están en las ablaciones, no en este apartado por sí solo."),
21: ("Metodología", "Normalización/selección solo fit; no representa un modelo adicional."),
22: ("Propuesta", "Secuencia sintéticos → puente de dominio → oficiales no comparada íntegramente en nuestros experimentos."),
23: ("Probada", "CNN sobre embeddings ModernBERT: +2,28 pp originales, +1,23 pp con augmentation5512; medias de 3 semillas hasta meseta."),
24: ("Probada / extensión pendiente", "163.970 recombinaciones: +2,04 pp en piloto de presupuesto emparejado. Extensión al ensemble Reliable aún sin ejecutar."),
25: ("Probada", "Qwen congelado: rama lingüística -0,31 pp y memoria -0,80 pp, medias de 3 semillas; no mejora demostrada."),
26: ("Metodología", "Regla de elegibilidad +1 pp para considerar repeticiones; no implica repetición automática."),
27: ("Propuesta", "Focal loss: registrada, no implementada ni evaluada."),
28: ("Propuesta / relacionada", "Gram completa con proyección entrenable pendiente. PCA/covarianzas evaluadas no equivalen a esta campaña."),
29: ("Parcial detenido", "Texto + POS: checkpoint1980, mejor desarrollo25,46%; sin reserva. POS-only cancelado."),
30: ("Parcial", "Sintaxis cabeza profunda manual: parcial, sin comparación completa. Grupos explícitos posteriores: -3,15 pp individual, +0,56 pp frente al ensemble con control, pero -1,11 pp frente a Qwen solo."),
31: ("Probada", "Seis variantes ModernBERT: ninguna mezcla fija supera Qwen histórico solo (50%). Ver las siete filas, control incluido."),
32: ("Probada", "PCA/ángulos/FC: 24 familias ModernBERT y 41 Qwen; resultados y controles por familia en la tabla detallada. Sin ganador universal."),
33: ("Referencia externa", "Notebook público 0,684/0,687 inspeccionado, no reproducido íntegramente por nosotros. Su título no demuestra la ganancia de cada pieza."),
34: ("Referencia externa / pendiente", "CatBoost/LightGBM/XGBoost y AdaBoost: sin ablación propia completa; no confundir con boosting neuronal."),
35: ("Probada", "Boosting de cabezas ModernBERT congelado: +0,56 pp frente a base y +0,19 pp frente a promedio; intervalos incluyen cero."),
36: ("Probada", "Boosting con LLM LoRA completos: +2,41 pp frente a base, IC95[0,37;4,26]; +0,74 pp frente a promedio, IC95[-1,48;2,78]."),
}
soup = BeautifulSoup((ROOT / "ideas-name-that-llm.html").read_text(), "html.parser")
catalog = []
for number in range(1, 37):
    title = soup.find(id=f"seccion-{number}").get_text(" ", strip=True)
    status, contribution = catalog_notes[number]
    catalog.append(dict(id=str(number), idea=title, estado=status, aportacion=contribution,
                        fuente=f"ideas-name-that-llm.html#seccion-{number}"))
extras = [
("Qwen: lectura lineal ocho capas", "Probada", "41,85% reserva; +4,63 pp frente a lineal última capa. Cambian cantidad y selección de capas.", "outputs/pca_qwen_lora_v1/layer_comparisons.json"),
("Qwen: capas individuales y retirada de una capa", "Probada", "Ninguna capa individual supera ocho capas. Sin capa20:42,04%, +0,19 pp; no mejora convincente.", "outputs/qwen_followup_v1/cpu/results.json"),
("Qwen: mezcla aprendida de capas", "Probada", "40,00%; -1,85 pp frente a lineal ocho capas.", "outputs/qwen_followup_v1/cpu/results.json"),
("Qwen: dropout de capas", "Probada", "37,59%; -4,26 pp frente a lineal ocho capas.", "outputs/qwen_followup_v1/cpu/results.json"),
("Qwen: cuello de botella supervisado", "Probada", "34,81%; -7,04 pp frente a lineal ocho capas.", "outputs/qwen_followup_v1/cpu/results.json"),
("Qwen: PCA separado por capa", "Probada", "PCA32:-7,41 pp frente a conjunto32; PCA128:-9,26 pp frente a conjunto128.", "outputs/qwen_followup_v1/cpu/results.json"),
("Qwen: RepE y direcciones contrastivas", "Probada", "RepE31,11% frente a dirección media31,48% y ocho capas41,85%; adaptación supervisada por prompt.", "outputs/qwen_followup_v1/cpu/results.json"),
("Qwen LoRA: pooling aprendido", "Probada", "38,70% frente a35,19%: +3,52 pp (19 aciertos); IC95[-0,56;7,59].", "outputs/qwen_followup_gpu_v1/attention_pool/results.json"),
("Qwen LoRA: CNN + atención", "Probada", "34,07%; -1,11 pp frente a base; log-loss peor.", "outputs/qwen_followup_gpu_v1/cnn_attention/results.json"),
("Qwen LoRA: R-Drop", "Probada", "36,30%; +1,11 pp, IC95[-1,48;3,70]; mejora log-loss frente a base.", "outputs/qwen_followup_gpu_v1/rdrop/results.json"),
("Perturbar palabras / frases", "Probada", "ModernBERT: permutar palabras+1,85 pp; frases+1,48 pp; omisión-1,11 pp; intervalos incluyen cero.", "outputs/priority_word_perturbations_v1/resumen.csv"),
("Embeddings distorsionados y estabilidad", "Probada", "Distortion +3,76 pp; stability +0,35 pp en protocolo propio anidado; fusión con Qwen +0,37 pp.", "reports/comparison_all_20261110/ideas_base_vs_variante.csv"),
("Más datos y Kimi ×2", "Probada histórica", "Más datos vs augmentation previo+0,37 pp; Kimi×2 vs mismos datos-3,15 pp. Kimi×2 retirado.", "reports/comparison_all_20261110/ideas_base_vs_variante.csv"),
("CNN + sintaxis / alcance de ajuste", "Manual pendiente", "Campañas separadas sin ejecutar completas: full, last4 y head-only; no inferir efecto de resultados de otras arquitecturas.", "reports/syntax_deep_execution_20261113.json"),
("Pooling + R-Drop, mezcla50/50", "Probada exploratoria", "40,00% (216/540); +1,30 pp y7 aciertos frente a pooling; IC95[-0,74;3,15].", "outputs/qwen_ensemble_complement_v1/results.json"),
("Pooling añadido a Qwen histórico80/20", "Probada exploratoria", "50,00%→50,19%: solo1 acierto más; IC95[-1,67;2,04]. No es Reliable completo.", "outputs/qwen_ensemble_complement_v1/results.json"),
("R-Drop añadido a Qwen histórico80/20", "Probada exploratoria", "50,00%→48,52%:8 aciertos menos; no promover esta mezcla.", "outputs/qwen_ensemble_complement_v1/results.json"),
("Boosting + pooling + R-Drop80/10/10", "Probada exploratoria", "37,59%→38,89%:7 aciertos más; intervalo toca cero.", "outputs/qwen_ensemble_complement_v1/results.json"),
("Umbrales por autor", "Probada exploratoria", "Ajustados solo en desarrollo con6 folds por prompt: pooling209→212; R-Drop196→204; mezcla50/50 sin cambios. IC incluyen cero.", "outputs/qwen_thresholds_v1/results.json"),
("Explicabilidad CAM / IG", "Aplazada", "CAM y gradiente×activación finitos; IG falló en4 casos. No es una mejora clasificatoria. Reparación aplazada por el usuario.", "reports/qwen_followup_interpretation_issue_20261115.json"),
]
for i, (idea, status, contribution, source) in enumerate(extras, 1):
    catalog.append(dict(id=f"E{i}", idea=idea, estado=status, aportacion=contribution, fuente=source))
catalog = pd.DataFrame(catalog)
catalog.to_csv(OUT / "catalogo_ideas.csv", index=False, encoding="utf-8-sig")

rows = []
def add(campaign, idea, control, base=None, value=None, delta=None, ci=None, scope="Reserva histórica540, exploratoria", source="", note=""):
    rows.append(dict(campana=campaign, idea=idea, control=control, base_pct=None if base is None else 100*base,
                     resultado_pct=None if value is None else 100*value, diferencia_pp=delta,
                     ic95_bajo_pp=None if ci is None else ci[0], ic95_alto_pp=None if ci is None else ci[1],
                     contexto=scope, nota=note, fuente=source))

legacy = pd.read_csv(ROOT / "reports/comparison_all_20261110/ideas_base_vs_variante.csv")
for _, r in legacy.iterrows():
    if str(r.familia).startswith("Convergencia:"):
        continue
    add(r.familia, r.idea, "Control propio de la fuente", r.base_ba, r.idea_ba, r.delta_ba_pp,
        [r.ci_low_pp, r.ci_high_pp], r.protocolo, r.fuente, str(r.nota))

# Compute matched seed means, rather than subtracting means with unequal seed sets.
source = "reports/comparison_all_20261110/convergencia_por_semilla.csv"
seed_table = pd.read_csv(ROOT / source)
for condition, group in seed_table.groupby("condition"):
    control = group[group.arm == "control"].set_index("seed")
    for arm, arms in group.groupby("arm"):
        paired = arms.set_index("seed").join(control[["balanced_accuracy"]], rsuffix="_base", how="inner")
        a, b = paired.balanced_accuracy_base.mean(), paired.balanced_accuracy.mean()
        add("Convergencia " + condition, arm, "control, mismas semillas", a, b, 100*(b-a),
            source=source, note=f"Media emparejada de {len(paired)} semillas; no confundir con ensemble. Cambios de host en algunos originales.")

for campaign, path in [("PCA ModernBERT", "outputs/pca_geometry_v1/results.json"), ("PCA Qwen", "outputs/pca_qwen_lora_v1/results.json")]:
    d = read(ROOT / path)
    for name, r in d["families"].items():
        value = r["holdout"]["balanced_accuracy"]
        comp = r["comparison"]
        add(campaign, name, r["control"], value-comp["delta_ba_pp"]/100, value, comp["delta_ba_pp"], comp["paired_prompt_ci95_pp"],
            source=path, note=f"Familia seleccionada por desarrollo; {r['stop_reason']}. Mezcla con Qwen: {100*r['ensemble']['accuracy']:.2f}%.")

path = "outputs/qwen_followup_v1/cpu/results.json"
for name, r in read(ROOT / path)["trials"].items():
    value = r["holdout"]["balanced_accuracy"]; comp = r["comparison"]
    add("Qwen capas y RepE", name, r["control"], value-comp["delta_ba_pp"]/100, value, comp["delta_ba_pp"], comp["paired_prompt_ci95_pp"], source=path)

path = "outputs/ideas_qwen_complement_v1/summary.csv"
for _, r in pd.read_csv(ROOT / path).iterrows():
    add("Seis ideas ModernBERT", r.idea, "CNN+atención+POS/sintaxis", r.BA-r.delta_individual_pp/100, r.BA, r.delta_individual_pp,
        source=path, note=f"Ensemble80/20: {100*r.ensemble:.2f}%; diferencia frente a Qwen solo:{r.delta_vs_qwen_pp:+.2f}pp.")

for arm in ["attention_pool", "cnn_attention", "rdrop"]:
    path = f"outputs/qwen_followup_gpu_v1/{arm}/results.json"; r = read(ROOT / path); c=r["comparison"]
    add("Qwen LoRA nuevo", arm, "LoRA limpio media", 190/540, r["holdout"]["balanced_accuracy"], c["delta_ba_pp"], c["paired_prompt_ci95_pp"], source=path, note="600 pasos, sin confirmar meseta; seleccionado540")

for campaign, path, basekey in [("Boosting cabezas", "outputs/neural_boosting_v1/results.json", "base"), ("Boosting LLM", "outputs/llm_boosting_v1/results.json", "base_qwen14")]:
    r=read(ROOT/path); a=r['holdout'][basekey]['balanced_accuracy']
    for name in ['boost_selected', 'independent_selected']:
        b=r['holdout'][name]['balanced_accuracy']
        c=r['comparisons'][name]
        ci=c.get('paired_prompt_ci95_pp', c.get('ci95_pp'))
        add(campaign,name,basekey,a,b,100*(b-a),ci,source=path)

path="outputs/qwen_ensemble_complement_v1/results.json";r=read(ROOT/path)
for c in r['comparisons']:
    a,b=r['metrics'][c['reference']]['balanced_accuracy'],r['metrics'][c['candidate']]['balanced_accuracy']
    add('Complementariedad Qwen',c['candidate'],c['reference'],a,b,c['delta_balanced_accuracy_pp'],
        [c['balanced_accuracy_pp_ci95_low'],c['balanced_accuracy_pp_ci95_high']],source=path,note='Pesos fijos; sin selección de ensemble por reserva')

path="outputs/qwen_thresholds_v1/results.json";r=read(ROOT/path)
for name,c in r['comparisons'].items():
    a,b=c['before']['balanced_accuracy'],c['after']['balanced_accuracy']
    add('Umbrales',name+' + umbrales',name,a,b,100*(b-a),[100*x for x in c['ci95']['balanced_accuracy']],source=path,
        note='Ajuste en desarrollo;6folds por prompt; checkpoint ya seleccionado con desarrollo')

detail = pd.DataFrame(rows).replace({np.inf: np.nan, -np.inf: np.nan})
detail.to_csv(OUT / "aportaciones_completas.csv", index=False, encoding="utf-8-sig")

architecture = """<h2>Arquitectura propuesta para discutir — todavía no entrenada</h2>
<p>Objetivo: maximizar balanced accuracy con cómputo de entrenamiento sin limitar por ahora.
La selección debe basarse en predicciones fuera de muestra por prompt. La reserva histórica
ya ha orientado muchas decisiones; volver a repartirla no convierte esos textos en evidencia nueva.</p>
<ol>
<li><b>Datos y validación:</b> corpus equilibrado por autor, seis áreas y longitudes; verificar versiones reales,
deduplicar y agrupar originales y derivados por prompt. Cinco folds exteriores por prompt con selección interior.
Cada predicción exterior debe proceder de un modelo que no haya entrenado ni elegido checkpoint con ese prompt.
Si se dispone de nuevos prompts independientes, mantenerlos como comprobación adicional de dominio.</li>
<li><b>Backbones diversos:</b> comenzar con las familias que ya podemos reproducir (Qwen14B, Qwen8B y Llama),
comparando modelos completos con los truncados actuales. Ampliar tamaño o familias mediante ablaciones OOF;
no asumir que más parámetros garantizan más señal de autoría. Comparar LoRA con ajuste más amplio.</li>
<li><b>Lecturas complementarias:</b> por backbone, media normalizada de varias capas con cabeza lineal,
pooling aprendido y una variante R-Drop. Primera combinación nueva: lectura multicapa + pooling,
con/sin R-Drop y controles separados. La suma de las mejoras individuales no está demostrada.</li>
<li><b>Entrenamiento por etapas:</b> comparar datos oficiales solos, mezcla y preajuste externo → oficiales.
Datos externos deben excluir ancestros de los prompts exteriores. Usar la misma receta dentro de cada fold.
Ampliar presupuesto hasta una parada por desarrollo comparable: los LoRA actuales alcanzaron 600 sin meseta.</li>
<li><b>Expertos de estilo:</b> TF-IDF de caracteres/palabras/forma, rasgos explícitos y distorsión;
considerar ModernBERT CNN/atención como rama complementaria, no incorporar la CNN Qwen por defecto.
Mantener solo componentes con contribución positiva en validación externa.</li>
<li><b>Fusión:</b> calibrar probabilidades y aprender una mezcla regularizada con predicciones OOF del
entrenamiento interior. Evaluar el ensamblador en folds exteriores intactos. Comparar mezcla convexa global
con una fusión por clases regularizada; los umbrales se eligen en el nivel interior, nunca en reserva/test.</li>
<li><b>Especialistas opcionales:</b> una segunda etapa para pares difíciles elegidos en datos interiores;
evaluar también errores hacia terceras clases. Añadir likelihood por autor o nuevos correctores solo si
mejoran el ensemble, no por su rendimiento aislado. Boosting LLM no ha superado claramente al promedio.</li>
<li><b>Inferencia:</b> promedio de folds/semillas seleccionados antes del test. No imponer distribución
uniforme de autores ni grupos de 18 por prompt sin pruebas. El cómputo de entrenamiento puede ampliarse,
pero la implementación final debe verificar los límites reales de la ejecución de Kaggle.</li>
</ol>
<p>Decisión recomendada ahora: evaluar primero multicapa + pooling + R-Drop con un protocolo OOF completo,
antes de ampliar un ensemble grande. Su combinación entrenada es una hipótesis; la mezcla de predicciones 50/50
ya aporta 216/540 frente a 209/540 del pooling solo, con intervalo de mejora que incluye cero.</p>
<p>Referencia de R-Drop: <a href="https://arxiv.org/abs/2106.14448">Liang et al., R-Drop (2021)</a>.
Esta arquitectura es una propuesta basada en nuestros resultados, no una reproducción de un paper único.</p>"""
heading = """<!doctype html><html lang="es"><meta charset="utf-8"><title>Ideas y aportaciones — Name That LLM</title>
<style>body{font:16px/1.5 system-ui;margin:32px;color:#182330;max-width:1800px}table{border-collapse:collapse;width:100%;font-size:14px}
th,td{border:1px solid #ccd5df;padding:9px;text-align:left;vertical-align:top}th{background:#eaf0f7;position:sticky;top:0}
tr:nth-child(even){background:#f7f9fc}h1,h2{color:#153e65}details{margin:20px 0}p{max-width:1100px}.scroll{overflow:auto;max-height:850px}</style>
<h1>Ideas, aportaciones y propuesta de clasificación</h1>
<p>Instantánea del 15 de noviembre de 2026. Las 36 secciones del inventario incluyen también metodología;
no son 36 ensayos independientes. Se añaden 20 líneas de trabajo posteriores. La tabla numérica conserva controles,
negativos y comparaciones repetidas entre campañas: sus filas tampoco son ensayos independientes.</p>
<p><b>Una diferencia solo se interpreta frente al control y protocolo de su fila.</b> No sumar mejoras de
arquitecturas distintas ni comparar OOF, medias de semillas, reserva histórica y leaderboard como si fueran iguales.
La incertidumbre es condicional a las semillas/modelos seleccionados y no corrige todas las comparaciones.</p>"""
body = heading + "<h2>Comparación de ensembles que acabamos de ejecutar</h2>"
body += pd.read_csv(ROOT / "outputs/qwen_ensemble_complement_v1/summary_all.csv").round(4).to_html(index=False)
body += "<h2>Umbrales ajustados solo en desarrollo</h2>" + pd.read_csv(ROOT / "outputs/qwen_thresholds_v1/summary_all.csv").round(4).to_html(index=False)
body += "<h2>Catálogo completo de ideas y estado</h2>" + catalog.to_html(index=False)
body += "<h2>Todas las comparaciones numéricas disponibles</h2><p>Los archivos de la columna fuente permiten recuperar el experimento exacto. IC vacío significa no importado/disponible, no ausencia de incertidumbre.</p><div class='scroll'>" + detail.round(4).to_html(index=False, na_rep="—") + "</div>"
body += architecture + "</html>"
(OUT / "ideas_y_arquitectura.html").write_text(body)
sources = sorted(set(str(p).split('#')[0] for p in detail.fuente.tolist() + catalog.fuente.tolist()))
manifest = dict(utc=datetime.now(timezone.utc).isoformat(),catalog_rows=len(catalog),numeric_comparisons=len(detail),
                not_independent_trials=True,source_hashes={p:sha(ROOT/p) for p in sources if (ROOT/p).is_file()},
                all_36_sections_included=True,architecture_status="proposal_not_launched",compute_preference="not a selection constraint for proposed training")
save(OUT / "manifest.json", manifest)
print(json.dumps({k:v for k,v in manifest.items() if k!='source_hashes'},ensure_ascii=False))
