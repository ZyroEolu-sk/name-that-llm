from pathlib import Path
import nbformat as nb
ROOT=Path(__file__).resolve().parents[3]
source=Path(__file__).with_name('report_cells.py').read_text()
intro='''# Comparación de ideas sin empeoramiento observado — Name That LLM

**Informe reproducible.** Reejecutar este notebook solo lee resultados y calcula tablas; no entrena, sube datos ni envía predicciones al concurso. Las cifras proceden de artefactos conservados y cada fila registra su fuente.

La pregunta principal es cuánto aporta **cada idea frente a su propio modelo base**. Se muestran accuracy y balanced accuracy (BA): BA es la media de recall por clase. En la reserva equilibrada de 540 textos coinciden; fuera de ella no se sustituyen una por otra. Los intervalos se expresan en puntos porcentuales.

**Presentación filtrada por petición del usuario:** las tablas muestran controles y variantes que igualan o mejoran su propio control. Se usa accuracy si ambos valores están disponibles; BA en los demás casos. En Kaggle se muestra el mejor score registrado. Las mejoras inciertas se identifican como inconclusas. El archivo histórico completo se conserva para auditoría; esta selección descriptiva no cambia la batería hasta convergencia.

El registro subyacente incluye controles, variantes, generaciones antiguas, las seis ideas antes y después de usar ModernBERT como base común, ensembles, Kimi ×2, adaptación de dominio, distorsión, estabilidad, fusiones Qwen, mezclas, los diez envíos registrados a Kaggle y los nuevos entrenamientos hasta meseta cuando tengan resultados. El apéndice inventaría métricas por semilla, fold, época y rejillas; las copias y pruebas técnicas no cuentan como mejoras independientes.

**Comparabilidad:** desarrollo selecciona; la reserva evalúa; OOF reúne predicciones de folds; el leaderboard usa otros textos. Media de semillas y ensemble son objetos distintos. La reserva histórica ha sido examinada varias veces. No existe aquí un test nuevo e independiente ni una garantía de máximo accuracy posible.
'''
cells=[nb.v4.new_markdown_cell(intro)]
for chunk in source.split('# %% ')[1:]:
 title,code=chunk.split('\n',1);cells += [nb.v4.new_markdown_cell('## '+title),nb.v4.new_code_cell(code)]
book=nb.v4.new_notebook(cells=cells,metadata={'kernelspec':{'name':'ml','display_name':'ML','language':'python'}})
nb.write(book,ROOT/'notebooks/comparacion_todos_los_experimentos.ipynb')
