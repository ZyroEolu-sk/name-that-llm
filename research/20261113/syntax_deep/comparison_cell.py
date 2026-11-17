# Current syntax experiment: manual execution, deeper head, matched controls.
p='outputs/syntax_deep_v2/results.json'
if not (ROOT/p).exists():
 display(Markdown('**Sintaxis con cabeza profunda: lista para ejecución manual.** Cabeza 768→384→192→96→18; dropout 0,25. Los árboles ya están extraídos. El ensayo POS anterior se detuvo sin evaluar reserva.'))
else:
 x=read(p);protocol='Cabeza profunda; 540 originales; seed44; parada por desarrollo'
 for r in x['summary']:
  add('Sintaxis y cabeza profunda',r['arm'],r['balanced_accuracy'],p,protocol,r['accuracy'],'una semilla')
 for r in x['matched_comparisons']:
  contrast('Sintaxis y cabeza profunda',r['comparison'],r['control_balanced_accuracy'],r['variant_balanced_accuracy'],p,protocol,np.asarray(r['paired_prompt_95_interval_pp'])/100,r['control_accuracy'],r['variant_accuracy'],note='Controles con la misma cabeza; reserva histórica exploratoria')
 for r in x['historical_comparisons']:
  contrast('Cambio completo de receta y cabeza',r['comparison'],r['control_balanced_accuracy'],r['variant_balanced_accuracy'],p,'Cabezas distintas; efecto total de receta',np.asarray(r['paired_prompt_95_interval_pp'])/100,r['control_accuracy'],r['variant_accuracy'],note='No atribuir la diferencia solo a POS o sintaxis')
