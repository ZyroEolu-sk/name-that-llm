# Hierarchical syntax: pending runs are not results.
syntax_status=[]
for arm,label in [('syntax','Texto + POS + sintaxis jerárquica'),('syntax_shuffled','Texto + POS + sintaxis desordenada')]:
 p=f'outputs/syntax_labels_v1/syntax_labels/{arm}_seed44/comparison_vs_pos.json'
 if not (ROOT/p).exists():
  syntax_status.append(dict(variante=label,estado='Pendiente de resultado final'));continue
 x=read(p);protocol='540 originales; seed44; parada por desarrollo; control texto + POS'
 add('Sintaxis jerárquica',label+' — control POS',x['control_balanced_accuracy'],p,protocol,x['control_accuracy'],'una semilla')
 add('Sintaxis jerárquica',label,x['variant_balanced_accuracy'],p,protocol,x['variant_accuracy'],'una semilla')
 contrast('Sintaxis jerárquica',label,x['control_balanced_accuracy'],x['variant_balanced_accuracy'],p,protocol,np.asarray(x['paired_prompt_95_interval_pp'])/100,x['control_accuracy'],x['variant_accuracy'],note='Cuatro niveles; etiquetas y límites; reserva histórica exploratoria')
 syntax_status.append(dict(variante=label,estado='Completo: '+x['variant_stop_reason']))
display(pd.DataFrame(syntax_status))
