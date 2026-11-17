# New independent POS pilot: pending is never treated as a measured result.
pos_family='Etiquetas POS: ModernBERT'
pos_protocol='540 originales; semilla 44; parada por desarrollo; control local histórico verificado'
pos_control='outputs/ideas_convergence_v1/originals/control_seed44/complete.json'
pos_base=read(pos_control)
add(pos_family,'Texto original — control',pos_base['balanced_accuracy'],pos_control,pos_protocol,pos_base['accuracy'],'una semilla')
pos_status=[]
for arm,label in [('text_pos','Texto + embeddings POS sumados'),('pos_only','Embeddings POS sin léxico de las palabras')]:
 p=f'outputs/pos_labels_v1/pos_labels/{arm}_seed44/comparison.json'
 if not (ROOT/p).exists():
  pos_status.append(dict(variante=label,estado='Pendiente de resultado final'))
  continue
 x=read(p)
 add(pos_family,label,x['variant_balanced_accuracy'],p,pos_protocol,x['variant_accuracy'],'una semilla',note='Exploratorio; POS solo conserva segmentación y tokens no etiquetados')
 contrast(pos_family,label,x['control_balanced_accuracy'],x['variant_balanced_accuracy'],p,pos_protocol,
          np.asarray(x['paired_prompt_95_interval_pp'])/100,x['control_accuracy'],x['variant_accuracy'],
          note='POS predicho por NLTK, sumado a embeddings; parámetros adicionales; IC por prompts; no confirmación independiente')
 pos_status.append(dict(variante=label,estado='Completo: '+x['stop_reason']))
display(Markdown('Control textual reutilizado: **'+format(pos_base['accuracy'],'.2%')+'**. Las variantes sin resultado final no se suman a los ensayos completos.'))
display(pd.DataFrame(pos_status))
