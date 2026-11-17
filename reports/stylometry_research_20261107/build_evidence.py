from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parents[2];out=root/'reports/stylometry_research_20261107'
runs=[
('cnn','CNN / promedio','cnn_embeddings','20261107T145644557390Z','mean_balanced_accuracy','cnn_balanced_accuracy','Promedio de tokens','CNN',1,'holdout540'),
('style','Estilometría + TF-IDF','stylometry_tfidf','20261107T171128139203Z','tfidf_balanced_accuracy','hybrid_balanced_accuracy','TF-IDF','TF-IDF + estilo',1,'holdout540'),
('triplet','Tripletas / CE','siamese_hard_negatives','20261107T172601035327Z','mean_ce_balanced_accuracy','mean_triplet_balanced_accuracy','CE','CE + tripletas',3,'holdout540'),
('conv','CNN + Transformer','conv_transformer','20261107T175412242812Z','mean_cnn_balanced_accuracy','mean_cnn_transformer_balanced_accuracy','CNN alineada','CNN + Transformer',3,'holdout540'),
('memory','StyleDistance / RoBERTa','style_memory','20261107T203556921818Z','roberta_linear_oof_balanced_accuracy','style_linear_oof_balanced_accuracy','RoBERTa + lineal','StyleDistance + lineal',None,'nested2699'),
('subspace','Subespacio de prompt','prompt_subspace','20261107T204109691238Z','control_oof_balanced_accuracy','projected_oof_balanced_accuracy','RoBERTa + lineal','Proyección elegida',None,'nested2699')]
records=[]
for key,label,name,stamp,k0,k1,control,variant,seeds,protocol in runs:
 folder=root/'outputs'/name/stamp;p=folder/'comparison.json';d=json.loads(p.read_text())
 recall=pd.read_csv(folder/'per_class_recall.csv')
 r={'key':key,'label':label,'notebook':f'notebooks/{name}.ipynb','control':control,'variant':variant,'seeds':seeds,'protocol':protocol,
 'control_ba':d[k0],'variant_ba':d[k1],'delta':d[k1]-d[k0],'interval':d['paired_prompt_bootstrap_95_interval'],
 'comparison_path':str(p.relative_to(root)),'comparison_sha256':hashlib.sha256(p.read_bytes()).hexdigest(),
 'per_class_path':str((folder/'per_class_recall.csv').relative_to(root)),
 'improved_classes':int((recall.delta>1e-12).sum()),'worsened_classes':int((recall.delta< -1e-12).sum()),
 'best_class':recall.iloc[recall.delta.argmax()].to_dict(),'worst_class':recall.iloc[recall.delta.argmin()].to_dict()}
 r['notebook_sha256']=hashlib.sha256((root/r['notebook']).read_bytes()).hexdigest()
 records.append(r)
(out/'project_evidence.json').write_text(json.dumps({'date':'2026-11-07','scope':'Existing six idea experiments; no retraining; no new augmentation included.','comparisons':records},indent=2,ensure_ascii=False)+'\n')
fig,axes=plt.subplots(2,1,figsize=(10,6.9),sharex=True,gridspec_kw={'height_ratios':[4,2]},layout='constrained')
for ax,protocol,title in zip(axes,['holdout540','nested2699'],['Reserva histórica: 540 textos, selección en desarrollo','Cinco folds exteriores: 2.699 predicciones OOF, selección interior']):
 group=[r for r in records if r['protocol']==protocol]
 for i,r in enumerate(group):
  lo,hi=np.array(r['interval'])*100;delta=r['delta']*100
  ax.errorbar(delta,i,xerr=[[delta-lo],[hi-delta]],fmt='o',capsize=5,color='#174f74',linewidth=2,markersize=6)
  ax.text(1.025,i,f'{delta:+.2f} pp',transform=ax.get_yaxis_transform(),ha='left',va='center',fontsize=10,color='#172331',clip_on=False)
 ax.axvline(0,color='#7a8791',linestyle='--',linewidth=1)
 ax.set_yticks(range(len(group)),[r['label'] for r in group])
 ax.invert_yaxis();ax.set_title(title,loc='left',fontsize=11,pad=12)
 ax.grid(axis='x',alpha=.18);ax.spines[['top','right','left']].set_visible(False)
 ax.tick_params(axis='y',length=0,pad=12)
 ax.set_xlim(-8.7,7.2)
axes[-1].set_xlabel('Diferencia de balanced accuracy: variante − control (puntos porcentuales)')
fig.suptitle('Efectos pareados de nuestros seis experimentos',fontsize=15,x=.01,ha='left')
fig.savefig(out/'effects.svg',bbox_inches='tight')
fig.savefig(out/'effects.png',dpi=170,bbox_inches='tight')
plt.close(fig)
print('Evidence and figure saved:',len(records),'comparisons')
