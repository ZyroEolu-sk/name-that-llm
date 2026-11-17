"""Independent metric/integrity checks and portable scientific result artifacts."""
import datetime as dt
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from prepare import ROOT, OUT, OLD, BASE, sha, save


def main():
    result = json.loads((OUT/'results.json').read_text())
    protocol = json.loads((OUT/'protocol.json').read_text())
    snapshot = json.loads((OUT/'snapshot_manifest.json').read_text())
    assert result['status'] == 'complete'
    assert result['protocol_sha256'] == sha(OUT/'protocol.json')
    assert protocol['training_core_sha256'] == sha(Path(__file__).with_name('core.py'))
    assert protocol['runner_sha256'] == sha(Path(__file__).with_name('run.py'))
    assert protocol['preparation_sha256'] == sha(Path(__file__).with_name('prepare.py'))
    assert protocol['original_train_sha256'] == sha(ROOT/'data/train.csv')
    assert protocol['previous_protocol_sha256'] == sha(OLD/'protocol.json')
    assert protocol['base_protocol_sha256'] == sha(BASE/'protocol.json')
    assert snapshot['accepted_sha256'] == sha(OUT/'accepted_augmentation.csv')
    for batch,files in snapshot['sources'].items():
        for name,digest in files.items(): assert sha(OUT/'sources'/batch/name) == digest
    labels=protocol['labels'];kimi=labels.index('kimi-k3')
    original=pd.read_csv(ROOT/'data/train.csv',dtype=str).set_index('id',drop=False)
    truth=original.loc[protocol['partitions']['holdout']]
    y=truth.model.map(dict(zip(labels,range(18)))).to_numpy()
    portable=dict(ids=truth.id.to_numpy(dtype=str),groups=truth.prompt_id.to_numpy(dtype=str),
                  labels=np.array(labels),targets=y)
    matrices={};metric_checks=[]
    for name,score in result['scores'].items():
        arr=np.load(OUT/f'{name}_ensemble.npz',allow_pickle=False)
        assert arr['ids'].tolist()==truth.id.tolist()
        assert arr['labels'].tolist()==labels and np.array_equal(arr['targets'],y)
        p=arr['probabilities'];assert np.isfinite(p).all() and np.allclose(p.sum(1),1,atol=1e-5)
        if name in {'original_only','previous_augmentation'}:
            tag='sin_augmentation' if name=='original_only' else 'con_augmentation'
            old=np.load(OLD/f'ensemble_{tag}_predictions.npz',allow_pickle=False)
            assert np.allclose(p,old['weighted_by_dev_ba'],atol=1e-6)
            assert np.array_equal(p.argmax(-1),old['weighted_by_dev_ba'].argmax(-1))
        matrix=confusion_matrix(y,p.argmax(-1),labels=np.arange(18));matrices[name]=matrix.tolist()
        recall=np.diag(matrix)/matrix.sum(1)
        assert np.isclose(recall.mean(),score['balanced_accuracy'])
        assert np.isclose(recall[kimi],score['kimi_recall'])
        assert int(matrix[kimi,kimi])==score['kimi_correct']
        assert int(matrix[:,kimi].sum()-matrix[kimi,kimi])==score['kimi_false_positives']
        assert np.isclose(matrix[kimi,kimi]/max(1,matrix[:,kimi].sum()),score['kimi_precision'])
        portable[name]=p;portable[name+'_by_seed']=arr['by_seed']
        metric_checks.append(name)
    np.savez_compressed(OUT/'ensemble_predictions_portable.npz',**portable)
    display_names={'original_only':'Solo originales','previous_augmentation':'Augmentation anterior',
                   'more_data':'Más datos','more_data_kimi2':'Más datos + Kimi ×2'}
    pd.DataFrame([{'Configuración':display_names[name],'BA del ensemble (%)':round(100*s['balanced_accuracy'],2),
                   'Recall de Kimi (%)':round(100*s['kimi_recall'],2),
                   'Precisión de Kimi (%)':round(100*s['kimi_precision'],2),
                   'Kimi acertados de 30':s['kimi_correct'],'Falsos positivos de Kimi':s['kimi_false_positives']}
                  for name,s in result['scores'].items()]).to_csv(OUT/'resumen.csv',index=False)
    check=np.load(OUT/'ensemble_predictions_portable.npz',allow_pickle=False)
    assert all(check[k].dtype.kind != 'O' for k in check.files)
    save(OUT/'confusion_matrices.json',dict(labels=labels,rows='true label',columns='predicted label',matrices=matrices))
    audits=[]
    for folder in sorted(OUT.glob('*/*_seed*')):
        if not (folder/'complete.json').exists(): continue
        record=json.loads((folder/'complete.json').read_text())
        audit=json.loads((folder/'gradient_audit.json').read_text())
        assert record['protocol_sha256']==sha(OUT/'protocol.json')
        assert record['checkpoint_sha256']==sha(folder/'selected.pt')
        assert record['heldout_sha256']==sha(folder/'heldout.npz')
        assert audit['frozen_parameters']==0 and not audit['missing_gradients']
        assert all(v>0 for v in audit['backbone_parameter_max_changes'].values())
        previous=json.loads((OLD/folder.name/'gradient_audit.json').read_text())
        assert previous['initial_shared_sha256']==audit['initial_shared_sha256']
        audits.append(str(folder.relative_to(OUT)))
    assert len(audits)==42
    for file in (OUT/'sampling').glob('*.json'):
        row=json.loads(file.read_text());prior=json.loads((OLD/'sampling'/file.name).read_text())
        assert row['class_order_and_counts_preserved'] and row['original_evaluation_rows_used_in_training']==0
        assert row['optimizer_steps']==prior['optimizer_steps']
    comparisons=result['comparisons']
    keys=['more_data_minus_previous_augmentation','more_data_kimi2_minus_more_data',
          'more_data_kimi2_minus_previous_augmentation']
    titles=['Más datos − augmentation anterior','Kimi ×2 − mismos datos, peso habitual',
            'Más datos + Kimi ×2 − augmentation anterior']
    fig,ax=plt.subplots(figsize=(10,3.4),layout='constrained')
    for i,key in enumerate(keys):
        r=comparisons[key];delta=100*r['delta_ba'];lo,hi=np.array(r['paired_prompt_ci95'])*100
        color='#15803d' if lo>0 else '#b91c1c' if hi<0 else '#64748b'
        ax.plot([lo,hi],[i,i],color=color,lw=3);ax.scatter(delta,i,color=color,s=50,zorder=3)
        ax.annotate(f'{delta:+.2f} pp  [{lo:+.2f}, {hi:+.2f}]',(delta,i),xytext=(0,12),
                    textcoords='offset points',ha='center',fontsize=9)
    ax.axvline(0,color='black',ls='--',lw=1);ax.set_yticks(range(3),titles);ax.invert_yaxis()
    ax.set_xlabel('Cambio en balanced accuracy del ensemble (puntos porcentuales)')
    ax.set_title('Intervalos del 95 %: bootstrap pareado de 30 prompts completos')
    ax.margins(y=.35,x=.25)
    fig.savefig(OUT/'paired_differences.png',dpi=170);fig.savefig(OUT/'paired_differences.pdf');plt.close(fig)
    audit=dict(status='passed',checked_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
        completed_fits=42,conditions_checked=metric_checks,official_holdout_rows=len(truth),
        official_holdout_prompts=int(truth.prompt_id.nunique()),original_train_and_historical_protocols_unchanged=True,
        frozen_source_snapshots_verified=True,all_initializations_match_historical_controls=True,
        historical_ensemble_predictions_reproduced=True,
        all_backbones_trainable_and_updated=True,optimizer_step_budgets_unchanged=True,
        result_sha256=sha(OUT/'results.json'),portable_predictions_sha256=sha(OUT/'ensemble_predictions_portable.npz'))
    save(OUT/'verification.json',audit)
    record=json.loads((ROOT/'reports/augmentation_kimi_execution_20261109.json').read_text())
    record.update(status='complete',updated_utc=audit['checked_utc'],completed_training_runs=42,
        results=str((OUT/'results.json').relative_to(ROOT)),verification=str((OUT/'verification.json').relative_to(ROOT)))
    save(ROOT/'reports/augmentation_kimi_execution_20261109.json',record)
    print(json.dumps(audit,indent=2))


if __name__=='__main__':main()
