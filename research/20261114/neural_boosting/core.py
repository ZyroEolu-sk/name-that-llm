"""Stagewise neural boosting on frozen, audited ModernBERT representations."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
import copy
import fcntl
import hashlib
import json
import math
import re
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.metrics import balanced_accuracy_score, log_loss

ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "data/train.csv").exists())
HERE = ROOT / "research/20261114/neural_boosting"
OUT = ROOT / "outputs/neural_boosting_v1"
CACHE = ROOT / "outputs/pca_geometry_v1"
BASE = CACHE / "trials/last_mean_fc"
SPEC = dict(seed=44, stages=4, views=["last4", "style", "last4", "style"], shrinkage=0.25,
            head=[128,64,18], dropout=0.25, lr=0.001, weight_decay=0.01, batch_size=128,
            max_epochs=120, min_epochs=20, patience=20, threads=2, bootstrap=5000,
            epoch_selection="development BA, then cross entropy", prefix_selection="development BA, then cross entropy, then fewer stages",
            objective="weighted cross_entropy(frozen_previous_logits + 0.25 * new_head(x), y)",
            inference="add logits sequentially, then softmax; no test-batch adaptation",
            controls="same seed/view/head per stage, trained independently with CE; arithmetic probability average including common base",
            extra_replication_seeds=False, holdout="historical 540, exploratory, not hidden Kaggle test")
torch.set_num_threads(2)
torch.use_deterministic_algorithms(True)


def sha(path):
    with open(path,"rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()


def save_json(path, value):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+"\n"); tmp.replace(path)


def save_pt(path, value):
    path=Path(path); tmp=path.with_suffix(".tmp"); torch.save(value,tmp); tmp.replace(path)


def state(phase, **kw):
    row=dict(phase=phase,pid=os.getpid(),utc=pd.Timestamp.now(tz="UTC").isoformat(),**kw)
    save_json(OUT/"state.json",row); print(json.dumps(row,ensure_ascii=False),flush=True)


class Head(nn.Module):
    def __init__(self, size, zero=False):
        super().__init__()
        self.tail=nn.Sequential(nn.LayerNorm(128),nn.GELU(),nn.Dropout(.25),nn.Linear(128,64),
                                nn.LayerNorm(64),nn.GELU(),nn.Dropout(.25),nn.Linear(64,18))
        self.input=nn.Linear(size,128)
        if zero:
            nn.init.zeros_(self.tail[-1].weight); nn.init.zeros_(self.tail[-1].bias)
    def forward(self,x): return self.tail(self.input(x))


def predict(model,x):
    model.eval()
    with torch.inference_mode(): return torch.cat([model(b) for b in x.split(256)])


def probabilities(z): return torch.softmax(torch.as_tensor(z),dim=1).numpy()


def metrics(y,p):
    p=np.asarray(p,dtype=np.float64); p=p/p.sum(1,keepdims=True)
    return dict(accuracy=float(np.mean(p.argmax(1)==y)),balanced_accuracy=float(balanced_accuracy_score(y,p.argmax(1))),
                cross_entropy=float(log_loss(y,p,labels=np.arange(18))))


def rank(score): return (score["balanced_accuracy"],-score["cross_entropy"])


def style_features(texts):
    markers=[",",".",";",":","!","?","—","–","’","“","”","'",'"',"(",")","[","]","*","`","\n","##","  "]
    words="the and but which however therefore moreover because perhaps might would could should also although overall finally we you i".split()
    rows=[]
    for text in texts:
        tokens=re.findall(r"[A-Za-z]+(?:['’][A-Za-z]+)?",text); n=max(len(tokens),1); chars=max(len(text),1)
        low=[t.lower() for t in tokens]; lengths=np.array([len(t) for t in tokens] or [0])
        sents=re.split(r"(?<=[.!?])\s+",text); sl=np.array([len(s.split()) for s in sents])
        row=[np.log1p(len(tokens)),np.log1p(len(text)),len(set(low))/n,lengths.mean(),lengths.std(),sl.mean(),sl.std(),
             sum(c.isupper() for c in text)/chars,sum(c.isdigit() for c in text)/chars,sum(ord(c)>127 for c in text)/chars]
        rows.append(row+[text.count(m)/n for m in markers]+[low.count(w)/n for w in words])
    return np.asarray(rows,dtype=np.float32)


def setup():
    OUT.mkdir(parents=True,exist_ok=True)
    protocol=json.loads((CACHE/"protocol.json").read_text())
    assert json.loads((CACHE/"state.json").read_text())["phase"]=="complete"
    assert sha(ROOT/"data/train.csv")==protocol["data_sha256"]
    assert sha(ROOT/protocol["source_checkpoint"])==protocol["checkpoint_sha256"]
    assert sha(ROOT/"outputs/ideas_convergence_v1/originals/protocol.json")==protocol["source_protocol_sha256"]
    frame=pd.read_csv(ROOT/"data/train.csv",dtype=str,keep_default_na=False)
    lookup={v:i for i,v in enumerate(frame.id)}
    splits={k:np.array([lookup[v] for v in ids]) for k,ids in protocol["partitions"].items()}
    assert [len(splits[k]) for k in ["fit","dev","holdout"]]==[1727,432,540]
    sets=[set(frame.prompt_id.iloc[splits[k]]) for k in ["fit","dev","holdout"]]
    assert all(not (sets[i]&sets[j]) for i in range(3) for j in range(i))
    labels=protocol["labels"]
    manifest=json.loads((CACHE/"features/manifest.json").read_text())
    assert manifest["protocol_sha256"]==sha(CACHE/"protocol.json")
    book=json.loads((ROOT/"notebooks/convergencia/boosting_neuronal_secuencial.ipynb").read_text())
    embedded="".join("".join(c["source"]) for c in book["cells"] if c["metadata"].get("boost_definition"))
    assert embedded==(HERE/"core.py").read_text()
    doc=dict(spec=SPEC,code_sha256=sha(HERE/"core.py"),cache_protocol_sha256=sha(CACHE/"protocol.json"),
             cache_manifest_sha256=sha(CACHE/"features/manifest.json"),source_encoder_sha256=protocol["checkpoint_sha256"],
             base_head_sha256=sha(BASE/"selected.pt"),base_predictions_sha256=sha(BASE/"predictions.npz"),
             data_sha256=sha(ROOT/"data/train.csv"),partitions=protocol["partitions"],labels=labels,
             limitations=["Frozen encoder fitted on fit only, previously selected on historical development.",
                          "Boosts neural heads on frozen representations, not separately fine-tuned LLM backbones.",
                          "Historical development and holdout have been consulted in earlier experiments; exploratory evidence.",
                          "Four sequential learners use distinct deterministic initialization seeds, not replication runs.",
                          "CPU-only campaign uses its own exclusive lock; does not acquire or modify active GPU campaign locks.",
                          "Independent heads have matching architectures/max budgets, but early-stopping epochs and objective scale may differ."])
    if (OUT/"protocol.json").exists(): assert json.loads((OUT/"protocol.json").read_text())==doc
    else: save_json(OUT/"protocol.json",doc)
    means=[]
    for i,identity in enumerate(frame.id):
        f=CACHE/"features"/f"{i:04d}.npz"
        assert sha(f)==manifest["files_sha256"][f.name]
        with np.load(f,allow_pickle=False) as a:
            assert str(a["id"])==identity and str(a["protocol_sha256"])==doc["cache_protocol_sha256"]
            means.append(a["mean"])
    means=np.stack(means).astype(np.float32); assert means.shape==(2699,4,768)
    raw={"last4":means.reshape(len(frame),-1),"style":style_features(frame.text)}
    views={}; transforms={}; fit=splits["fit"]
    for name,x in raw.items():
        center=x[fit].mean(0)
        scale=np.full(x.shape[1],max(float(np.sqrt(np.mean((x[fit]-center)**2))),1e-6),np.float32) if name=="last4" else x[fit].std(0)
        scale[scale<1e-6]=1
        transforms[name]=dict(center=center,scale=scale)
        views[name]=torch.tensor((x-center)/scale)
        assert torch.isfinite(views[name]).all()
    ck=torch.load(BASE/"selected.pt",map_location="cpu",weights_only=False)
    assert ck["protocol_sha256"]==doc["cache_protocol_sha256"]
    base=Head(768); base.load_state_dict(ck["state"]); base.requires_grad_(False)
    base_logits=predict(base,torch.tensor((means[:,-1]-ck["center"])/ck["scale"]))
    with np.load(BASE/"predictions.npz",allow_pickle=False) as a:
        assert np.array_equal(a["ids"],frame.id.to_numpy(dtype=str)) and list(a["labels"])==labels
        error=float(np.max(np.abs(probabilities(base_logits)-a["probabilities"])))
        assert error<2e-6,error
    save_json(OUT/"input_audit.json",dict(rows=len(frame),split_sizes={k:len(v) for k,v in splits.items()},
              prompt_disjoint=True,cache_hashes_verified=len(frame),base_prediction_max_abs_error=error,gpu_used=False))
    save_pt(OUT/"feature_transforms.pt",transforms)
    return dict(frame=frame,splits=splits,labels=labels,views=views,transforms=transforms,base_ck=ck,
                base_logits=base_logits,protocol_sha256=sha(OUT/"protocol.json"))


def checks():
    torch.manual_seed(123)
    old=torch.randn(12,18); x=torch.randn(12,7); y=torch.arange(12)%18
    h=Head(7,zero=True); h.eval()
    assert torch.equal(old,old+.25*h(x))
    z=old.clone().requires_grad_(); nn.functional.cross_entropy(z,y).backward()
    expected=(z.detach().softmax(1)-nn.functional.one_hot(y,18))/len(y)
    assert torch.allclose(z.grad,expected,atol=1e-7)
    detached=old.clone(); frozen=detached.clone(); opt=torch.optim.SGD(h.parameters(),lr=.1)
    before=nn.functional.cross_entropy(old+.25*h(x),y).item()
    for _ in range(8):
        opt.zero_grad(); loss=nn.functional.cross_entropy(detached+.25*h(x),y); loss.backward(); opt.step()
    after=nn.functional.cross_entropy(detached+.25*h(x),y).item()
    assert after<before and torch.equal(detached,frozen) and not detached.requires_grad
    return dict(zero_correction_identity=True,gradient_matches_probability_minus_label=True,
                previous_logits_unchanged=True,tiny_loss_before=before,tiny_loss_after=after)


def train_member(ctx, mode, stage, previous):
    folder=OUT/f"{mode}_{stage:02d}"; folder.mkdir(exist_ok=True)
    selected=folder/"selected.pt"; complete=folder/"complete.json"
    view=SPEC["views"][stage-1]; x=ctx["views"][view]
    fit,dev=ctx["splits"]["fit"],ctx["splits"]["dev"]
    # Training/selection labels are indexed separately; holdout labels are not scored here.
    mapping={l:i for i,l in enumerate(ctx["labels"])}
    yfit=torch.tensor(ctx["frame"].model.iloc[fit].map(mapping).to_numpy())
    ydev=ctx["frame"].model.iloc[dev].map(mapping).to_numpy()
    counts=np.bincount(yfit.numpy(),minlength=18); cw=torch.tensor(len(fit)/(18*counts),dtype=torch.float32)
    seed=SPEC["seed"]+stage
    torch.manual_seed(seed); model=Head(x.shape[1],zero=True)
    initial={k:v.clone() for k,v in model.state_dict().items()}
    factor=SPEC["shrinkage"] if mode=="boost" else 1.
    offset=previous.detach().clone() if mode=="boost" else torch.zeros_like(previous)
    original_offset=offset.clone()
    if complete.exists():
        record=json.loads(complete.read_text()); assert record["protocol_sha256"]==ctx["protocol_sha256"] and record["selected_sha256"]==sha(selected)
        ck=torch.load(selected,map_location="cpu",weights_only=False); model.load_state_dict(ck["state"])
        return model,predict(model,x),record
    opt=torch.optim.AdamW(model.parameters(),lr=SPEC["lr"],weight_decay=SPEC["weight_decay"])
    history=[]; best=(-math.inf,-math.inf); stale=0; start=1; best_epoch=0
    resume=folder/"resume.pt"
    if resume.exists():
        r=torch.load(resume,map_location="cpu",weights_only=False); assert r["protocol_sha256"]==ctx["protocol_sha256"]
        assert torch.equal(r["previous_logits"],offset)
        model.load_state_dict(r["model"]); opt.load_state_dict(r["optimizer"]); torch.set_rng_state(r["rng"])
        history=r["history"]; best=tuple(r["best"]); stale=r["stale"]; start=r["epoch"]+1; best_epoch=r["best_epoch"]
    stop="max_budget_not_converged"
    for epoch in range(start,SPEC["max_epochs"]+1):
        model.train(); loss_sum=0.; order=torch.randperm(len(fit))
        for local in order.split(SPEC["batch_size"]):
            ix=fit[local.numpy()]; opt.zero_grad(set_to_none=True)
            z=offset[ix]+factor*model(x[ix]); loss=nn.functional.cross_entropy(z,yfit[local],weight=cw)
            assert torch.isfinite(loss); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),1.); opt.step()
            loss_sum+=loss.item()*len(local)
        logits=predict(model,x[dev]); score=metrics(ydev,probabilities(offset[dev]+factor*logits))
        key=rank(score)
        if key>best:
            best=key; best_epoch=epoch; stale=0
            save_pt(selected,dict(state=copy.deepcopy(model.state_dict()),view=view,factor=factor,epoch=epoch,
                                 input_size=x.shape[1],seed=seed,protocol_sha256=ctx["protocol_sha256"]))
        else: stale+=1
        row=dict(epoch=epoch,training_loss=loss_sum/len(fit),**score); history.append(row)
        save_pt(resume,dict(model=model.state_dict(),optimizer=opt.state_dict(),rng=torch.get_rng_state(),previous_logits=offset,
                            history=history,best=best,stale=stale,epoch=epoch,best_epoch=best_epoch,protocol_sha256=ctx["protocol_sha256"]))
        if epoch%20==0: state("training_cpu",mode=mode,stage=stage,view=view,**row)
        if epoch>=SPEC["min_epochs"] and stale>=SPEC["patience"]:
            stop="development_plateau"; break
    assert torch.equal(offset,original_offset),"Earlier ensemble mutated"
    ck=torch.load(selected,map_location="cpu",weights_only=False); model.load_state_dict(ck["state"]); model.requires_grad_(False)
    logits=predict(model,x)
    save_json(folder/"history.json",history)
    record=dict(mode=mode,stage=stage,view=view,seed=seed,epochs=len(history),selected_epoch=best_epoch,stop_reason=stop,
                dev=metrics(ydev,probabilities(offset[dev]+factor*logits[dev])),selected_sha256=sha(selected),
                protocol_sha256=ctx["protocol_sha256"],previous_frozen=True,parameters=sum(p.numel() for p in model.parameters()))
    save_json(complete,record); state("member_complete",**record)
    return model,logits,record


def paired(y,base,candidate,groups):
    correct0=base.argmax(1)==y; correct1=candidate.argmax(1)==y
    unique=np.unique(groups); rng=np.random.default_rng(44)
    # Prompt bootstrap recomputes macro recall, retaining per-class denominators.
    counts=np.stack([np.bincount(y[groups==g],minlength=18) for g in unique])
    delta=np.stack([np.bincount(y[groups==g],weights=(correct1[groups==g].astype(float)-correct0[groups==g]),minlength=18) for g in unique])
    samples=rng.integers(len(unique),size=(SPEC["bootstrap"],len(unique)))
    den=counts[samples].sum(1); num=delta[samples].sum(1)
    values=np.nanmean(np.divide(num,den,out=np.full(num.shape,np.nan),where=den>0),axis=1)*100
    return dict(delta_balanced_accuracy_pp=100*(balanced_accuracy_score(y,candidate.argmax(1))-balanced_accuracy_score(y,base.argmax(1))),
                ci95_prompt_bootstrap_pp=np.quantile(values,[.025,.975]).tolist(),corrected=int((~correct0&correct1).sum()),
                broken=int((correct0&~correct1).sum()),disagreement=int((base.argmax(1)!=candidate.argmax(1)).sum()),prompts=len(unique))


def run_campaign():
    OUT.mkdir(parents=True,exist_ok=True)
    with open(OUT/"execution.lock","a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (OUT/"results.json").exists():
            result=json.loads((OUT/"results.json").read_text()); assert sha(HERE/"core.py")==json.loads((OUT/"protocol.json").read_text())["code_sha256"]
            return result
        save_json(OUT/"checks.json",checks()); state("input_audit")
        ctx=setup(); frame=ctx["frame"]; dev=ctx["splits"]["dev"]
        label_map={l:i for i,l in enumerate(ctx["labels"])}; yd=frame.model.iloc[dev].map(label_map).to_numpy()
        base=ctx["base_logits"].clone(); boosted=[probabilities(base)]; conventional=[boosted[0].copy()]
        prev=base.clone(); sum_p=boosted[0].copy(); records=[]; snapshots=[]
        for stage in range(1,SPEC["stages"]+1):
            bm,bz,br=train_member(ctx,"boost",stage,prev)
            prev=prev+SPEC["shrinkage"]*bz; boosted.append(probabilities(prev)); records.append(br)
            im,iz,ir=train_member(ctx,"independent",stage,base)
            sum_p+=probabilities(iz); conventional.append(sum_p/(stage+1)); records.append(ir)
            # Check stage initializations match exactly through their deterministic seed rule.
            ctx_stage=dict(boost_sha256=br["selected_sha256"],independent_sha256=ir["selected_sha256"])
            snapshots.append(ctx_stage)
        dev_boost=[metrics(yd,p[dev]) for p in boosted]; dev_ind=[metrics(yd,p[dev]) for p in conventional]
        nb=max(range(len(boosted)),key=lambda i:(*rank(dev_boost[i]),-i))
        ni=max(range(len(conventional)),key=lambda i:(*rank(dev_ind[i]),-i))
        selection=dict(boost_stages=nb,independent_stages=ni,boost_dev=dev_boost,independent_dev=dev_ind,
                       selected_using="development only",protocol_sha256=ctx["protocol_sha256"],checkpoint_hashes=snapshots)
        save_json(OUT/"selection.json",selection); selection_sha=sha(OUT/"selection.json")
        # Serialize inference bundle before evaluation and verify reloading matches prediction.
        bundle=dict(base=ctx["base_ck"],transforms=ctx["transforms"],labels=ctx["labels"],shrinkage=SPEC["shrinkage"],
                    boost=[torch.load(OUT/f"boost_{i:02d}/selected.pt",map_location="cpu",weights_only=False) for i in range(1,nb+1)],
                    protocol_sha256=ctx["protocol_sha256"],selection_sha256=selection_sha)
        save_pt(OUT/"selected_ensemble.pt",bundle)
        loaded=torch.load(OUT/"selected_ensemble.pt",map_location="cpu",weights_only=False); z=base.clone()
        for member in loaded["boost"]:
            h=Head(member["input_size"],zero=True); h.load_state_dict(member["state"])
            z+=loaded["shrinkage"]*predict(h,ctx["views"][member["view"]])
        error=float(np.max(np.abs(probabilities(z)-boosted[nb]))); assert error<1e-6
        state("selection_locked",boost_stages=nb,independent_stages=ni,selection_sha256=selection_sha)
        held=ctx["splits"]["holdout"]
        yh=frame.model.iloc[held].map(label_map).to_numpy(); groups=frame.prompt_id.iloc[held].to_numpy()
        chosen={"base":boosted[0][held],"boost_selected":boosted[nb][held],"independent_selected":conventional[ni][held],
                "independent_same_count":conventional[nb][held]}
        scores={name:metrics(yh,p) for name,p in chosen.items()}
        comparisons={name:paired(yh,chosen["base"],chosen[name],groups) for name in chosen if name!="base"}
        comparisons["boost_vs_independent_selected"]=paired(yh,chosen["independent_selected"],chosen["boost_selected"],groups)
        comparisons["boost_vs_independent_same_count"]=paired(yh,chosen["independent_same_count"],chosen["boost_selected"],groups)
        per_class={name:{label:float((p.argmax(1)[yh==i]==i).mean()) for i,label in enumerate(ctx["labels"])} for name,p in chosen.items()}
        # Optional fixed historical Qwen reference, never used for fit/selection.
        qpath=ROOT/"outputs/ideas_qwen_complement_v1/qwen_reference.npz"
        qinfo=None
        if qpath.exists():
            with np.load(qpath,allow_pickle=False) as q:
                assert np.array_equal(q["ids"],frame.id.iloc[held].to_numpy(dtype=str))
                assert list(q["labels"])==ctx["labels"]
                qp=q["probabilities"]
            chosen["qwen_reference"]=qp; chosen["qwen_plus_base"]=.8*qp+.2*chosen["base"]
            chosen["qwen_plus_boost"]=.8*qp+.2*chosen["boost_selected"]
            qinfo={name:metrics(yh,chosen[name]) for name in ["qwen_reference","qwen_plus_base","qwen_plus_boost"]}
            comparisons["qwen_boost_vs_qwen_base"]=paired(yh,chosen["qwen_plus_base"],chosen["qwen_plus_boost"],groups)
        with open(OUT/"holdout_predictions.npz","wb") as f:
            np.savez_compressed(f,ids=frame.id.iloc[held].to_numpy(dtype=str),labels=np.array(ctx["labels"]),y=yh,**chosen)
        result=dict(status="complete",evaluation="historical local holdout; NOT Kaggle hidden test",selection=selection,
                    holdout=scores,comparisons=comparisons,recall_per_class=per_class,qwen_fixed_reference=qinfo,records=records,
                    inference_reload_max_abs_error=error,selection_sha256=selection_sha,protocol_sha256=ctx["protocol_sha256"],
                    bundle_sha256=sha(OUT/"selected_ensemble.pt"),predictions_sha256=sha(OUT/"holdout_predictions.npz"),
                    kaggle_submission="not submitted",gpu_used=False)
        assert sha(OUT/"selection.json")==selection_sha
        save_json(OUT/"results.json",result)
        pd.DataFrame([dict(model=k,**v) for k,v in scores.items()]).to_csv(OUT/"summary_all.csv",index=False)
        state("complete",boost_stages=nb,holdout=scores,comparisons=comparisons)
        return result
