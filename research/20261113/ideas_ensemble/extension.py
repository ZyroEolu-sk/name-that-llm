CAMPAIGN_ID = 'ideas_qwen_complement_v1'
CAMPAIGN = ROOT/'outputs'/CAMPAIGN_ID
CAMPAIGN.mkdir(parents=True, exist_ok=True)
IDEAS = ['control', 'attention_pool', 'layer_mix', 'syntax_groups', 'rdrop', 'dilated_cnn', 'label_dropout']
IDEA_NAMES = dict(control='CNN + atención + POS/sintaxis, cabeza profunda',
    attention_pool='Pooling aprendido', layer_mix='Mezcla de capas',
    syntax_groups='Grupos sintácticos explícitos', rdrop='R-Drop',
    dilated_cnn='CNN con dilatación', label_dropout='Dropout de etiquetas')
SPEC = dict(seed=44, order=IDEAS, qwen_member_weights=[.5,.5],
    qwen_weight=.8, candidate_weight=.2, temperatures='1, fixed without holdout tuning',
    layer_indices=[16,18,20,22], group_width=96, graph_rounds=2,
    group_residual_weight=.1, rdrop_lambda=1., label_dropout_probability=.2,
    cnn_dilations=[1,2,2,3], rdrop_compute='two forward passes per microbatch; equal optimizer-step policy',
    no_automatic_extra_seeds=True, repeat_threshold_ensemble_pp=1.)
PREVIOUS_SETUP = setup_hybrid_context
PREVIOUS_INPUTS = inputs_for


def load_qwen_reference(ctx):
    base = ROOT/'outputs/augmentation_v005_low/kaggle_results/ntl_augmentation_project/outputs/augmentation_v005_low/qwen14b_paired'
    ids = ctx['frame'].id.iloc[ctx['splits']['holdout']].to_numpy(dtype=str)
    probabilities, sources = [], []
    for arm in ['baseline','augmented']:
        path = base/arm/'validation_logits.npz'
        a = np.load(path, allow_pickle=False)
        assert len(set(a['ids'])) == len(ids) and set(a['ids']) == set(ids)
        assert set(a['labels']) == set(ctx['labels'])
        rows = {x:i for i,x in enumerate(a['ids'])}
        cols = {x:i for i,x in enumerate(a['labels'])}
        logits = a['logits'][[rows[x] for x in ids]][:, [cols[x] for x in ctx['labels']]].astype(np.float64)
        exp = np.exp(logits-logits.max(1,keepdims=True))
        probabilities.append(exp/exp.sum(1,keepdims=True))
        sources.append(dict(arm=arm, path=str(path.relative_to(ROOT)), sha256=sha_file(path)))
    result = np.mean(probabilities,axis=0)
    np.savez_compressed(CAMPAIGN/'qwen_reference.npz', probabilities=result, ids=ids,
        labels=np.asarray(ctx['labels']), targets=ctx['targets'][ctx['splits']['holdout']])
    ctx['qwen_reference'] = result
    return dict(members=sources,weights=[.5,.5],source_training='2159 official non-holdout rows; augmented member adds its historical frozen augmentation',
        scope='Reference ensemble of two Qwen3-14B 27-layer QLoRA variants, not the final Qwen ensemble',
        development_unavailable=True,weights_not_fitted_on_development_or_holdout=True)


def prepare_groups(ctx):
    """Unique constituency nodes and parent edges, without rerunning the parser."""
    rows_dir = ROOT/'outputs/syntax_labels_v1/features/rows'
    manifest=json.loads((rows_dir.parent/'manifest.json').read_text())
    inventory=manifest['identity']['inventory']
    ctx['group_vocab_size']=len(inventory)+1
    groups=[];digest=hashlib.sha256()
    for i, row in enumerate(ctx['frame'].itertuples()):
        path=rows_dir/f'{i:04d}.json';raw=path.read_bytes();digest.update(raw)
        record=json.loads(raw);assert record['id']==row.id
        assert record['identity_sha256']==manifest['identity_sha256']
        assignment=np.asarray(record['assignments']);nodes=[];offset=0
        for sentence in record['sentences']:
            # The parser saved constituents in preorder. Their nested intervals recover
            # the nearest parent, including unary nodes with identical intervals.
            # Use those records, not pretty-printed trees whose literal brackets in
            # leaves are ambiguous when read back as bracketed syntax.
            stack=[]
            for span in sentence['spans']:
                start,end=span['start'],span['end']
                assert 0<=start<end<=len(sentence['words'])
                while stack and not (stack[-1][0]<=start and end<=stack[-1][1]):stack.pop()
                parent=stack[-1][2] if stack else -1
                token_ix=np.flatnonzero((assignment>=offset+start)&(assignment<offset+end))
                current=parent
                if len(token_ix):
                    current=len(nodes)
                    nodes.append([int(token_ix[0]),int(token_ix[-1])+1,inventory.index(span['label'])+1,parent])
                stack.append((start,end,current))
            offset+=len(sentence['words'])
        assert nodes and all(0<=a<b<=384 and parent<j for j,(a,b,_,parent) in enumerate(nodes))
        groups.append(np.asarray(nodes,dtype=np.int64))
    ctx['groups_tree']=groups
    return dict(rows=len(groups),rows_sha256=digest.hexdigest(),max_nodes=max(map(len,groups)),
        parser='reuse frozen benepar cache',encoding='all visible constituency nodes, token spans and nearest included parent; no labels from authors',
        model='span mean then two bottom-up graph rounds; mean of sentence roots',group_vocabulary=inventory)


def setup_ideas_context():
    ctx=PREVIOUS_SETUP()
    qwen=load_qwen_reference(ctx)
    groups=prepare_groups(ctx)
    protocol=json.loads((CAMPAIGN/'hybrid_head/protocol.json').read_text())
    protocol.update(condition='ideas',arm_order=IDEAS,ideas=SPEC,ideas_sha256=IDEAS_EXTENSION_SHA256,
        qwen_reference=qwen,groups=groups,primary_comparison='Qwen + candidate vs Qwen + common control; fixed 0.8/0.2 blend',
        secondary_comparison='candidate vs common control, and Qwen + candidate vs Qwen reference',
        cnn_comparison=None,historical_comparison=None,reason='User authorized executing all six ideas and measuring ensemble contribution',
        limitations=['Historical holdout, one seed, exploratory; no multiplicity correction',
            'Qwen reference is not the final ensemble; no Qwen development predictions are available',
            'Architecture additions change capacity; no claim of isolated syntax causality',
            'R-Drop doubles forward/backward graph compute at matched optimizer-step policy'])
    path=CAMPAIGN/'ideas/protocol.json'
    if path.exists():assert json.loads(path.read_text())==protocol,'Protocol changed'
    else:save_json(path,protocol)
    ctx.update(condition='ideas',mode='syntax',protocol_sha256=sha_file(path))
    return ctx


def inputs_for(ctx,ix,device):
    batch=PREVIOUS_INPUTS(ctx,ix,device)
    rows=[ctx['groups_tree'][int(i)] for i in ix]
    n=max(map(len,rows));b=len(rows)
    starts=np.zeros((b,n),np.int64);ends=np.zeros((b,n),np.int64);labels=np.zeros((b,n),np.int64)
    valid=np.zeros((b,n),bool);roots=np.zeros((b,n),bool);adj=np.zeros((b,n,n),np.float32)
    for j,row in enumerate(rows):
        starts[j,:len(row)]=row[:,0];ends[j,:len(row)]=row[:,1];labels[j,:len(row)]=row[:,2]
        valid[j,:len(row)]=True;roots[j,:len(row)]=row[:,3]<0
        for k,parent in enumerate(row[:,3]):
            if parent>=0:adj[j,parent,k]=1
    adj/=np.maximum(adj.sum(-1,keepdims=True),1)
    batch.update(group_starts=torch.as_tensor(starts,device=device),group_ends=torch.as_tensor(ends,device=device),
        group_labels=torch.as_tensor(labels,device=device),group_valid=torch.as_tensor(valid,device=device),
        group_roots=torch.as_tensor(roots,device=device),group_children=torch.as_tensor(adj,device=device))
    return batch


class IdeasModel(HybridModel):
    def __init__(self,config,arm,base_path=None,basis=None,center=None):
        assert arm in IDEAS
        super().__init__(config,'syntax',base_path,basis,center)
        self.idea=arm
        if arm=='attention_pool':
            self.pool_score=nn.Sequential(nn.Linear(384,64),nn.Tanh(),nn.Linear(64,1,bias=False))
        elif arm=='layer_mix':
            self.layer_weights=nn.Parameter(torch.zeros(4))
        elif arm=='syntax_groups':
            self.group_project=nn.Linear(384,96)
            self.group_types=nn.Embedding(GROUP_VOCAB_SIZE,96,padding_idx=0)
            self.group_self=nn.ModuleList([nn.Linear(96,96) for _ in range(2)])
            self.group_child=nn.ModuleList([nn.Linear(96,96,bias=False) for _ in range(2)])
            self.group_norm=nn.ModuleList([nn.LayerNorm(96) for _ in range(2)])
            self.group_out=nn.Linear(96,384)

    def group_pool(self,x,starts,ends,labels,valid,roots,children):
        sums=F.pad(x.cumsum(1),(0,0,1,0))
        take=lambda ix:sums.gather(1,ix.unsqueeze(-1).expand(-1,-1,x.shape[-1]))
        mean=(take(ends)-take(starts))/(ends-starts).clamp_min(1).unsqueeze(-1)
        g=F.gelu(self.group_project(mean)+self.group_types(labels))*valid.unsqueeze(-1)
        for own,child,norm in zip(self.group_self,self.group_child,self.group_norm):
            messages=torch.bmm(children.to(g.dtype),g)
            g=F.gelu(norm(own(g)+child(messages)))*valid.unsqueeze(-1)
        pooled=(g*roots.unsqueeze(-1)).sum(1)/roots.sum(1,keepdim=True).clamp_min(1)
        return self.group_out(pooled)

    def convolutional_scores(self,x,mask):
        if self.idea!='dilated_cnn':return super().convolutional_scores(x,mask)
        # Same trainable filters and anchors as the control. Missing right context is zero,
        # with padding values explicitly removed so batch padding cannot become a feature.
        if x.shape[1]<5:
            padding=5-x.shape[1];x=F.pad(x,(0,0,0,padding));mask=F.pad(mask,(0,padding))
        x=x*mask.unsqueeze(-1);width=x.shape[1]-4
        valid=mask.unfold(1,5,1).all(-1)
        seq=[]
        for conv,dilation in zip(self.convs,SPEC['cnn_dilations']):
            extra=(conv.kernel_size[0]-1)*dilation
            value=F.conv1d(F.pad(x.transpose(1,2),(0,extra)),conv.weight,conv.bias,dilation=dilation)
            seq.append(F.gelu(value)[:,:,:width])
        seq=torch.cat(seq,1).transpose(1,2).masked_fill(~valid.unsqueeze(-1),0)
        seq=torch.cat([self.summary.expand(len(seq),-1,-1),seq],1)
        valid=torch.cat([torch.ones(len(seq),1,dtype=torch.bool,device=seq.device),valid],1)
        seq=self.cnn_norm(seq+.1*self.positions[:,:seq.shape[1]])
        seq=self.attention(seq,src_key_padding_mask=~valid)
        mean=(seq*valid.unsqueeze(-1)).sum(1)/valid.sum(1,keepdim=True)
        maximum=seq.masked_fill(~valid.unsqueeze(-1),-torch.inf).amax(1)
        return self.cnn_head(torch.cat([mean,maximum],-1))

    def forward(self,input_ids,attention_mask,numeric,pos_ids,syntax_ids,
                group_starts,group_ends,group_labels,group_valid,group_roots,group_children):
        lexical=self.backbone.get_input_embeddings()(input_ids)
        extra=self.pos_embeddings(pos_ids)+self.syntax_alpha*self.syntax_vector(syntax_ids)
        if self.idea=='label_dropout' and self.training:
            keep=(torch.rand((len(input_ids),1,1),device=lexical.device)>=SPEC['label_dropout_probability'])
            extra=extra*keep  # Modality removal, no inverted-dropout scaling.
        output=self.backbone(inputs_embeds=lexical+extra,attention_mask=attention_mask,
            output_hidden_states=self.idea=='layer_mix')
        h=output.last_hidden_state
        if self.idea=='layer_mix':
            weights=self.layer_weights.softmax(0)
            # HF exposes pre-final-norm states; use final_norm on each selected layer.
            h=sum(w*self.backbone.final_norm(output.hidden_states[i]) for w,i in zip(weights,SPEC['layer_indices']))
        x=self.project(h);mask=attention_mask.bool()
        pooled=(x*mask.unsqueeze(-1)).sum(1)/mask.sum(1,keepdim=True).clamp_min(1)
        if self.idea=='attention_pool':
            scores=self.pool_score(x).squeeze(-1).masked_fill(~mask,-torch.inf)
            pooled=(x*scores.softmax(1).unsqueeze(-1)).sum(1)
        elif self.idea=='syntax_groups':
            pooled=pooled+SPEC['group_residual_weight']*self.group_pool(x,group_starts,group_ends,
                group_labels,group_valid,group_roots,group_children)
        logits=self.classifier(pooled)+.25*self.convolutional_scores(x,mask)
        return logits,F.normalize(pooled,dim=-1),None


CommonModel=IdeasModel


def training_loss(model,batch,targets,weights):
    logits=model(**batch)[0]
    ce=F.cross_entropy(logits,targets,weight=weights,label_smoothing=COMMON['label_smoothing'])
    if model.idea!='rdrop':return ce
    second=model(**batch)[0]
    ce2=F.cross_entropy(second,targets,weight=weights,label_smoothing=COMMON['label_smoothing'])
    logp=F.log_softmax(logits.float(),-1);logq=F.log_softmax(second.float(),-1)
    sym=.5*(F.kl_div(logp,logq.exp(),reduction='batchmean')+F.kl_div(logq,logp.exp(),reduction='batchmean'))
    return .5*(ce+ce2)+SPEC['rdrop_lambda']*sym


def preflight_ideas(ctx):
    global GROUP_VOCAB_SIZE
    GROUP_VOCAB_SIZE=ctx['group_vocab_size']
    assert torch.cuda.is_available()
    torch.set_num_threads(2);device=torch.device('cuda:0')
    # Use a real, full-sized batch of the longest training examples for the memory check.
    ix=np.asarray(sorted(ctx['splits']['fit'],key=lambda i:len(ctx['tokens']['input_ids'][int(i)]),reverse=True)[:8])
    batch=inputs_for(ctx,ix,device);target=torch.as_tensor(ctx['targets'][ix],device=device)
    hashes={};audits={};reference=None
    for arm in IDEAS:
        seed_all(44);model=IdeasModel(copy.deepcopy(ctx['config']),arm,ctx['base']).to(device).eval()
        hashes[arm]=initial_hash(model)
        with torch.no_grad(),precision_context(device):
            base=model(**batch)[0]
            padded=dict(batch)
            for key in ['input_ids','attention_mask','pos_ids']:
                padded[key]=F.pad(batch[key],(0,8),value=ctx['tokenizer'].pad_token_id if key=='input_ids' else 0)
            padded['syntax_ids']=F.pad(batch['syntax_ids'],(0,0,0,8))
            assert torch.allclose(base,model(**padded)[0],atol=.025,rtol=.015),(arm,'padding')
            if arm=='control':reference=base.float().clone()
            if arm in ['rdrop','label_dropout']:assert torch.equal(base.float(),reference)
        model.train();model.backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
        torch.cuda.reset_peak_memory_stats()
        optimizer=torch.optim.AdamW(model.parameters(),lr=1e-5)
        with precision_context(device):loss=training_loss(model,batch,target,torch.ones(18,device=device))
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()),arm
        nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);optimizer.step()
        audits[arm]=dict(loss=float(loss.detach()),parameters=sum(p.numel() for p in model.parameters()),
            peak_allocated_bytes=torch.cuda.max_memory_allocated(),batch_size=8)
        print('PREFLIGHT',arm,audits[arm],flush=True)
        del model,optimizer,loss,base,padded;gc.collect();torch.cuda.empty_cache()
    assert len(set(hashes.values()))==1
    save_json(CAMPAIGN/'preflight.json',dict(status='passed',initial_shared=hashes,audits=audits,
        discarded_smoke_updates=True,optimizer_state_memory_checked=True,padding=True))


def paired_delta(ctx,variant,control):
    y=ctx['targets'][ctx['splits']['holdout']]
    groups=ctx['frame'].prompt_id.iloc[ctx['splits']['holdout']].to_numpy()
    good_v=variant.argmax(1)==y;good_c=control.argmax(1)==y
    differences=np.asarray([(good_v[groups==g].astype(float)-good_c[groups==g]).mean() for g in sorted(set(groups))])
    rng=np.random.RandomState(20261113)
    boot=differences[rng.randint(len(differences),size=(5000,len(differences)))].mean(1)*100
    return dict(delta_pp=100*float(good_v.mean()-good_c.mean()),ci95_pp=np.quantile(boot,[.025,.975]).tolist(),
        corrected=int((good_v&~good_c).sum()),introduced=int((~good_v&good_c).sum()))


def refresh_ideas_results(ctx):
    ids=ctx['frame'].id.iloc[ctx['splits']['holdout']].to_numpy(dtype=str)
    y=ctx['targets'][ctx['splits']['holdout']];qwen=ctx['qwen_reference']
    scores={};completes={}
    for arm in IDEAS:
        folder=CAMPAIGN/'ideas'/f'{arm}_seed44'
        if not (folder/'complete.json').exists():continue
        complete=json.loads((folder/'complete.json').read_text())
        assert complete['protocol_sha256']==ctx['protocol_sha256']
        assert sha_file(folder/'heldout.npz')==complete['heldout_sha256']
        a=np.load(folder/'heldout.npz',allow_pickle=False)
        assert np.array_equal(a['ids'],ids) and np.array_equal(a['targets'],y) and a['labels'].tolist()==ctx['labels']
        scores[arm]=a['probabilities'];completes[arm]=complete
    summary=[]
    for arm,p in scores.items():
        blended=.8*qwen+.2*p
        row=dict(arm=arm,idea=IDEA_NAMES[arm],accuracy=float((p.argmax(1)==y).mean()),
            balanced_accuracy=float(balanced_accuracy_score(y,p.argmax(1))),
            ensemble_accuracy=float((blended.argmax(1)==y).mean()),
            ensemble_balanced_accuracy=float(balanced_accuracy_score(y,blended.argmax(1))),
            ensemble_vs_qwen=paired_delta(ctx,blended,qwen),stop_reason=completes[arm]['stop_reason'])
        if 'control' in scores:
            row['individual_vs_control']=paired_delta(ctx,p,scores['control'])
            row['ensemble_vs_control']=paired_delta(ctx,blended,.8*qwen+.2*scores['control'])
            row['next_seed_eligible']=arm!='control' and row['ensemble_vs_control']['delta_pp']>=1 and all(
                completes[a]['stop_reason']=='development_plateau' for a in [arm,'control'])
        summary.append(row)
        np.savez_compressed(CAMPAIGN/f'ensemble_{arm}.npz',probabilities=blended,ids=ids,targets=y,labels=np.asarray(ctx['labels']))
    report=dict(status='complete' if len(summary)==len(IDEAS) else 'partial',summary=summary,
        qwen_reference_accuracy=float((qwen.argmax(1)==y).mean()),spec=SPEC,
        scope='Two historical Qwen14B variants; fixed weights, no holdout fitting; not final ensemble or leaderboard',
        updated_utc=dt.datetime.now(dt.timezone.utc).isoformat())
    save_json(CAMPAIGN/'results.json',report)
    flat=[]
    for row in summary:
        flat.append(dict(idea=row['idea'],accuracy=row['accuracy'],BA=row['balanced_accuracy'],ensemble=row['ensemble_accuracy'],
            delta_individual_pp=row.get('individual_vs_control',{}).get('delta_pp'),
            delta_ensemble_pp=row.get('ensemble_vs_control',{}).get('delta_pp'),
            delta_vs_qwen_pp=row['ensemble_vs_qwen']['delta_pp'],stop_reason=row['stop_reason']))
    pd.DataFrame(flat).to_csv(CAMPAIGN/'summary.csv',index=False)
    print('RESULTS',json.dumps(report,ensure_ascii=False),flush=True)
    return report


def run_ideas(ctx):
    global GROUP_VOCAB_SIZE
    GROUP_VOCAB_SIZE=ctx['group_vocab_size']
    for arm in IDEAS:
        print('START',arm,IDEA_NAMES[arm],flush=True)
        train_to_plateau(ctx,arm,44)
        refresh_ideas_results(ctx)
    save_json(CAMPAIGN/'state.json',dict(status='complete',updated_utc=dt.datetime.now(dt.timezone.utc).isoformat()))
