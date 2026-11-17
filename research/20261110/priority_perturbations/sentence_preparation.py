"""Sentence permutation: own immutable snapshot, same selected fit IDs as word trials."""
PERTURBATIONS = ['sentence_permutation']
DATA_SNAPSHOT = ROOT/'data/experiments/sentence_perturbations_v001'
SENTENCE_SPEC = dict(seed=44, fit_fraction=.5,
    boundaries='terminal .!? followed by whitespace and uppercase, digit or opening quote; common abbreviations and initials excluded',
    separator='heuristic deterministic splitter, not a validated linguistic parser',
    operation='shuffle complete sentence spans, preserve internal text and original separator slots',
    fewer_than_two_sentences='unchanged', static_snapshot=True)


def sentence_spans(text):
    spans = []
    separators = []
    start = 0
    pattern = r'''[.!?]["”’')\]]*(\s+)(?=[A-ZÁÉÍÓÚÜÑ0-9"“(])'''
    abbreviations = {'mr','mrs','ms','dr','prof','sr','jr','st','vs','etc','e.g','i.e','fig','eq','no'}
    for match in re.finditer(pattern, text):
        boundary = match.start(1)
        preceding = text[:match.start()+1]
        token = re.search(r'([A-Za-z.]+)\.$', preceding)
        if token and (token.group(1).lower() in abbreviations or len(token.group(1)) == 1):
            continue
        spans.append(text[start:boundary])
        separators.append(match.group(1))
        start = match.end(1)
    spans.append(text[start:])
    assert ''.join(s + (separators[i] if i < len(separators) else '') for i,s in enumerate(spans)) == text
    return spans, separators


def permute_sentences(text, source_id):
    spans, separators = sentence_spans(text)
    if len(spans) < 2:
        return text, 0, len(spans)
    seed = int(hashlib.sha256(f'44|{source_id}|sentences'.encode()).hexdigest()[:8],16)
    order = np.random.RandomState(seed).permutation(len(spans))
    if np.array_equal(order, np.arange(len(spans))):
        order = np.roll(order,1)
    moved = [spans[int(i)] for i in order]
    assert Counter(moved) == Counter(spans)
    result = ''.join(s + (separators[i] if i < len(separators) else '') for i,s in enumerate(moved))
    assert Counter(result) == Counter(text)
    return result, int((order != np.arange(len(spans))).sum()), len(spans)


def prepare_snapshot():
    data = pd.read_csv(ROOT/'data/train.csv',dtype=str,keep_default_na=False)
    word_manifest = json.loads((ROOT/'data/experiments/word_perturbations_v001/manifest.json').read_text())
    assert sha_file(ROOT/'data/train.csv') == word_manifest['source_sha256']
    reference = word_manifest['partitions']
    selected = set(word_manifest['selected_ids'])
    fit = data.set_index('id',drop=False).loc[reference['fit']].reset_index(drop=True)
    assert selected <= set(fit.id)
    assert not set(fit.id) & set(reference['dev'] + reference['holdout'])
    DATA_SNAPSHOT.mkdir(parents=True, exist_ok=True)
    manifest_path = DATA_SNAPSHOT/'manifest.json'
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        assert manifest['spec'] == SENTENCE_SPEC and manifest['selected_ids'] == sorted(selected)
        assert manifest['source_sha256'] == word_manifest['source_sha256']
        for name,sha in manifest['files_sha256'].items():
            assert sha_file(DATA_SNAPSHOT/name) == sha
        return manifest
    altered = fit.copy()
    altered['source_id'] = altered.id
    altered['transformation'] = np.where(altered.id.isin(selected),'sentence_permutation','unchanged')
    altered['moved_sentence_positions'] = 0
    altered['sentence_count'] = 0
    examples = []
    for i in altered.index[altered.id.isin(selected)]:
        before = altered.at[i,'text']
        changed,n,count = permute_sentences(before,altered.at[i,'id'])
        altered.at[i,'text'] = changed
        altered.at[i,'moved_sentence_positions'] = n
        altered.at[i,'sentence_count'] = count
        if len(examples)<5 and n:
            examples.append(dict(id=altered.at[i,'id'],before=before,after=changed,sentences=count))
    assert altered[['id','prompt_id','model']].equals(fit[['id','prompt_id','model']])
    unchanged = ~altered.id.isin(selected)
    assert altered.loc[unchanged,'text'].equals(fit.loc[unchanged,'text'])
    filename = 'sentence_permutation.parquet'
    altered.to_parquet(DATA_SNAPSHOT/filename,index=False)
    save_json(DATA_SNAPSHOT/'examples.json',examples)
    counts = dict(rows=len(fit),selected_rows=len(selected),actually_changed_rows=int((altered.text!=fit.text).sum()),
                  selected_rows_with_fewer_than_two_sentences=int((altered.loc[~unchanged,'sentence_count']<2).sum()),
                  moved_sentence_positions=int(altered.moved_sentence_positions.sum()))
    manifest = dict(spec=SENTENCE_SPEC,counts=counts,selected_ids=sorted(selected),partitions=reference,
        source_sha256=word_manifest['source_sha256'],
        files_sha256={p:sha_file(DATA_SNAPSHOT/p) for p in [filename,'examples.json']},
        identity='Experimental rearrangements of original training text only')
    save_json(manifest_path,manifest)
    return manifest


def install_training_snapshot(frame,splits,condition):
    manifest = prepare_snapshot()
    altered = pd.read_parquet(DATA_SNAPSHOT/(condition+'.parquet'))
    assert altered.id.tolist() == frame.id.iloc[splits['fit']].tolist()
    before = frame.copy(deep=True)
    frame.loc[splits['fit'],'text'] = altered.text.to_numpy()
    assert frame.iloc[np.r_[splits['dev'],splits['holdout']]].equals(before.iloc[np.r_[splits['dev'],splits['holdout']]])
    return frame,sha_file(DATA_SNAPSHOT/(condition+'.parquet'))
