"""Embedded verbatim in both priority notebooks; only training rows are edited."""
PERTURBATIONS = ['word_permutation', 'word_omission']
PERTURBATION_SPEC = dict(seed=44, word_fraction=.10, fit_fraction=.50,
    selection='floor(50% of fit rows) independently within each author; shared across arms',
    words=r"\b\w+(?:['’\-]\w+)*\b", static_snapshot=True,
    permutation='select 10% of word positions, at least two, cyclically shift their values',
    omission='remove 10% of word values, at least one, preserve punctuation and whitespace',
    evaluation='Unmodified original development and historical holdout')
DATA_SNAPSHOT = ROOT/'data/experiments/word_perturbations_v001'


def perturb_words(text, kind, source_id):
    matches = list(re.finditer(PERTURBATION_SPEC['words'], text))
    words = [m.group() for m in matches]
    if len(words) < 2:
        return text, 0
    seed = int(hashlib.sha256(f'44|{source_id}|{kind}'.encode()).hexdigest()[:8], 16)
    rng = np.random.RandomState(seed)
    count = min(len(words), max(2 if kind == 'word_permutation' else 1, int(.10 * len(words))))
    selected = rng.choice(len(words), count, replace=False)
    if kind == 'word_permutation':
        replacements = dict(zip(selected, np.roll([words[i] for i in selected], 1)))
    elif kind == 'word_omission':
        replacements = {i: '' for i in selected}
    else:
        raise ValueError(kind)
    parts = []
    end = 0
    for i, match in enumerate(matches):
        parts.extend([text[end:match.start()], replacements.get(i, match.group())])
        end = match.end()
    parts.append(text[end:])
    return ''.join(parts), count


def prepare_snapshot():
    data = pd.read_csv(ROOT/'data/train.csv', dtype=str, keep_default_na=False)
    reference = json.loads((ROOT/BASE_RUN/'protocol.json').read_text())['partitions']
    fit = data.set_index('id', drop=False).loc[reference['fit']].reset_index(drop=True)
    assert len(fit) == 1727
    assert not set(reference['fit']) & set(reference['dev'] + reference['holdout'])
    rng = np.random.RandomState(44)
    selected = set()
    for author, rows in fit.groupby('model', sort=True):
        selected.update(rng.choice(rows.id.to_numpy(), len(rows)//2, replace=False).tolist())
    DATA_SNAPSHOT.mkdir(parents=True, exist_ok=True)
    manifest_path = DATA_SNAPSHOT/'manifest.json'
    source_sha = sha_file(ROOT/'data/train.csv')
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        assert manifest['spec'] == PERTURBATION_SPEC and manifest['source_sha256'] == source_sha
        assert manifest['selected_ids'] == sorted(selected)
        for filename, digest in manifest['files_sha256'].items():
            assert sha_file(DATA_SNAPSHOT/filename) == digest
        return manifest
    files = {}
    counts = {}
    for kind in PERTURBATIONS:
        altered = fit.copy()
        altered['source_id'] = altered.id
        altered['transformation'] = np.where(altered.id.isin(selected), kind, 'unchanged')
        altered['selected_word_positions'] = 0
        for i in altered.index[altered.id.isin(selected)]:
            original = altered.at[i, 'text']
            changed, n = perturb_words(original, kind, altered.at[i, 'id'])
            before = re.findall(PERTURBATION_SPEC['words'], original)
            after = re.findall(PERTURBATION_SPEC['words'], changed)
            if kind == 'word_permutation':
                assert Counter(before) == Counter(after)
            else:
                assert len(before) - len(after) == n
            altered.at[i, 'text'] = changed
            altered.at[i, 'selected_word_positions'] = n
        assert altered[['id','prompt_id','model']].equals(fit[['id','prompt_id','model']])
        unchanged = ~altered.id.isin(selected)
        assert altered.loc[unchanged,'text'].equals(fit.loc[unchanged,'text'])
        filename = kind+'.parquet'
        altered.to_parquet(DATA_SNAPSHOT/filename, index=False)
        files[filename] = sha_file(DATA_SNAPSHOT/filename)
        counts[kind] = dict(rows=len(altered), selected_rows=len(selected),
            actually_changed_rows=int((altered.text != fit.text).sum()),
            selected_words=int(altered.selected_word_positions.sum()))
    manifest = dict(spec=PERTURBATION_SPEC, source_sha256=source_sha,
        selected_ids=sorted(selected), partitions=reference, files_sha256=files, counts=counts,
        identity='Experimental transformed originals, not authentic new generations')
    save_json(manifest_path, manifest)
    return manifest


def install_training_snapshot(frame, splits, condition):
    manifest = prepare_snapshot()
    altered = pd.read_parquet(DATA_SNAPSHOT/(condition+'.parquet'))
    fit = splits['fit']
    assert altered.id.tolist() == frame.id.iloc[fit].tolist()
    before = frame.copy(deep=True)
    frame.loc[fit, 'text'] = altered.text.to_numpy()
    untouched = np.r_[splits['dev'], splits['holdout']]
    assert frame.iloc[untouched].equals(before.iloc[untouched])
    assert frame[['id','model','prompt_id']].equals(before[['id','model','prompt_id']])
    return frame, sha_file(DATA_SNAPSHOT/(condition+'.parquet'))
