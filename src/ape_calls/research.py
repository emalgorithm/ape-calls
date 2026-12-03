"""Canonical research inputs, summaries and visual conventions for paper and web."""
from pathlib import Path
import json
import numpy as np
from itertools import combinations
import pandas as pd
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import squareform
from .paths import INPUT_PATHS as SOURCE_PATHS, AGENT_RUNS

SPECIES_ORDER = ['Bonobo', 'Chimpanzee', 'Gorilla', 'Orangutan']
SEMANTIC_KEYS = ['aggression', 'distress', 'alarm', 'affiliation', 'food', 'play', 'sex', 'coordination']
ACOUSTIC_KEYS = ['loud', 'soft', 'high-pitch', 'low-pitch', 'tonal', 'noisy', 'brief', 'sustained', 'single', 'repeated']
SPECIES_COLORS = dict(zip(SPECIES_ORDER, ['#0072B2', '#E69F00', '#009E73', '#D55E00']))
# Context of use and acoustic form: one colour each, used by every figure, the website and the paper (ctxKw/acoKw)
CONTEXT_COLOR, ACOUSTIC_COLOR = '#0d6986', '#7b5ea7'
TRUE_FRIEND_COLOR = '#b8860b'  # pairs alike on both dimensions; apart from the context and acoustic colours
MODALITY_COLORS = {'semantic': CONTEXT_COLOR, 'semantic_light': '#9cc5d1',
                   'acoustic': ACOUSTIC_COLOR, 'acoustic_light': '#c8bade'}
SCORE_COLORS = {'semantic': ['#e4f0f3', '#b6d4dd', '#7fb0c1', '#3f88a1', CONTEXT_COLOR],
                'acoustic': ['#eee9f5', '#d4c8e6', '#b5a2d3', '#987fbf', ACOUSTIC_COLOR]}
ASSOCIATION_STOPS = ['#053061', '#2166ac', '#4393c3', '#92c5de', '#d1e5f0',
                     '#f7f7f7', '#fddbc7', '#f4a582', '#d6604d', '#b2182b', '#67001f']
ASSOCIATION_COLORS = {'depletion': ASSOCIATION_STOPS[0], 'neutral': ASSOCIATION_STOPS[5],
                      'enrichment': ASSOCIATION_STOPS[-1]}
KEYWORD_PERMUTATIONS = 10000
KEYWORD_SEED = 13


def _call_key(species, name):
    return species, ''.join(ch for ch in name.lower() if ch.isalnum())


def load_paper_calls(root):
    """The 80 scored calls, in the order of their ids: descriptions, and the keywords the agents agreed on.
    deep_index is the call's position in the agents' score files (its number minus one)."""
    calls = sorted(json.loads((Path(root) / SOURCE_PATHS['descriptions']).read_text())['calls'], key=lambda c: c['id'])
    assert [c['id'] for c in calls] == list(range(len(calls))) and sorted(c['number'] for c in calls) == list(range(1, len(calls) + 1))
    df = pd.DataFrame({'species': [c['species'] for c in calls], 'call_name': [c['name'] for c in calls],
                       'deep_index': [c['number'] - 1 for c in calls],
                       'context_description': [c['context'] for c in calls], 'acoustic_description': [c['acoustics'] for c in calls]})
    keywords = json.loads((Path(root) / SOURCE_PATHS['keywords']).read_text())
    df['semantic_keywords'] = [set(keywords[str(i)]['context']) for i in df.deep_index]
    df['acoustic_keywords'] = [{v for c, v in keywords[str(i)].items() if c != 'context' and v} for i in df.deep_index]
    return df


def load_agent_matrices(root, df):
    """Mean agent score per pair (1-5, fractional), in the row order of load_paper_calls."""
    from .agents import load_agent_scores, mean_scores
    idx = df.deep_index.to_numpy()
    return {modality: full[np.ix_(idx, idx)] for modality, full in mean_scores(load_agent_scores(root, len(df))).items()}


AGENT_NAMES = ('claude-1', 'claude-2', 'codex-1', 'codex-2')


def load_agent_pair_scores(root, df, first, second):
    """Each of the four agents' scores (1-5) for one pair of calls, given as row positions in load_paper_calls."""
    i, j = sorted((int(df.deep_index.iloc[first]) + 1, int(df.deep_index.iloc[second]) + 1))
    scores = {}
    for modality, folder in (('semantic', 'context'), ('acoustic', 'acoustic')):
        runs = [json.loads((Path(root) / AGENT_RUNS / agent / folder / 'scores.json').read_text()) for agent in AGENT_NAMES]
        scores[modality] = [int(run[str(i)][j - i - 1]) for run in runs]
    return scores


def shared_matrix_order(combined):
    """Paper's existing combined-similarity clustering, shared by both outputs."""
    labels = combined.index.tolist()
    values = combined.to_numpy()
    centered = values - values.mean(axis=0, keepdims=True)
    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    coordinates = centered @ vh[0]
    if coordinates.mean() < 0:
        coordinates = -coordinates
    ordered = []
    for species in SPECIES_ORDER:
        indices = [i for i, label in enumerate(labels) if label.split(':', 1)[0] == species]
        if len(indices) <= 2:
            ordered.extend(labels[i] for i in sorted(indices, key=lambda i: coordinates[i]))
            continue
        distance = 5.0 - values[np.ix_(indices, indices)]
        np.fill_diagonal(distance, 0)
        tree = linkage(squareform(distance, checks=False), method='average')
        leaves = {i: [i] for i in range(len(indices))}
        for k, (a, b, _, _) in enumerate(tree):
            left, right = leaves[int(a)], leaves[int(b)]
            coord = coordinates[indices]
            leaves[len(indices) + k] = left + right if coord[left].mean() <= coord[right].mean() else right + left
        ordered.extend(labels[indices[i]] for i in leaves[len(indices) + len(tree) - 1])
    return ordered


def keyword_cooccurrence(sem_sets, ac_sets, sem_keys=SEMANTIC_KEYS, ac_keys=ACOUSTIC_KEYS,
                        n_perm=KEYWORD_PERMUTATIONS, seed=KEYWORD_SEED, species=None):
    """Paper's two-sided permutation null, with optional within-species shuffles."""
    sem = np.array([[k in x for x in sem_sets] for k in sem_keys], dtype=int)
    ac = np.array([[k in x for x in ac_sets] for k in ac_keys], dtype=int)
    observed = sem @ ac.T
    rng = np.random.default_rng(seed)
    samples = np.empty((n_perm, len(sem_keys), len(ac_keys)))
    for p in range(n_perm):
        if species is None:
            perm = rng.permutation(len(sem_sets))
        else:
            perm = np.arange(len(sem_sets))
            for sp in SPECIES_ORDER:
                idx = np.where(np.asarray(species) == sp)[0]
                perm[idx] = rng.permutation(idx)
        samples[p] = sem @ ac[:, perm].T
    mean = samples.mean(axis=0)
    std = samples.std(axis=0)
    std[std == 0] = 1
    pvalues = np.minimum(1, 2 * np.minimum((np.sum(samples >= observed, axis=0) + 1)/(n_perm + 1),
                                          (np.sum(samples <= observed, axis=0) + 1)/(n_perm + 1)))
    signed = np.where(observed >= mean, 1, -1) * -np.log10(pvalues)
    cells = [{'semantic': s, 'acoustic': a, 'count': int(observed[i, j]),
              'signed_log10_p': float(signed[i, j]), 'p_value': float(pvalues[i, j])}
             for i, s in enumerate(sem_keys) for j, a in enumerate(ac_keys)]
    return {'n_calls': len(sem_sets), 'n_pairs': len(sem_sets), 'semantic_keys': list(sem_keys),
            'acoustic_keys': list(ac_keys), 'semantic_totals': sem.sum(axis=1).tolist(),
            'acoustic_totals': ac.sum(axis=1).tolist(), 'counts': observed.tolist(),
            'z_scores': ((observed - mean)/std).tolist(), 'signed_log10_p': signed.tolist(),
            'p_values': pvalues.tolist(), 'scale_limit': max(1, float(np.max(np.abs(signed)))),
            'top_enriched': sorted(cells, key=lambda c: c['signed_log10_p'], reverse=True)[:6],
            'top_depleted': sorted(cells, key=lambda c: c['signed_log10_p'])[:6],
            'permutations': n_perm, 'seed': seed}


KEYWORD_CONTRASTS = {'loudness': ['loud', 'soft'], 'pitch': ['high-pitch', 'low-pitch'], 'tonality': ['tonal', 'noisy'],
                     'duration': ['brief', 'sustained'], 'structure': ['single', 'repeated']}
KEYWORD_POLES = [('loudness', 'loud'), ('pitch', 'high-pitch'), ('tonality', 'tonal'), ('duration', 'brief'), ('structure', 'repeated')]


def keyword_ordinal_lor(sem_sets, ac_sets):
    """One value per context and acoustic contrast, as in the manuscript figure: proportional-odds regression of the
    contrast coded toward its pole (-1 opposite / 0 unstated / +1 pole) on membership of the context.
    Returns log odds ratios, likelihood-ratio p-values and Benjamini-Hochberg q-values over all cells,
    rows SEMANTIC_KEYS, columns KEYWORD_POLES."""
    import warnings
    from scipy.stats import chi2
    from statsmodels.miscmodels.ordinal_model import OrderedModel
    lor, pvals = [], []
    for k in SEMANTIC_KEYS:
        lor.append([]); pvals.append([])
        x = pd.DataFrame({'x': [float(k in c) for c in sem_sets]})
        for contrast, pole in KEYWORD_POLES:
            opposite = next(v for v in KEYWORD_CONTRASTS[contrast] if v != pole)
            y = np.array([1 if pole in a else -1 if opposite in a else 0 for a in ac_sets])
            counts = np.bincount(y + 1, minlength=3); counts = counts[counts > 0]
            ll0 = float((counts * np.log(counts / counts.sum())).sum())
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                fit = OrderedModel(pd.Categorical(y, categories=[-1, 0, 1], ordered=True), x, distr='logit').fit(method='bfgs', disp=False, maxiter=500)
            lor[-1].append(round(float(fit.params['x']), 3))
            pvals[-1].append(round(float(chi2.sf(max(0.0, 2*(fit.llf - ll0)), 1)), 4))
    flat = np.asarray(pvals, float).ravel()
    order = np.argsort(flat)
    q = np.minimum.accumulate((flat[order] * len(flat) / np.arange(1, len(flat) + 1))[::-1])[::-1]
    qvals = np.empty_like(flat); qvals[order] = np.minimum(q, 1)
    return {'semantic_keys': SEMANTIC_KEYS, 'poles': [{'contrast': c, 'pole': p, 'opposite': next(v for v in KEYWORD_CONTRASTS[c] if v != p)} for c, p in KEYWORD_POLES],
            'lor': lor, 'p_values': pvals, 'q_values': np.round(qvals, 4).reshape(len(lor), -1).tolist(),
            'members': [sum(k in c for c in sem_sets) for k in SEMANTIC_KEYS]}


def coverage_summary(df, matrices):
    result = {}
    species = df.species.to_numpy()
    for modality, matrix in matrices.items():
        result[modality] = {}
        for threshold in (3, 4):  # strict: on whole-number scores, > 3 and > 4 equal >= 4 and = 5
            represented = np.ones(len(df), dtype=int)
            for i, sp in enumerate(species):
                represented[i] += sum(np.any(matrix[i, species == target] > threshold)
                                      for target in SPECIES_ORDER if target != sp)
            result[modality][str(threshold)] = [int(np.sum(represented >= n)) for n in (2, 3, 4)]
    return result


ENRICHMENT_THRESHOLDS = [round(1.5 + 0.25*k, 2) for k in range(11)]
ENRICHMENT_PERMUTATIONS = 10000
ENRICHMENT_SEED = 20261016


def form_meaning_enrichment(df, matrices, thresholds=ENRICHMENT_THRESHOLDS, n_perm=ENRICHMENT_PERMUTATIONS, seed=ENRICHMENT_SEED):
    """Pairs scoring above t on both dimensions, relative to chance (call labels shuffled within species).

    Returned per group (pooled within/across species, each species, each species pair): observed counts,
    the permutation mean and its 95% interval, for every threshold t.
    """
    species = df.species.to_numpy()
    n = len(df)
    i, j = np.triu_indices(n, 1)
    si, sj = species[i], species[j]
    groups = {'within': si == sj, 'across': si != sj}
    for sp in SPECIES_ORDER:
        groups[sp] = (si == sp) & (sj == sp)
    for a in range(4):
        for b in range(a+1, 4):
            x, y = SPECIES_ORDER[a], SPECIES_ORDER[b]
            groups[f'{x}-{y}'] = ((si == x) & (sj == y)) | ((si == y) & (sj == x))
    t = np.asarray(thresholds)[:, None]
    sem, ac = matrices['semantic'][i, j], matrices['acoustic'][i, j]
    sem_hit = sem[None, :] > t
    rng = np.random.default_rng(seed)
    members = [np.where(species == sp)[0] for sp in SPECIES_ORDER]
    null = {g: np.zeros((n_perm, len(thresholds))) for g in groups}
    for k in range(n_perm):
        perm = np.arange(n)
        for idx in members:
            perm[idx] = rng.permutation(idx)
        both = sem_hit & (matrices['acoustic'][perm[i], perm[j]][None, :] > t)
        for g, mask in groups.items():
            null[g][k] = both[:, mask].sum(1)
    observed = sem_hit & (ac[None, :] > t)
    out = {'thresholds': list(thresholds), 'permutations': n_perm, 'seed': seed, 'groups': {}}
    for g, mask in groups.items():
        out['groups'][g] = {'pairs': int(mask.sum()), 'observed': observed[:, mask].sum(1).astype(int).tolist(),
                            'expected': np.round(null[g].mean(0), 3).tolist(),
                            'low': np.percentile(null[g], 2.5, 0).tolist(), 'high': np.percentile(null[g], 97.5, 0).tolist(),
                            'p': np.round((1 + (null[g] >= observed[:, mask].sum(1)).sum(0)) / (n_perm + 1), 4).tolist()}
    return out


CORRELATION_PERMUTATIONS = 10000
CORRELATION_SEED = 20261024


def form_meaning_correlations(df, matrices, n_perm=CORRELATION_PERMUTATIONS, seed=CORRELATION_SEED):
    """Pearson correlation of context and acoustic scores over call pairs, with two-sided Mantel tests.

    Groups as in form_meaning_enrichment (pooled within/across species, each species, each species pair);
    the null shuffles call labels within species for the acoustic scores.
    """
    species = df.species.to_numpy()
    n = len(df)
    i, j = np.triu_indices(n, 1)
    si, sj = species[i], species[j]
    groups = {'within': si == sj, 'across': si != sj}
    for sp in SPECIES_ORDER:
        groups[sp] = (si == sp) & (sj == sp)
    for a in range(4):
        for b in range(a+1, 4):
            x, y = SPECIES_ORDER[a], SPECIES_ORDER[b]
            groups[f'{x}-{y}'] = ((si == x) & (sj == y)) | ((si == y) & (sj == x))
    sem = matrices['semantic'][i, j]
    r = lambda x, y: float(np.corrcoef(x, y)[0, 1])
    observed = {g: r(sem[m], matrices['acoustic'][i, j][m]) for g, m in groups.items()}
    rng = np.random.default_rng(seed)
    members = [np.where(species == sp)[0] for sp in SPECIES_ORDER]
    exceed = {g: 0 for g in groups}
    for _ in range(n_perm):
        perm = np.arange(n)
        for idx in members:
            perm[idx] = rng.permutation(idx)
        ac = matrices['acoustic'][perm[i], perm[j]]
        for g, m in groups.items():
            exceed[g] += abs(r(sem[m], ac[m])) >= abs(observed[g])
    return {'permutations': n_perm, 'seed': seed,
            'groups': {g: {'r': round(observed[g], 3), 'p': round((1 + exceed[g]) / (n_perm + 1), 4), 'n': int(m.sum())}
                       for g, m in groups.items()}}


FALSE_FRIEND_THRESHOLDS = {'acoustic_above': 4, 'semantic_below': 2}
FALSE_FRIEND_PERMUTATIONS = 10000
FALSE_FRIEND_SEED = 20261023


def acoustic_false_friends(df, matrices, acoustic_above=FALSE_FRIEND_THRESHOLDS['acoustic_above'],
                           semantic_below=FALSE_FRIEND_THRESHOLDS['semantic_below'],
                           n_perm=FALSE_FRIEND_PERMUTATIONS, seed=FALSE_FRIEND_SEED):
    """Cross-species pairs that sound alike but differ in context of use, relative to chance.

    Null as in form_meaning_enrichment: call labels shuffled within species for the acoustic scores.
    p is one-sided for fewer false friends than chance.
    """
    species = df.species.to_numpy()
    n = len(df)
    i, j = np.triu_indices(n, 1)
    across = species[i] != species[j]
    i, j = i[across], j[across]
    sem_low = matrices['semantic'][i, j] < semantic_below
    observed = int((sem_low & (matrices['acoustic'][i, j] > acoustic_above)).sum())
    rng = np.random.default_rng(seed)
    members = [np.where(species == sp)[0] for sp in SPECIES_ORDER]
    null = np.zeros(n_perm)
    for k in range(n_perm):
        perm = np.arange(n)
        for idx in members:
            perm[idx] = rng.permutation(idx)
        null[k] = (sem_low & (matrices['acoustic'][perm[i], perm[j]] > acoustic_above)).sum()
    pairs = [{'a': f'{df.species[a]}:{df.call_name[a]}', 'b': f'{df.species[b]}:{df.call_name[b]}',
              'semantic': round(float(matrices['semantic'][a, b]), 3), 'acoustic': round(float(matrices['acoustic'][a, b]), 3)}
             for a, b in zip(i, j) if matrices['semantic'][a, b] < semantic_below and matrices['acoustic'][a, b] > acoustic_above]
    return {'acoustic_above': acoustic_above, 'semantic_below': semantic_below, 'permutations': n_perm, 'seed': seed,
            'pairs_tested': int(across.sum()), 'observed': observed, 'expected': round(float(null.mean()), 3),
            'ratio': round(observed / float(null.mean()), 3), 'p': round((1 + (null <= observed).sum()) / (n_perm + 1), 4),
            'pairs': sorted(pairs, key=lambda x: x['semantic'] - x['acoustic'])}


def semantic_false_friends(df, matrices, semantic_above=FALSE_FRIEND_THRESHOLDS['acoustic_above'],
                           acoustic_below=FALSE_FRIEND_THRESHOLDS['semantic_below'],
                           n_perm=FALSE_FRIEND_PERMUTATIONS, seed=FALSE_FRIEND_SEED):
    """Cross-species pairs used in the same context but sounding different: acoustic_false_friends with the dimensions swapped."""
    r = acoustic_false_friends(df, {'semantic': matrices['acoustic'], 'acoustic': matrices['semantic']},
                               acoustic_above=semantic_above, semantic_below=acoustic_below, n_perm=n_perm, seed=seed)
    return {'semantic_above': semantic_above, 'acoustic_below': acoustic_below,
            **{k: r[k] for k in ('permutations', 'seed', 'pairs_tested', 'observed', 'expected', 'ratio', 'p')},
            'pairs': [{**x, 'semantic': x['acoustic'], 'acoustic': x['semantic']} for x in r['pairs']]}


def row_rarity(df, matrices, ids):
    """How many of all rows made of one call from each of the row's species score at least as high, on the
    average of mean context and mean acoustic similarity over the row's pairs (the row itself included).
    Same measure as the website's "Top X% of possible rows"; Table 1 lists rows from the rarest."""
    from itertools import combinations, product
    pools = [np.flatnonzero(df.species.to_numpy() == df.species.iloc[i]) for i in ids]
    grid = np.array(list(product(*pools)))  # every possible row, one call per species
    score = sum(matrices[m][grid[:, a], grid[:, b]] for m in ('semantic', 'acoustic') for a, b in combinations(range(len(ids)), 2))
    row = sum(matrices[m][a, b] for m in ('semantic', 'acoustic') for a, b in combinations(ids, 2))
    return {'hits': int((score >= row - 1e-9).sum()), 'total': len(grid)}


AUDIO_PERMUTATIONS = 10000
AUDIO_SEED = 20261123
# Audio models of the audio check, fixed before their results were seen: one trained on speech, four on animal sounds
AUDIO_MODELS = ('whisper-large-v3', 'naturelm-beats', 'perch-v2', 'birdnet', 'biolingual')
AUDIO_TOP = 0.25  # "top quarter by audio": the share of pairs scored 4 or more whose recordings are among the most alike


def audio_agreement(df, matrices, audio, clips, models=AUDIO_MODELS, n_perm=AUDIO_PERMUTATIONS, seed=AUDIO_SEED,
                    min_recordings=2, n_splits=100):
    """Do the agents' acoustic scores, which judge written descriptions, agree with how alike the calls' recordings sound?

    audio: call-audio-similarity.json (SOURCE_PATHS['audioSimilarity']; calls and clips). clips: clips.npz, one embedding
    per clip for `models`, with its call and the recording it was cut from. A call's embedding is the mean over its clips.
    Calls with clips from at least min_recordings recordings; cross-species pairs.
    The agents and the audio models are compared on equal terms, each against the average (mean rank) of four audio
    models: every model against the other four, the agents against each group of four in turn. The recordings of each call
    are split at random into two halves (n_splits times), all clips of a recording in the same half; a model and its
    reference always use different halves.
    Reported: mean Spearman correlation of the agents and of each model with their references; for the agents, p
    (one-sided) from shuffling call labels within species, the share of pairs scored 4 or more in the top AUDIO_TOP of
    their reference, and each pair's reference percentile (averaged over references) by acoustic score."""
    from scipy.stats import rankdata
    owner, source = clips['call'], clips['recording']
    counts = np.array([len(np.unique(source[owner == c])) for c in range(len(audio['calls']))])
    keep = np.flatnonzero(counts >= min_recordings)
    where = {_call_key(r.species, r.call_name): i for i, r in enumerate(df.itertuples())}
    idx = np.array([where[_call_key(*audio['calls'][c].split(':', 1))] for c in keep])
    species = df.species.to_numpy()[idx]
    iu = np.triu_indices(len(idx), 1)
    cross = species[iu[0]] != species[iu[1]]
    score = matrices['acoustic'][np.ix_(idx, idx)][iu][cross]
    recs = [[np.flatnonzero((owner == c) & (source == r)) for r in np.unique(source[owner == c])] for c in keep]
    rng = np.random.default_rng(seed)

    def z(x):
        r = rankdata(x)
        return (r - r.mean()) / r.std()

    def similarity(m, sets):
        e = np.array([clips[m][q].mean(0) for q in sets], float)
        e /= np.linalg.norm(e, axis=1, keepdims=True)
        return rankdata((e @ e.T)[iu][cross])
    refs, model_rho = [], {m: [] for m in models}
    for _ in range(n_splits):
        a, b = [], []
        for r_ in recs:
            q = rng.permutation(len(r_))
            h = len(q) // 2
            a.append(np.concatenate([r_[i] for i in q[:h]])); b.append(np.concatenate([r_[i] for i in q[h:]]))
        sa = {m: similarity(m, a) for m in models}
        sb = {m: similarity(m, b) for m in models}
        for m in models:
            rest = [o for o in models if o != m]
            ra, rb = np.mean([sa[o] for o in rest], 0), np.mean([sb[o] for o in rest], 0)
            model_rho[m].append((np.mean(z(sa[m]) * z(rb)) + np.mean(z(sb[m]) * z(ra))) / 2)
            refs += [ra, rb]
    Z = np.array([z(r_) for r_ in refs])  # every reference, standardised ranks
    zbar = Z.mean(0)

    def agents_rho(sc):
        return float(np.mean(z(sc) * zbar))  # mean Spearman correlation with the references
    pct = np.array([100 * (rankdata(r_) - 1) / (len(r_) - 1) for r_ in refs])
    top = (pct >= 100 * (1 - AUDIO_TOP)).mean(0)  # per pair: share of references in which it is in the top quarter
    high = score >= 4

    def share(sc):
        return float(top[sc >= 4].mean())
    perms = []
    for _ in range(n_perm):
        q = np.arange(len(idx))
        for s in dict.fromkeys(species):
            g = np.flatnonzero(species == s)
            q[g] = rng.permutation(g)
        perms.append(matrices['acoustic'][np.ix_(idx[q], idx[q])][iu][cross])
    agents, share_obs = agents_rho(score), share(score)
    p_rho = (1 + sum(agents_rho(x) >= agents for x in perms)) / (1 + n_perm)
    p_share = (1 + sum(share(x) >= share_obs for x in perms)) / (1 + n_perm)
    level = np.minimum(np.floor(score), 4)
    mean_pct = pct.mean(0)
    bins = [{'score': int(k), 'n': int((level == k).sum()), 'values': np.round(mean_pct[level == k], 1).tolist()}
            for k in (1, 2, 3, 4)]
    per_model = {m: round(float(np.mean(v)), 3) for m, v in model_rho.items()}
    between = float(np.mean(list(per_model.values())))
    used = np.isin(owner, keep)
    return {'species': audio['species'], 'calls': len(idx), 'clips': int(used.sum()),
            'recordings': int(len(np.unique(source[used]))), 'pairs': int(cross.sum()), 'minRecordings': min_recordings,
            'splits': n_splits, 'permutations': n_perm, 'seed': seed, 'audioModels': list(models),
            'agents': {'rho': round(agents, 3), 'p': round(float(p_rho), 4)},
            'models': {'rho': round(between, 3), 'perModel': per_model},
            'ratio': round(agents / between, 3), 'bins': bins,
            'highScores': {'n': int(high.sum()), 'shareTop': round(share_obs, 3), 'top': AUDIO_TOP, 'p': round(float(p_share), 4)}}


def overview_summary(df):
    return {'species_counts': {sp: int((df.species == sp).sum()) for sp in SPECIES_ORDER},
            'keyword_proportions': {m: {sp: [float(df.loc[df.species == sp, m+'_keywords'].apply(lambda x: k in x).mean())
                                           for k in keys] for sp in SPECIES_ORDER}
                                    for m, keys in [('semantic', SEMANTIC_KEYS), ('acoustic', ACOUSTIC_KEYS)]}}


def plot_style():
    return {'speciesColors': SPECIES_COLORS, 'modalityColors': MODALITY_COLORS,
            'scoreColors': SCORE_COLORS, 'associationColors': ASSOCIATION_COLORS, 'associationStops': ASSOCIATION_STOPS}
