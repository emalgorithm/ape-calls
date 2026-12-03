"""Do the results hold when small open language models, instead of the four agents, score the pairs?

Each file of inputs/open-models holds one model's scores of all pairs, for context and for acoustic form, in the agents'
order of the calls: the expected rating (1 to 5) under the model's probabilities, averaged over both orders of the pair."""
from itertools import combinations
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
from .families import ROWS
from .paths import OPEN_MODELS
from .research import form_meaning_enrichment

MODEL_NAMES = {'gemma4-e4b': 'Gemma 4 E4B', 'gemma4-12b': 'Gemma 4 12B', 'qwen3-8b': 'Qwen3-8B'}  # in the order of the paper's table
THRESHOLDS = (3, 4)
ROW_DRAWS, ROW_SEED = 10000, 1


def load_open_model(path, df):
    """One model's two score matrices, in the order of the calls in df."""
    scores, idx = np.load(path), df.deep_index.to_numpy()
    return {'semantic': scores['context_expected'][np.ix_(idx, idx)], 'acoustic': scores['acoustic_expected'][np.ix_(idx, idx)]}


def calibrate(model, agents):
    """Map a model's scores onto the agents' score distribution by rank, per dimension, so that a threshold selects the same
    share of pairs as for the agents (the models differ in how generously they use the scale)."""
    n = len(agents['semantic'])
    iu = np.triu_indices(n, 1)
    out = {}
    for d in ('semantic', 'acoustic'):
        values, reference = model[d][iu], np.sort(agents[d][iu])
        mapped = np.empty_like(values)
        mapped[np.argsort(values, kind='stable')] = reference
        full = np.eye(n) * 5
        full[iu] = mapped
        full.T[iu] = mapped
        out[d] = full
    return out


def row_p(model, ids, species, n_draws=ROW_DRAWS, seed=ROW_SEED):
    """One-sided p of a row of the table of shared calls: its summed context and acoustic scores against rows of one random
    call from each of the same species."""
    score = lambda g: sum(model[d][g[a], g[b]] for d in ('semantic', 'acoustic') for a, b in combinations(range(len(g)), 2))
    observed = score(ids)
    rng = np.random.default_rng(seed)
    pools = [np.flatnonzero(species == species[i]) for i in ids]
    null = np.array([score([rng.choice(p) for p in pools]) for _ in range(n_draws)])
    return (1 + (null >= observed - 1e-9).sum()) / (n_draws + 1)


def open_model_summary(model, df, agents, ratings):
    """Agreement with the agents and with the expert, excess of true friends across species, and the rows of the table."""
    iu = np.triu_indices(len(df), 1)
    pos = {int(k): p for p, k in enumerate(df.deep_index)}  # the agents' numbering of a call -> its position in df
    out = {'rhoAgents': {}, 'rhoExpert': {}}
    for d in ('semantic', 'acoustic'):
        out['rhoAgents'][d] = round(float(spearmanr(model[d][iu], agents[d][iu]).statistic), 3)
        rated = [(v['expert'], model[d][pos[v['i']], pos[v['j']]]) for v in ratings if v['dimension'] == d]
        out['rhoExpert'][d] = round(float(spearmanr([e for e, _ in rated], [m for _, m in rated]).statistic), 3)
    across = form_meaning_enrichment(df, calibrate(model, agents), thresholds=THRESHOLDS)['groups']['across']
    out['trueFriends'] = {f'above{t}': {'ratio': round(across['observed'][k] / across['expected'][k], 3), 'p': across['p'][k]}
                          for k, t in enumerate(THRESHOLDS)}
    species = df.species.to_numpy()
    rows = [[df.index[(df.species == sp) & (df.call_name == c['call_name'])][0] for sp, c in r['cells'].items() if c] for r in ROWS]
    ps = [row_p(model, ids, species) for ids in rows]
    out['rows'] = {'below005': int(sum(p < .005 for p in ps)), 'of': len(ps), 'pMax': round(float(max(ps)), 4)}
    return out


def open_model_results(root, df, agents, ratings):
    folder = Path(root) / OPEN_MODELS
    return {key: {'name': name, **open_model_summary(load_open_model(folder / f'{key}.npz', df), df, agents, ratings)}
            for key, name in MODEL_NAMES.items()}
