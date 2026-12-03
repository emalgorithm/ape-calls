"""The four agents' similarity scores: how well they agree, the tests of the table of calls shared across species,
and the comparison with the expert's blind ratings."""
from itertools import combinations
from pathlib import Path
import json
import numpy as np
from scipy.stats import spearmanr

from .paths import AGENT_RUNS, INPUT_PATHS
from .research import AGENT_NAMES, SPECIES_ORDER

DIMENSIONS = {'semantic': 'context', 'acoustic': 'acoustic'}  # name in the analysis -> folder of the agents' scores
PERMUTATIONS = 10000
SEED = 20261015
r3 = lambda x: round(float(x), 3)


def load_scored_calls(root):
    """The scored calls (species, name), in the order the agents saw them."""
    return sorted(json.loads((Path(root) / INPUT_PATHS['descriptions']).read_text())['calls'], key=lambda c: c['number'])


def load_agent_scores(root, n):
    """Each agent's integer scores (1-5) as an n x n matrix, per dimension, in the order the agents saw the calls.
    scores.json: key "i" (1-based) holds one digit per pair (i, i+1), (i, i+2), ..."""
    def load(agent, folder):
        rows = json.loads((Path(root) / AGENT_RUNS / agent / folder / 'scores.json').read_text())
        m = np.eye(n) * 5
        for i in range(1, n):
            s = rows[str(i)]
            assert len(s) == n - i and set(s) <= set('12345'), (agent, folder, i)
            m[i-1, i:] = m[i:, i-1] = [int(c) for c in s]
        return m
    return {d: {agent: load(agent, folder) for agent in AGENT_NAMES} for d, folder in DIMENSIONS.items()}


def mean_scores(scores):
    return {d: np.mean(list(scores[d].values()), axis=0) for d in scores}


def qwk(x, y):
    """Quadratically weighted kappa between two raters' scores (1-5)."""
    o = np.zeros((5, 5))
    np.add.at(o, (x.astype(int)-1, y.astype(int)-1), 1)
    w = (np.subtract.outer(np.arange(5), np.arange(5))**2)/16
    e = np.outer(o.sum(1), o.sum(0))/o.sum()
    return 1-(w*o).sum()/(w*e).sum()


def alpha_ordinal(data):
    """Krippendorff's alpha, ordinal metric; data: raters x units, integer values 1-5, no missing values."""
    vals = np.arange(1, 6)
    c = np.zeros((5, 5))
    m = data.shape[0]
    for u in data.T:
        cnt = np.array([(u == v).sum() for v in vals])
        c += (np.outer(cnt, cnt)-np.diag(cnt))/(m-1)
    n = c.sum(1)
    delta = np.array([[(n[min(g, k):max(g, k)+1].sum()-(n[g]+n[k])/2)**2 for k in range(5)] for g in range(5)])
    do = (c*delta).sum()/c.sum()
    de = (np.outer(n, n)*delta).sum()/(c.sum()*(c.sum()-1))
    return 1-do/de


def agreement(scores):
    """Agreement between the agents over all pairs of calls, per dimension."""
    runs = list(AGENT_NAMES)
    n = len(next(iter(scores['semantic'].values())))
    pairs = np.array(list(combinations(range(n), 2)))
    out = {}
    for d in scores:
        V = {r: scores[d][r][pairs[:, 0], pairs[:, 1]] for r in runs}
        pw = {f'{a}|{b}': dict(qwk=r3(qwk(V[a], V[b])), spearman=r3(spearmanr(V[a], V[b]).statistic), exact=r3((V[a] == V[b]).mean())) for a, b in combinations(runs, 2)}
        subsets = {'all': runs, 'claude': [r for r in runs if r.startswith('claude')], 'codex': [r for r in runs if r.startswith('codex')]}
        out[d] = dict(
            alpha={k: r3(alpha_ordinal(np.array([V[r] for r in v]))) for k, v in subsets.items() if len(v) > 1},
            alphaWithoutEach={r: r3(alpha_ordinal(np.array([V[o] for o in runs if o != r]))) for r in runs},
            meanPairwiseQwk=r3(np.mean([p['qwk'] for p in pw.values()])),
            meanPairwiseSpearman=r3(np.mean([p['spearman'] for p in pw.values()])),
            leaveOneOutSpearman={r: r3(spearmanr(V[r], np.mean([V[o] for o in runs if o != r], 0)).statistic) for r in runs},
            pairwise=pw)
    return out


def species_groups(calls):
    species = np.array([c['species'] for c in calls])
    return [np.where(species == s)[0] for s in SPECIES_ORDER]


def row_tests(calls, mean, rows, n_perm=PERMUTATIONS, seed=SEED):
    """Is each row of the table of shared calls (one call per species) more alike than chance?
    Statistic: the mean score over the pairs of calls in the row. Null: rows made of random calls of the same species.
    Tested for context, for acoustics, and for their sum (joint); `test` does the same for the whole table."""
    rng = np.random.default_rng(seed)
    species = np.array([c['species'] for c in calls])
    names = [c['name'] for c in calls]
    groups = species_groups(calls)
    pos = {(c['species'], c['name']): i for i, c in enumerate(calls)}  # calls are in the agents' order
    cells = [[pos[(sp, c['call_name'])] for sp, c in f['cells'].items() if c] for f in rows]
    stat = lambda cs, m: np.mean([m[i, j] for c in cs for i, j in combinations(c, 2)])
    random_rows = lambda cs: [[rng.choice(groups[SPECIES_ORDER.index(species[i])]) for i in c] for c in cs]
    s, a = mean['semantic'], mean['acoustic']
    mats = dict(mean, joint=s+a)
    observed = {k: stat(cells, m) for k, m in mats.items()}
    null = {k: [] for k in mats}
    for _ in range(n_perm):
        rnd = random_rows(cells)
        for k, m in mats.items():
            null[k].append(stat(rnd, m))
    families = []
    for f, c in zip(rows, cells):
        row = dict(context=f['context'], calls=[f'{names[i]} ({species[i]})' for i in c])
        for k, m in mats.items():
            o = stat([c], m)
            nul = np.array([stat(random_rows([c]), m) for _ in range(n_perm)])
            row[k] = dict(mean=r3(o), nullMean=r3(nul.mean()), p=r3((1+(nul >= o).sum())/(n_perm+1)))
        row['pairs'] = [dict(a=f'{names[i]} ({species[i][:2]})', b=f'{names[j]} ({species[j][:2]})', semantic=r3(s[i, j]), acoustic=r3(a[i, j])) for i, j in combinations(c, 2)]
        families.append(row)
    return dict(test={k: dict(observed=r3(observed[k]), nullMean=r3(np.mean(null[k])), p=r3((1+(np.array(null[k]) >= observed[k]).sum())/(n_perm+1))) for k in mats},
                families=families, note='Null: random calls from the same species in each row; mean pairwise mean-agent score over within-row pairs.')


def load_expert_ratings(root):
    """The expert's blind ratings (1-5) of a sample of pairs: dimension, the two calls (positions as scored), and the rating."""
    root = Path(root)
    sample = json.loads((root / INPUT_PATHS['validationSample']).read_text())['items']
    ratings = json.loads((root / INPUT_PATHS['validationRatings']).read_text())
    return [dict(dimension=it['dimension'], i=it['i'], j=it['j'], expert=int(ratings[str(it['id'])])) for it in sample if str(it['id']) in ratings]


def expert_stats(items, scores):
    """Expert against agents on the rated pairs; also returns the expert's ratings and the mean agent scores."""
    runs = list(AGENT_NAMES)
    e = np.array([v['expert'] for v in items])
    ag = {r: np.array([scores[v['dimension']][r][v['i'], v['j']] for v in items]) for r in runs}
    mean = np.mean(list(ag.values()), 0)
    res = dict(n=len(items), spearmanVsMean=r3(spearmanr(e, mean).statistic))
    res['meanAbsDiff'] = r3(np.abs(e-mean).mean())
    res['qwkVsEachAgent'] = {r: r3(qwk(e, ag[r])) for r in runs}
    res['highAgreement'] = r3(np.mean((e >= 4) == (mean >= 3.5)))  # both place the pair at 4-5 (mean rounds to 4-5), or both below
    # each rater against the mean of three agents (agents: the other three; expert: average over all 3-agent means)
    res['loo'] = {r: r3(spearmanr(ag[r], np.mean([ag[o] for o in runs if o != r], 0)).statistic) for r in runs}
    res['loo']['expert'] = r3(np.mean([spearmanr(e, np.mean([ag[o] for o in runs if o != r], 0)).statistic for r in runs]))
    return res, e, mean


def expert_validation(items, scores):
    return dict(levels=5, all=expert_stats(items, scores)[0],
                **{d: expert_stats([v for v in items if v['dimension'] == d], scores)[0] for d in DIMENSIONS})
