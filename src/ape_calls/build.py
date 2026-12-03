"""Compute the paper's results and draw its figures from the files in inputs/.

Run: python -m ape_calls.build            (writes results/results.json and results/figures/)
"""
from itertools import combinations
from pathlib import Path
import argparse
import json
import re
import numpy as np
import pandas as pd

from .agents import (agreement, expert_validation, load_agent_scores, load_expert_ratings, load_scored_calls, mean_scores,
                     row_tests)
from .families import ROWS
from .open_models import open_model_results
from .paths import INPUT_PATHS
from .research import (
    load_paper_calls, load_agent_matrices, keyword_cooccurrence, keyword_ordinal_lor, overview_summary, coverage_summary,
    form_meaning_enrichment, acoustic_false_friends, semantic_false_friends, form_meaning_correlations,
    shared_matrix_order, row_rarity, audio_agreement, plot_style, SPECIES_ORDER, SEMANTIC_KEYS, ACOUSTIC_KEYS,
)
from .research_plots import (audio_check_plot, keyword_lor_plot, repertoire_plots, matrix_plot, enrichment_plot,
                             sound_context_plot, validation_plot)

ROOT = Path(__file__).resolve().parents[2]


def compute(root=ROOT):
    """Every result of the paper, as one JSON-ready dict (`payload`), with the tables the figures are drawn from."""
    root = Path(root)
    df = load_paper_calls(root)
    raw_matrices = load_agent_matrices(root, df)
    labels = [f'{row.species}:{row.call_name}' for row in df.itertuples()]
    combined = pd.DataFrame((raw_matrices['semantic'] + raw_matrices['acoustic'])/2, index=labels, columns=labels)
    ordered_labels = shared_matrix_order(combined)
    order = [labels.index(label) for label in ordered_labels]
    coverage = coverage_summary(df, raw_matrices)
    enrichment = form_meaning_enrichment(df, raw_matrices)
    false_friends = acoustic_false_friends(df, raw_matrices)
    audio_check = audio_agreement(df, raw_matrices, json.loads((root / INPUT_PATHS['audioSimilarity']).read_text()),
                                  dict(np.load(root / INPUT_PATHS['audioClips'])))
    semantic_friends = semantic_false_friends(df, raw_matrices)
    calls = [{"id": int(i), "species": row.species, "name": row.call_name,
              "context": row.context_description, "acoustics": row.acoustic_description,
              "semantic": sorted(row.semantic_keywords), "acoustic": sorted(row.acoustic_keywords)} for i, row in df.iterrows()]
    assert len(calls) == 80  # 78 calls of the anchor repertoires plus two immature bonobo calls
    scored = load_scored_calls(root)
    agent_scores = load_agent_scores(root, len(scored))
    alignment_table = row_tests(scored, mean_scores(agent_scores), ROWS)
    ratings = load_expert_ratings(root)
    assert all(f['joint']['p'] < .005 for f in alignment_table['families']), 'Table 1 caption: every row, both scores combined, p < .005'
    tests = {f['context']: f for f in alignment_table['families']}
    families = []
    for row in ROWS:
        key = lambda s: re.sub(r"[^a-z0-9]", "", s.lower())
        for species, cell in row["cells"].items():
            assert not cell or any(c["species"] == species and key(c["name"]) == key(cell["call_name"]) for c in calls)
        ids = [df.index[(df.species == sp) & (df.call_name == c['call_name'])][0] for sp, c in row['cells'].items() if c]
        test = {m: {'mean': tests[row['context']][m]['mean'], 'p': tests[row['context']][m]['p']} for m in ('semantic', 'acoustic')}
        for m in test:  # the row test must describe the same scores as the matrices
            assert abs(np.mean([raw_matrices[m][i, j] for i, j in combinations(ids, 2)]) - test[m]['mean']) < 1e-3, (row['context'], m)
        families.append({**row, 'test': test, 'rarity': row_rarity(df, raw_matrices, ids)})
    families.sort(key=lambda f: f['rarity']['hits'] / f['rarity']['total'])  # rarest row first, as in Table 1
    keywords = keyword_cooccurrence(df.semantic_keywords.tolist(), df.acoustic_keywords.tolist())
    keywords['ordinal'] = keyword_ordinal_lor(df.semantic_keywords.tolist(), df.acoustic_keywords.tolist())
    payload = {"species": SPECIES_ORDER, "calls": calls,
               "matrices": {m: np.round(matrix, 3).tolist() for m, matrix in raw_matrices.items()},
               "semanticKeys": SEMANTIC_KEYS, "acousticKeys": ACOUSTIC_KEYS,
               "overview": overview_summary(df), "coverage": coverage, "enrichment": enrichment, "falseFriends": false_friends,
               "semanticFalseFriends": semantic_friends, "correlationTests": form_meaning_correlations(df, raw_matrices),
               "matrixOrder": order, "plotStyle": plot_style(), "keywords": keywords, "families": families, "audioCheck": audio_check,
               "sharedCallsTest": alignment_table['test'], "agentAgreement": agreement(agent_scores),
               "expertValidation": expert_validation(ratings, agent_scores),
               "openModels": open_model_results(root, df, raw_matrices, ratings)}
    return {'root': root, 'df': df, 'matrices': raw_matrices, 'order': order, 'ordered_labels': ordered_labels, 'payload': payload,
            'agent_scores': agent_scores, 'ratings': ratings}


def render(results, figures):
    """Draw the paper's result figures (SVG, PDF and PNG) into `figures`."""
    df, matrices, order, payload = (results[k] for k in ('df', 'matrices', 'order', 'payload'))
    figures = Path(figures)
    repertoire_plots(df, figures)
    for modality, matrix in matrices.items():
        matrix_plot(matrix[order][:, order], results['ordered_labels'], modality, figures, f'all_calls_{modality}_similarity_matrix')
    keyword_lor_plot(payload['keywords']['ordinal'], figures, 'keyword_context_acoustic_lor')
    enrichment_plot(payload['enrichment'], figures, 'form_meaning_enrichment')
    audio_check_plot(payload['audioCheck'], figures, 'audio_check')
    sound_context_plot(df, matrices, payload['coverage'], payload['enrichment'], payload['falseFriends'], payload['semanticFalseFriends'],
                       figures, 'sound_context')
    validation_plot(results['ratings'], results['agent_scores'], figures, 'similarity_validation')


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--out', type=Path, default=ROOT / 'results', help='output folder (default: results/)')
    out = parser.parse_args().out
    results = compute()
    out.mkdir(parents=True, exist_ok=True)
    (out / 'results.json').write_text(json.dumps(results['payload'], indent=2, allow_nan=False) + '\n')
    render(results, out / 'figures')
    print(f"Wrote {out / 'results.json'} ({len(results['payload']['calls'])} calls) and the figures in {out / 'figures'}.")


if __name__ == '__main__':
    main()
