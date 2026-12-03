<h1 align="center"><img src="assets/logo.svg" alt="" width="40" align="absmiddle">&nbsp;ApeCalls</h1>
<p align="center">The vocal repertoires of bonobos, chimpanzees, gorillas and orangutans, compared call by call.</p>
<p align="center"><a href="https://apecalls.pages.dev"><b>Browse and listen to the calls</b></a></p>
<p align="center"><img src="assets/apes.jpg" alt="Bonobo, chimpanzee, gorilla and orangutan" width="760"></p>

Code and data for the paper [*Aligning great ape vocal repertoires with large language models reveals a shared code*](https://doi.org/10.64898/2026.12.02.769195) (bioRxiv, 2026).

Great apes last shared a common ancestor some 16 million years ago. Has their vocal communication diverged with them,
or have parts of it endured? Each species' repertoire has been described in its own terms, with names and units that
rarely line up, so the paper puts them in a common format. For each of the 80 call types of the four species, an AI
agent reads the field literature and writes two short descriptions, one of the call's context of use and one of its
acoustic form. Four agents then score how similar every pair of calls is on each, from 1 to 5.

Main findings:

- **The scores track expert judgement.** They agree with a primatologist's blind ratings of 100 pairs
  (Spearman ρ = 0.85 for context, 0.78 for acoustic form).
- **Calls used alike tend to sound alike.** Across species, pairs of calls that closely match in both context and
  acoustic form are up to four times more frequent than chance.
- **A shared core of calls.** Six call types recur in all four species, from laughter-like panting in play to screams
  under attack, harsh calls at danger and the calls of infants in distress.

## Reproduce the paper

```bash
uv sync
```

```bash
uv run python -m ape_calls.build
```

This writes the paper's numbers to `results/results.json` and its result figures to `results/figures/`, in about a minute.
The scores of the table of calls shared across species are under `families` in that file.
Random procedures use fixed seeds, so every run gives the same numbers.

## Data (`inputs/`)

| File | Content |
|---|---|
| `descriptions.json` | The 80 calls and the two descriptions of each that the agents scored: context of use and acoustic form |
| `agent-runs/` | The score (1 to 5) each agent gave to every pair of calls, for context and for acoustics |
| `keywords-consensus.json` | The keywords the agents agreed on for each call |
| `validation/` | An expert's blind ratings of 100 pairs |
| `audio-check/` | Embeddings of the calls' recording clips from five audio models, and their similarities |
| `open-models/` | The scores three small open language models gave to every pair of calls |

## Recordings

The recordings behind `audio-check/` are on Hugging Face:
[apecalls/recordings](https://huggingface.co/datasets/apecalls/recordings).
They are 239 clips of 41 bonobo, chimpanzee and gorilla calls, recorded by S. Keenan and F. Levréro (bonobos),
M. Leroux (chimpanzees) and R. Salmi (gorillas), each cut to the exact window that was embedded. The analysis reads
their embeddings, so the recordings are not needed to reproduce the paper.

## Code (`src/ape_calls/`)

| File | Content |
|---|---|
| `build.py` | Runs the whole analysis |
| `research.py` | Similarity matrices, keyword associations, form and meaning tests, audio check |
| `agents.py` | Agent agreement, tests of the table of calls shared across species, comparison with the expert |
| `open_models.py` | The same results from three small open language models |
| `research_plots.py` | The figures |
| `families.py` | The table of calls shared across species |

## Licence

The code and the data in this repository are released under the [MIT licence](LICENSE). The recordings on Hugging Face
are released under CC BY 4.0.

## Citation

```bibtex
@article{rossi2026apecalls,
  title   = {Aligning great ape vocal repertoires with large language models reveals a shared code},
  author  = {Rossi, Emanuele and Lemasson, Alban and Levr{\'e}ro, Florence and Salmi, Roberta and Keenan, Sumir and
             Behar Medrano, Adi and Berthet, M{\'e}lissa and Call, Josep and Dautriche, Isabelle and Girard-Buttoz, C{\'e}dric and Mathevon, Nicolas and Pietquin, Olivier and Ravaux, Lucie and
             Ryder, Robin J. and Salis, Ambre and Schlenker, Philippe and Rodol{\`a}, Emanuele and
             Leroux, Ma{\"e}l M. and Chemla, Emmanuel},
  journal = {bioRxiv},
  year    = {2026},
  doi     = {10.64898/2026.12.02.769195}
}
```
