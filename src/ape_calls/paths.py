"""Where the analysis reads its inputs, relative to the repository root. Dependency-free."""

INPUT_PATHS = {
    # The 80 calls: species, name and the two descriptions the agents scored (context of use, acoustic form)
    'descriptions': 'inputs/descriptions.json',
    # The keywords the agents agreed on for each call
    'keywords': 'inputs/keywords-consensus.json',
    # The expert's blind ratings of a sample of pairs: which pairs, and the ratings
    'validationSample': 'inputs/validation/sample-key.json',
    'validationRatings': 'inputs/validation/ratings.json',
    # Audio check: call-by-call cosine similarity of audio-model embeddings, and one embedding per clip (with its call and recording)
    'audioSimilarity': 'inputs/audio-check/call-audio-similarity.json',
    'audioClips': 'inputs/audio-check/clips.npz',
}
# Each agent's own scores: <AGENT_RUNS>/<agent>/<context|acoustic>/scores.json
AGENT_RUNS = 'inputs/agent-runs'
# Three small open models' scores of every pair: <OPEN_MODELS>/<model>.npz
OPEN_MODELS = 'inputs/open-models'
