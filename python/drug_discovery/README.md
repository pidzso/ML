# Collaborative drug discovery

Two parties train a shared SparseChem model on ChEMBL 23 activity data, each hiding part of its data or splitting it in a given ratio, to measure what each party gains from the collaboration.

## Setup

1. Get the data (see `data/README.md`).
2. Install torch, numpy and tqdm.
3. Install the local packages (see `packages/README.md`); `packages/sparsechem.zip` is SparseChem 0.2.0 by Jaak Simm ([upstream](https://github.com/melloddy/SparseChem), MIT licence), the version this code was written for.

## Contents

| Path | What it is |
|---|---|
| `code/split_data.py` | Splits the training data between the two parties in a given ratio, with overlap. |
| `code/CollaborativeLearning.py` | Hiding part of a party's data and the shared training. |
| `code/ratio_*.py`, `code/self_division_both_hide.py` | The experiments: different data ratios with no, one or both parties hiding data, and self-division. |
| `packages/` | The `collaborative` and `utils` helper packages and SparseChem. |
