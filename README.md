# Collaborative learning: when is it worth training together?

Code from a line of work on two-party collaborative learning: two parties can train a model together or alone, and each must weigh the accuracy it gains against the privacy it gives up by sharing data. The repository collects the experiments in MATLAB, Python and Mathematica across several use cases.

## Contents

| Path | What it is |
|---|---|
| `matlab/` | Collaborative training of a recommender (matrix factorisation with SGD) on MovieLens and Netflix ratings: preprocessing, splitting the users into groups, training alone and together, and the privacy options (hiding data, randomisation, differential privacy). This is the code of the experiments in "Together or Alone". Start from `run.m`, with the random seed `in` set. |
| `python/recsys/` | Collaborative filtering with SGD and weighted slope one on MovieLens, grown out of the recommender experiments of "Together or Alone"; `Simulation.py` runs the experiments. |
| `python/drug_discovery/` | Collaborative drug discovery on ChEMBL 23 with SparseChem; see its own README. |
| `python/network/` | Collaborative learning on network traffic classification, with the results readers in `data_read.py`. The traffic dataset is not included. |
| `mathematica/` | The collaboration game: Nash equilibrium calculation, monotonisation and figures. |

The datasets are not included: MovieLens from [GroupLens](https://grouplens.org/datasets/movielens/), the Netflix Prize data from [Kaggle](https://www.kaggle.com/datasets/netflix-inc/netflix-prize-data), and ChEMBL 23 as described in `python/drug_discovery/data/README.md`. The MATLAB scripts expect them preprocessed into `.mat` files under `matlab/data/`.

## Requirements

- MATLAB for `matlab/`, Mathematica for `mathematica/`.
- Python 3 with numpy, scipy, pandas, scikit-learn, matplotlib, seaborn, torch, tqdm, opacus and pyarrow for `python/`.

## Related publications

- Balázs Pejó, Qiang Tang, Gergely Biczók: "Together or Alone: The Price of Privacy in Collaborative Learning", Proceedings on Privacy Enhancing Technologies (PoPETs), 2019.
- Balázs Pejó, Mina Remeli, Ádám Arany, Mathieu Galtier, Gergely Ács: "Collaborative Drug Discovery: Inference-level Data Protection Perspective", Transactions on Data Privacy, 2022.

## Licence

MIT, see `LICENSE`.
