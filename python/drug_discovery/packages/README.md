# Installation

The code needs a locally modified SparseChem 0.2.0 (it adds `ModelConfig`, `Trunk` and `TrunkAndHead` to [SparseChem](https://github.com/melloddy/SparseChem)). It is kept in the repository history; restore it and install it with the two local packages, from this folder in Git Bash:

```
git show c058054:python/drug_discovery/packages/sparsechem.zip > sparsechem.zip
unzip sparsechem.zip
pip install -e sparsechem utils collaborative
```
