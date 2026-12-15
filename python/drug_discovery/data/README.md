# Data

The experiments read three files derived from ChEMBL 23:

* `chembl_23_x.mtx` -- compound features
* `chembl_23_y.mtx` -- activity labels
* `folding_hier_0.6.npy` -- the fold assignment of the compounds

They were kept here as `data.tar.gz` (65 MB), which is too large for the repository and was removed. It is still in the history; to restore it, run from the repository root in Git Bash:

```
git show 0a940d9:PYTHON/drug_discovery/data/data.tar.gz > python/drug_discovery/data/data.tar.gz
tar xvfz python/drug_discovery/data/data.tar.gz -C python/drug_discovery/data
```
