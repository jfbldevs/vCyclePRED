# vCyclePRED Reproducibility Package

This folder contains the final sequence set and minimal scripts needed to
reproduce the embedding calculation and machine-learning evaluation used in the
vCyclePRED study.

## Contents

```text
study_reproducibility/
├── README.md
├── sequences/
│   ├── negative_viral_background_254.fasta
│   ├── negative_manifest_90nr.csv
│   ├── positive_cell_cycle_modulation_254.fasta
│   └── positive_manifest_90nr.csv
└── scripts/
    ├── compute_esm2_embeddings.py
    └── evaluate_classifiers.py
```

## Dataset

The binary dataset contains 508 reviewed viral proteins:

- Positive class: 254 viral proteins associated with host cell-cycle modulation.
- Negative class: 254 conservatively selected viral background proteins.
- Redundancy control: 90% sequence-identity filtering.
- Class encoding: negative = 0, positive = 1.

The FASTA files in `sequences/` are the final sequences used for the study. The
manifest files provide traceability for the selected representatives.

## Environment

The scripts were prepared for Python 3.11. Required packages:

```bash
pip install numpy scikit-learn torch fair-esm
```

The ESM2 models are loaded through the `fair-esm` package. The 15B model requires
substantial memory and should be run only on suitable hardware.

## 1. Compute ESM2 embeddings

Run commands from inside this folder:

```bash
cd study_reproducibility
```

ESM2-650M:

```bash
python3.11 scripts/compute_esm2_embeddings.py \
  --model-size 650M \
  --device auto
```

ESM2-3B:

```bash
python3.11 scripts/compute_esm2_embeddings.py \
  --model-size 3B \
  --device auto
```

ESM2-15B:

```bash
python3.11 scripts/compute_esm2_embeddings.py \
  --model-size 15B \
  --device auto \
  --max-tokens-per-batch 1024
```

Each run writes an embedding directory such as:

```text
embeddings/esm2_650M_binary_90nr/
├── binary_X.npy
├── binary_y.npy
├── binary_labels.csv
├── binary_metadata.json
├── negative_embeddings.npy
└── positive_embeddings.npy
```

Per-sequence embeddings are cached under `per_sequence_cache/`, allowing
interrupted runs to be resumed without recomputing completed records.

## 2. Evaluate classifiers

The evaluation script implements the manuscript design:

- Fixed stratified 80/20 training/test split.
- CV-10 and LOOCV are performed only on the 80% training split.
- The independent 20% test set is evaluated after fitting each algorithm on the
  full training split.

Example for ESM2-650M:

```bash
python3.11 scripts/evaluate_classifiers.py \
  --embedding-dir embeddings/esm2_650M_binary_90nr \
  --output-dir results/esm2_650M_classification \
  --validation both
```

Example for ESM2-3B:

```bash
python3.11 scripts/evaluate_classifiers.py \
  --embedding-dir embeddings/esm2_3B_binary_90nr \
  --output-dir results/esm2_3B_classification \
  --validation both
```

Example for ESM2-15B:

```bash
python3.11 scripts/evaluate_classifiers.py \
  --embedding-dir embeddings/esm2_15B_binary_90nr \
  --output-dir results/esm2_15B_classification \
  --validation both
```

The evaluated algorithms are:

- Logistic regression
- Linear SVM
- RBF SVM
- Random forest
- Extra Trees
- Histogram-based gradient boosting
- k-nearest neighbors
- Multilayer perceptron

Output files:

```text
summary.csv       # training-validation and independent-test metrics
predictions.csv   # out-of-fold training predictions and test predictions
run_config.json   # run parameters and embedding metadata
```

The main metrics reported are accuracy, recall, precision, F1 score, MCC, and
ROC-AUC.

## License

This reproducibility package is released under the MIT License. See the
repository-level `LICENSE` file.

## Notes

To reproduce only one validation type, set `--validation cv10` or
`--validation loocv`. To run a subset of algorithms, repeat `--algorithm`, for
example:

```bash
python3.11 scripts/evaluate_classifiers.py \
  --embedding-dir embeddings/esm2_650M_binary_90nr \
  --output-dir results/esm2_650M_extra_trees_only \
  --validation cv10 \
  --algorithm extra_trees
```
