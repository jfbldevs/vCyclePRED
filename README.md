# vCyclePRED

**vCyclePRED** is a protein language model-based framework for predicting viral
proteins associated with host cell-cycle modulation from amino acid sequences.

This repository currently provides the reproducibility package for the study,
including the final sequence dataset and minimal scripts for ESM2 embedding
calculation and binary classifier evaluation.

## Repository Contents

```text
study_reproducibility/
├── README.md
├── sequences/
│   ├── positive_cell_cycle_modulation_254.fasta
│   ├── positive_manifest_90nr.csv
│   ├── negative_viral_background_254.fasta
│   └── negative_manifest_90nr.csv
└── scripts/
    ├── compute_esm2_embeddings.py
    └── evaluate_classifiers.py
```

## Dataset

The released dataset contains 508 reviewed viral proteins:

- 254 positive proteins associated with host cell-cycle modulation
- 254 conservatively selected viral background proteins
- 90% sequence-identity redundancy filtering
- Binary labels: negative = 0, positive = 1

## Minimal Workflow

```bash
cd study_reproducibility
```

Compute ESM2 embeddings:

```bash
python3.11 scripts/compute_esm2_embeddings.py \
  --model-size 650M \
  --device auto
```

Evaluate the classifiers:

```bash
python3.11 scripts/evaluate_classifiers.py \
  --embedding-dir embeddings/esm2_650M_binary_90nr \
  --output-dir results/esm2_650M_classification \
  --validation both
```

The evaluation follows the manuscript design: a fixed stratified 80/20
train/test split, CV-10 and LOOCV only on the training set, and final
independent testing on the held-out 20%.

## Requirements

The scripts were prepared for Python 3.11. Main dependencies:

```bash
pip install numpy scikit-learn torch fair-esm
```

The 15B ESM2 model requires substantial computational resources.

## License

License information will be added with the final public release.

## Citation

Citation details will be added after publication.

