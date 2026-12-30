# Out-of-distribution detection on CIFAR-10

This is a small, CPU-only empirical study, not a claim about production OOD
detection. It extends an earlier pilot without replacing its
[results](results/24-ood-detection/summary.json) or [code](study.py).

## Question and design

How do maximum softmax probability and negative energy compare at detecting
non-CIFAR images? We train five independently initialized instances of the
same small CNN and evaluate both scores on identical held-out examples.

* **ID:** stratified samples of CIFAR-10: 3,400 training, 600 validation,
  and 800 test images. The train and validation subsets are split from the
  4,000-example sample of the official training file; the test sample comes
  from the official test file. Sampling and split seed: 2026.
* **OOD:** 800 stratified SVHN cropped-digit test images, and 800 artificial
  RGB images with independent uniform integer pixels in [0, 255]. These are
  two different shifts, not representative of all real-world OOD inputs.
* Five model/shuffle seeds: 11, 23, 37, 53, 71; ten epochs each, Adam at
  0.001, batch size 128. No augmentation or OOD data is used for training or
  threshold selection.
* Both scores are **higher for ID**. Negative energy is log-sum-exp of logits
  at temperature 1; maximum softmax is the largest class probability.
  The acceptance threshold is the fifth percentile of ID validation scores,
  computed separately for each model and score. This targets, but does not
  guarantee, 95% ID acceptance on new samples.
* AUROC uses ID as the positive class. AUPR is also ID-positive and uses a
  balanced ID/OOD test mixture; it changes with prevalence. JSON additionally
  reports test ID and OOD acceptance rates at the validation threshold.
  Paired, stratified 1,000-resample bootstrap intervals compare energy minus
  softmax AUROC **within each fitted model**, resampling ID and OOD test
  examples independently and using the same indices for both scores.

## Results

Across five seeds, CIFAR-10 test accuracy ranged from **25.6% to 31.0%**.
The table gives the mean across models, with the observed range in
parentheses; these are not confidence intervals.

| OOD set | Score | ID-positive AUROC | OOD acceptance |
|---|---|---:|---:|
| SVHN | Max softmax | 0.451 (0.397–0.542) | 92.4% (88.9–95.5%) |
| SVHN | Negative energy | 0.495 (0.438–0.623) | 95.6% (82.8–100.0%) |
| Uniform noise | Max softmax | 0.114 (0.001–0.496) | 100.0% (all seeds) |
| Uniform noise | Negative energy | 0.056 (0.000–0.269) | 100.0% (all seeds) |

These weak classifiers frequently assigned noise higher ID scores than
test CIFAR images. The SVHN means are near or below the 0.5 random-ranking
reference; results vary substantially by training seed. These outcomes
do not establish that either score is generally ineffective.

See [per-run estimates and bootstrap intervals](results/expanded/summary.json)
and [per-example scores and predictions](results/expanded/scores.npz).
The upper panels show ROC curves for each fitted model. The lower panels
show OOD acceptance at the validation threshold (points: models; bars: means).

![ROC curves and threshold acceptance](results/expanded/comparison.png)

The original pilot reported SVHN AUROC 0.568 (softmax) and 0.570 (energy)
for one trained model, with OOD acceptance 85.75% and 95.63%, respectively.
Its results remain separately available and should not be pooled as an
independent sixth run: the datasets and protocol overlap.

## Limitations

Five model seeds vary training randomness but share the same sampled data and
validation/test split. Bootstrap intervals quantify finite test-sample
uncertainty conditional on each trained model, not dataset choice, training
set sampling, architecture, or all sources of uncertainty. Multiple comparisons
are exploratory; no multiplicity correction or causal claim is made.
The CNN is small and weak compared with modern pretrained classifiers.
SVHN differs in semantics and visual appearance, while independent pixel noise
is a particularly artificial shift; neither establishes performance on
natural near-OOD examples. There is no OOD-based hyperparameter selection, but
the reported targets and methods were explored rather than preregistered.
Scores are not calibrated OOD probabilities, and practical prevalence and
costs can make these metrics misleading. CPU/library/hardware differences
may cause small numerical deviations.

## Reproduce

Python 3.12 and the versions in [requirements.txt](requirements.txt) were used;
the exact runtime versions and file hashes are recorded in the results. Input
files and trained weights are not committed. Place the checksum-matching
`cifar-train.parquet`, `cifar-test.parquet`, and `svhn-test.parquet` files in
`data/`. The optional `python download_data.py` fetches the public dataset
parquet files if absent and verifies hashes. Review the
[CIFAR-10](https://huggingface.co/datasets/uoft-cs/cifar10) and
[SVHN](https://huggingface.co/datasets/ufldl-stanford/svhn) dataset terms
before use.

From the repository root, using an environment with the listed dependencies:

```bash
python -m unittest -v
python verify_results.py results/expanded
OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 NUMEXPR_NUM_THREADS=3 \
  python expanded_study.py --threads 3 --output reproductions/expanded
```

The study refuses a nonempty output directory. The verification command
recalculates the saved point estimates from the published score arrays; it
does not retrain models or independently verify the input provenance.
The pilot can be reproduced separately with `python study.py --output
reproductions/pilot`. On a shared machine, serialize training with an
appropriate shared lock. Neither data acquisition nor dependency installation
was needed for the published expansion.

## References

* Hendrycks and Gimpel, [A Baseline for Detecting Misclassified and
  Out-of-Distribution Examples](https://arxiv.org/abs/1610.02136), 2017.
* Liu et al., [Energy-based Out-of-distribution
  Detection](https://arxiv.org/abs/2010.03759), 2020.
