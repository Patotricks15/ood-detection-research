# Out-of-Distribution Detection on CIFAR-10 and SVHN

An independent, exploratory research pilot using public data. Results are specific to the setup below and are not general conclusions.

## Research question

Do maximum softmax and negative energy distinguish in-distribution images from OOD digits?

## Method

Train a CIFAR-10 CNN on 3,400 images. Evaluate 800 CIFAR-10 test images as ID and 800 SVHN test images as OOD. Compare maximum softmax with log-sum-exp of logits, equivalent to negative energy at temperature 1. Set each acceptance threshold at the fifth percentile of 600 ID validation scores, without using OOD labels.

**Public data:** [CIFAR-10](https://huggingface.co/datasets/uoft-cs/cifar10) and [SVHN cropped digits](https://huggingface.co/datasets/ufldl-stanford/svhn). Consult the original licenses before reuse.

## Results

AUROC is **0.568** for maximum softmax and **0.570** for negative energy, compared with 0.5 for chance. At the selected thresholds, OOD acceptance rates are **85.75%** and **95.63%**, respectively.

![Study results](results/24-ood-detection/figure.png)

[Full numerical results](results/24-ood-detection/summary.json)

## Limitations

The underlying classifier achieves only 28% clean ID test accuracy, and OOD separation is weak. AUPR depends on prevalence; the evaluation uses equally sized ID and OOD samples. One model, one seed and one dataset pair cannot support general conclusions.

## Reproduce

Use Python 3.12 and a CPU environment. Data files and model weights are not included. The downloader validates SHA-256 checksums; if an upstream file changes, it fails rather than silently accepting different data.

```bash
python -m pip install -r requirements.txt
python download_data.py
python -m unittest -v
```

Re-run into a new output directory; existing results are never overwritten:

```bash
python study.py --output reproductions
```

Default seed: 2026; 10 training epochs, 3 CPU threads. The JSON file records the measured conditions. Minor numerical differences across hardware or dependency versions are possible.

## Reference

[Hendrycks and Gimpel, A Baseline for Detecting Misclassified and Out-of-Distribution Examples](https://arxiv.org/abs/1610.02136), 2017; [Liu et al., Energy-based Out-of-distribution Detection](https://arxiv.org/abs/2010.03759), 2020.
