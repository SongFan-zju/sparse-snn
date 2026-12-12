# CIFAR-100 · Group Neuron and signed ECL

All scores use single-pass Top-1 accuracy on the official 10,000-image test set. Each epoch uses all 50,000 training images. All students use seed 2026100321, BF16, cross-entropy and distillation. The student initialization differs between the two experiments, so their scores do not isolate the effect of changing the neuron.

## ResNet-18 trained from random initialization

[Signed ECL test curve](ecl_scratch.csv) · [Training code and method notes](../../../../experiments/surrogate_capture/GROUP_NEURON.zh-CN.md)

The four-step student used the first-moment Full J, a fixed threshold of 2 at 17 sites, and a frozen pretrained ResNet-18 teacher. The student has no QCFS source, so L is undefined. The batch size was 768. The loss used a KD weight of 0.5 and temperature 2.

| Epoch | 160 | 170 | 180 | 190 | 200 |
|---|---:|---:|---:|---:|---:|
| Test Top-1 (%) | 78.46 | 78.34 | 78.60 | 78.66 | 78.58 |

The 40-epoch continuation used cosine decay from 0.004 to 0.0001. The final gain was 0.12 percentage points. The highest observed test score came at epoch 190.

## Group Neuron fine-tuning

[All 12 epoch-160 comparisons](gn_160.csv) · [All matched test epochs](gn_epochs.csv) · [ResNet-20 at L=2, T=4](gn_r20_l2_t4.csv)

The GN experiments use a four-member group and its own cumulative-count Jacobian. L describes the QCFS source. Each comparison uses the same source, frozen teacher, batch size and training schedule across methods. Full J led at epoch 160 in 4 of the 12 configurations. For the nine configurations outside L=4, T=4, it led at one or more recorded epochs in eight cases. The latter statistic includes intermediate test scores and is exploratory.

Each row compares the methods evaluated at that epoch. The delta is Full J minus the best available control in percentage points. Empty cells indicate unavailable scores. All 12 configurations included Sigmoid, DSpike and AdaLi at epoch 160. Only L=4, T=4 included Triangular and ATan. The L=4, T=4 continuation to epoch 200 compared Full J, DSpike and AdaLi only.

### ResNet-20 at L=2, T=4

| Epoch | Full J | Sigmoid | DSpike | AdaLi | Delta (pp) |
|---:|---:|---:|---:|---:|---:|
| 160 | 66.42 | 65.08 | 66.72 | 66.97 | −0.55 |
| 200 | 66.44 | 65.43 | 66.53 | 66.85 | −0.41 |
| 210 | 66.61 | 65.01 | 66.48 | 66.79 | −0.18 |
| 220 | 66.47 | 65.11 | 66.63 | 66.14 | −0.16 |
| 230 | 66.41 | 65.08 | 66.55 | 66.85 | −0.44 |
| 240 | 66.30 | 65.26 | 66.56 | 66.56 | −0.26 |

All four methods continued from their respective checkpoints. Epochs 161–200 used a fixed learning rate of 0.0001. Epochs 201–240 used cosine decay from 0.0004 to 0.00001. AdaLi kept its original terminal window. Full J never led all controls at a shared evaluation.

## Diagonal curvature on GN ResNet-18 at L=4, T=4

[Curvature comparisons](curvature.csv) distinguish two experiments. Training from the same QCFS source gave 81.37% with the correction and 81.52% with Full J at epoch 160. The 81.83% curvature score at epoch 150 has no matching Full J evaluation. In a separate experiment, both methods started from the same epoch-200 Full J checkpoint. At epoch 220 they scored 81.26% with the correction and 81.25% without it.

## Evidence

[Stage endpoints and observed peaks](stages.csv) · [Official test measurements](evaluations.csv) · [Packed configurations, summaries and selected tests](../../evidence_packed/cifar100_gn_ecl_20261212.jsonl)

Each stage records its actual first and last epoch. A peak is the highest recorded official test accuracy within that stage, with the earliest epoch used for ties. For matching records, append `/config.json`, `/summary.json` or `/test_epochN.json` to the run identifier and look up the resulting source in [the manifest](../../FILE_MANIFEST.json). The pack contains the terminal and peak test records for every stage. The evaluation CSV includes intermediate checkpoint and source test hashes. Weights and raw training logs remain local.
