# Experiment results and reproducibility evidence

`RESULTS_TABLE.csv` and `RESULTS_TABLE.json` separate QCFS source ANN, direct unsigned QCFS, direct signed ECL, triangular fine-tuning and the new gradient. Null means unavailable or not run. Each row identifies its reported epoch. The CIFAR-100 ResNet18 L=4/T=4 row uses an explicitly test-selected checkpoint. The tables retain negative and tied comparisons. Published-paper references remain separate in source comparison evidence. The standard CIFAR-100 ResNet18 and Fast-SNN's three-stage ResNet18 use separate architectures.

Completed and pending endpoints are recorded in the result tables and PENDING.json.

CIFAR-100 uses the official 10,000-image test set. ImageNet-1K and Tiny-ImageNet-200 use their official labeled validation sets of 50,000 and 10,000 images, respectively. CIFAR10-DVS uses a fixed local 9,000/1,000 split and DVS128 Gesture uses the official `trials_to_train/test` split. VOC2007 uses its official 4,952-image test set and 11-point AP50. Local MOT16 tracking results use HOTA for ViStream and AO for DiMP. ViStream's truncated ResNet50 is a historical supplementary result.

`evidence_packed/` contains one UTF-8 JSONL file per logical experiment group, plus shared configs and independent checks. Each line is an object with `path` (the original logical exported filename), `sha256` (SHA256 of the exact UTF-8 `text` bytes), and `text` (the complete exported file). Each included epoch history preserves its intermediate results. The endpoint tables and final assessments record completion.

To retrieve a file, find its entry in `FILE_MANIFEST.json`, read the JSONL container at `bundle_path`, and select the line whose `path` equals `record_path`. Decode `text` as UTF-8. Its SHA256 must equal `content_sha256`; the container SHA256 must equal `bundle_sha256`. Each manifest entry also preserves the original raw `source_sha256`, source identifier, category and prior text-normalization details. Repeated identical exported files can share one record. Packing changes no numeric evidence or raw source hashes.

`IMPLEMENTATION_VARIANTS.json` records actual closed-formT2, horizon-recurrence, nativeFast-SNN and bounded historical variants, forward definitions and code SHA evidence. Coincident-boundary tie conventions can differ; uniform-phase and M3 variants are not relabeled as the current method. `HASH_EVIDENCE.json` preserves recorded source/checkpoint/split hashes. `splits/` preserves all DVS membership and interval labels plus original manifest hashes; Tiny uses official split metadata and its full-manifest hash. Model/data bytes and per-frame predictions are excluded.

`VALIDATION.json` records the CPU packing checks. `BUNDLE_FILES.json` records hashes of all public files except itself. This handoff contains result evidence and does not require the original workstation directory to read.

## CIFAR-100 Group Neuron and signed ECL from random initialization

[Experiment summary](supplements/cifar100_gn_ecl/README.md) · [GN at epoch 160](supplements/cifar100_gn_ecl/gn_160.csv) · [ResNet-20 continuation](supplements/cifar100_gn_ecl/gn_r20_l2_t4.csv) · [ECL training curve](supplements/cifar100_gn_ecl/ecl_scratch.csv) · [Curvature comparisons](supplements/cifar100_gn_ecl/curvature.csv)

The randomly initialized four-step signed ECL ResNet-18 reached 78.58% at epoch 200 and peaked at 78.66% at epoch 190. In the separate GN fine-tuning study, ResNet-20 at L=2, T=4 reached 66.30% with Full J at epoch 240. DSpike and AdaLi tied at 66.56%. These supplemental experiments have their own initialization and forward rules.

## CIFAR-100 ResNet18 at L=4

All four arms fine-tuned for 160 epochs with CE+KD on the same 50,000 training images and evaluated on the official 10,000-image test set. The shared QCFS ANN reached 78.92%. At T=4, the primary result uses epoch 140, selected after training as full J's highest observed official test accuracy. Its triangular comparison uses the same epoch. The fixed-budget comparison at epoch 160 is included for both arms.

| T | Evaluation epoch | Direct ECL | Triangular | Full J | J − triangular (pp) |
|---:|---|---:|---:|---:|---:|
| 2 | 160, fixed endpoint | 70.47 | 77.39 | **78.71** | +1.32 |
| 4 | 140, primary reported checkpoint | 78.68 | 80.31 | **80.76** | +0.45 |
| 4 | 160, fixed endpoint | 78.68 | 80.34 | **80.44** | +0.10 |

The highest observed triangular accuracies were 77.44% at epoch 100 for T=2 and 80.34% at epoch 160 for T=4. The reported full-J checkpoints scored 78.71% and 80.76% at T=2 and T=4, respectively.

[Reported checkpoints, fixed endpoints and observed maxima](supplements/cifar100_r18_l4/results.csv) · [Training histories and official evaluations](evidence_packed/cifar100_r18_l4_20261201.jsonl)

## ImageNet-1K

Top-1 accuracy (%) on the official 50,000-image validation set. The triangular and full-J endpoints use 10 epochs of cross-entropy fine-tuning from a common QCFS checkpoint, with 12,811,670 training image presentations per arm. A dash indicates a direct-conversion-only configuration. The initial ANN scores were 77.464% for ResNet34 and 73.370% for VGG16.

| Backbone | L | T | QCFS ANN | Direct ECL | Triangular | Full J | J − triangular (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|
| ResNet34 | 2 | 2 | 67.158 | 56.152 | 47.178 | **65.494** | +18.316 |
| ResNet34 | 2 | 4 | 67.158 | 61.684 | — | — | — |
| ResNet34 | 4 | 2 | 72.248 | 13.760 | — | — | — |
| ResNet34 | 4 | 4 | 72.248 | 60.430 | 48.622 | **71.900** | +23.278 |
| VGG16 | 2 | 2 | 71.628 | 69.566 | 70.886 | **71.404** | +0.518 |
| VGG16 | 2 | 4 | 71.628 | 67.140 | — | — | — |
| VGG16 | 4 | 2 | 73.448 | 59.810 | — | — | — |
| VGG16 | 4 | 4 | 73.448 | 73.026 | 72.976 | **73.494** | +0.518 |

The ResNet34 triangular runs declined during fine-tuning. Relative to direct ECL, full J gained 9.342 pp at L=2/T=2 and 11.470 pp at L=4/T=4. The ImageNet ATan evidence covers backend timing only.

[All eight configurations](supplements/results_20261201/imagenet1k.csv) · [Configurations, histories, endpoint tests and timing](evidence_packed/imagenet1k_20261201.jsonl)

## ImageNet-1K Full J summary for ResNet-34 and VGG-16

Top-1 accuracy (%) at 224×224 on all 50,000 official validation images. The table uses one membrane state per activation and one inference pass per image. Direct ECL and Full J share the QCFS source within each row. A dash marks an unrecorded same-source direct result. The CSV also retains historical L=8, T=4 runs from earlier QCFS sources.

| Backbone | L | T | QCFS ANN | Direct ECL | Full J | Δ vs. direct (pp) | Endpoint |
|---|---:|---:|---:|---:|---:|---:|---|
| ResNet-34 | 2 | 2 | 67.158 | 56.152 | 65.494 | +9.342 | Fixed epoch 10 |
| ResNet-34 | 4 | 2 | 72.102 | 10.874 | 60.384 | +49.510 | Epoch 12, warm-started from T=4 |
| ResNet-34 | 4 | 4 | 72.102 | 62.136 | 72.550 | +10.414 | Epoch 4 of EMA continuation |
| ResNet-34 | 8 | 2 | 74.598 | 6.834 | 61.802 | +54.968 | Epoch 12 before stop |
| ResNet-34 | 8 | 4 | 75.364 | 57.442 | 72.472 | +15.030 | Fixed epoch 4, CE+KD |
| ResNet-34 | 8 | 8 | 75.364 | 72.192 | 75.770 | +3.578 | Weight average and classifier-bias calibration |
| VGG-16 | 2 | 2 | 71.628 | 69.566 | 71.404 | +1.838 | Fixed epoch 10 |
| VGG-16 | 4 | 2 | 73.448 | 59.810 | 71.180 | +11.370 | Best evaluated epoch 10 |
| VGG-16 | 4 | 4 | 73.448 | 73.026 | 73.494 | +0.468 | Fixed epoch 10 |
| VGG-16 | 8 | 2 | 73.518 | — | 71.332 | — | Epoch 4 before stop |
| VGG-16 | 8 | 4 | 73.518 | — | 73.122 | — | Epoch 4 before stop |
| VGG-16 | 8 | 8 | 74.022 | 74.048 | 74.188 | +0.140 | Epoch 2, classifier-only |

At L=8 and T=8, the original CE+KD runs reached 75.520% for ResNet-34 after four epochs and 73.292% for VGG-16 after one epoch. The ResNet-34 weight average scored 75.720% before class-frequency bias calibration. The VGG-16 74.188% result used top-1 margin and KD with frozen convolutional features. The CSV also records grouped ResNet-34 results and the 288-pixel evaluation.

[Results CSV](supplements/imagenet_full_j_r34_vgg16/results.csv) · [Checkpoint and evaluation provenance](supplements/imagenet_full_j_r34_vgg16/comparison.json) · [Packed validation records](evidence_packed/imagenet_full_j_r34_vgg16_20261211.jsonl)

## ImageNet-1K ResNet-34 follow-up at L=8

At T=4, Full J with CE+KD reached **72.472%** after four full epochs. The same QCFS source scored 75.364% as an ANN and 57.442% under direct signed ECL. Official validation scored 71.408% at epoch 1, 71.550% at epoch 2 and 72.472% at epoch 4.

The three T=8 arms started from the same **75.770%** SNN checkpoint and each processed 2,562,334 training image presentations over two epochs. Training image order hashes and optimizer update counts match across the arms. The original Full J control led at both official evaluations. Both training-only variants applied their losses after the last residual additions of stages 3 and 4. All scores use one 224×224 inference on each of the 50,000 official validation images.

| T=8 continuation | Epoch 1 Top-1 (%) | Epoch 2 Top-1 (%) | Final Δ vs. control (pp) |
|---|---:|---:|---:|
| Full J control | 75.384 | **75.572** | 0.000 |
| Prefix spike-count supervision | 75.338 | 75.480 | −0.092 |
| Prefix supervision and zero-sum current redistribution | 75.296 | 75.348 | −0.224 |

[All nine official evaluations](supplements/imagenet_r34_l8_followup/results.csv) · [Protocols and comparison data](supplements/imagenet_r34_l8_followup/comparison.json) · [Packed evidence and complete epoch histories](evidence_packed/imagenet_r34_l8_followup_20261211.jsonl)

## ImageNet-1K ResNet-34 follow-up at L=4

All rows in this follow-up use the 50,000-image official validation set. The grouped runs use the 73.398% channel-wise QCFS source. The single-state EMA and resolution follow-ups use the 72.102% source listed above. The single-state and grouped neurons use one shared-backbone inference per image.

| Configuration | T | Validation crop | Membrane states | Top-1 (%) | Stage |
|---|---:|---:|---:|---:|---|
| Standard signed ECL from the 73.398% source | 2 | 224 | 1 | 29.188 | Direct conversion |
| Standard signed ECL from the 73.398% source | 4 | 224 | 1 | 64.284 | Direct conversion |
| Standard full J with EMA | 4 | 224 | 1 | 72.550 | Evaluated EMA at epoch 4 |
| Four-phase grouped conversion | 2 | 224 | 4 | 74.606 | Direct conversion |
| Four-phase grouped full J | 2 | 224 | 4 | 74.868 | Evaluated at epoch 8 |
| Four-phase grouped conversion | 4 | 224 | 4 | 74.484 | Direct conversion |
| Four-phase grouped full J | 4 | 224 | 4 | 74.632 | Best verified checkpoint at epoch 2 before stopping |
| Standard full J, resolution re-evaluation | 4 | 288 | 1 | 74.642 | Same epoch-12 checkpoint scored 72.302% at 224 |

The four-phase grouped SNN uses initial threshold fractions 0.125, 0.375, 0.625 and 0.875. The grouped full-J refinements use CE and distillation with a shared backbone, updating layer4 and the classifier after the first epoch at T=2, and layer3, layer4 and the classifier at T=4. The grouped T=4 run was stopped during epoch 4 and its last completed official evaluation was epoch 2. The supplemental table also includes eight-state inference probes and the stopped alternative QCFS source.

[Normalized follow-up data](supplements/imagenet_r34_l4_followup/results.csv) · [Protocols and checkpoint identifiers](supplements/imagenet_r34_l4_followup/comparison.json) · [Packed official evaluations](evidence_packed/imagenet_r34_l4_followup_20261205.jsonl)

<!-- imagenet-vgg-l4t2-start -->
## ImageNet-1K VGG-16 at L=4, T=2 with Full J and CE+KD

The 224px signed ECL model starts from the same 73.448% QCFS source. Direct conversion scored 59.810% Top-1 and Full J with CE+KD scored 71.180% at epoch 10 on the official 50,000-image validation set. The best measured checkpoint scored 71.180% at epoch 10. This run uses a frozen ResNet-34 teacher. The existing paired ImageNet runs use cross-entropy.

[Results CSV](supplements/imagenet_vgg16_l4t2_j/results.csv) · [Protocol and checkpoint identifiers](supplements/imagenet_vgg16_l4t2_j/comparison.json) · [Packed evaluations](evidence_packed/imagenet_vgg16_l4t2_j_20261205.jsonl)
<!-- imagenet-vgg-l4t2-end -->

## CIFAR-100 results updated 2026-12-01

Top-1 accuracy (%) on the official 10,000-image test set. Each ResNet20 pair shares the QCFS checkpoint, full 50,000-image training set and CE+KD loss for 160 epochs. The previous L=4 CE-only pairs remain in the evidence. The VGG16 and ResNet18 CE+KD runs are compared here with published numbers under their respective protocols.

| Backbone | L | T | QCFS ANN | Direct ECL | Triangular | Full J | J − triangular (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|
| ResNet20 | 4 | 2 | 65.57 | 47.17 | 59.60 | **59.87** | +0.27 |
| ResNet20 | 4 | 4 | 65.57 | 60.19 | **65.47** | 65.29 | −0.18 |
| ResNet20 | 8 | 2 | 67.04 | 33.14 | 59.84 | **60.12** | +0.28 |
| ResNet20 | 8 | 4 | 67.04 | 56.51 | 64.84 | **65.70** | +0.86 |

At L=8, full J scored 60.12% and 65.70% for T=2 and T=4, respectively, versus 64.91% and 65.35% reported by CS-QCFS. Continuing J alone to epoch 180 and then epoch 200 gave 60.46% and 59.73% at T=2, and 65.08% and 65.04% at T=4. The matched table uses epoch 160 for both arms.

The selected ResNet20 L=4 QCFS source reached 65.57%. Three other source trials reached 54.57% with the initial distillation recipe, 64.55% with an auxiliary static T=2 objective, and 60.00% with an auxiliary hard T=2 objective. Their source and conversion measurements are in the training evidence.

| Backbone | L | T | CE+KD stage | Full J | Published reference | Difference (pp) |
|---|---:|---:|---|---:|---:|---:|
| VGG16 | 4 | 2 | 160 epochs from QCFS | 76.75 | CS-QCFS 76.56 | +0.19 |
| ResNet18 | 2 | 2 | 80 additional epochs from 78.13% | 78.71 | Xia BPTT 78.52 | +0.19 |

The ResNet18 continuation reached 78.90% at epoch 60. The earlier ResNet18 L=2/T=4 result of 80.18% used the historical recursive uniform-phase gradient, with 79.34% for its matched triangular control. A re-evaluation of its exact QCFS source gave 77.13%, and its direct ECL result was 78.96%. The 77.47% source in the T=2 row belongs to a later checkpoint.

[Current, continuation and historical endpoints](supplements/results_20261201/cifar100.csv) · [Source trials, checkpoint hashes and training histories](evidence_packed/cifar100_20261201.jsonl) · [Xia et al., Table 4](https://doi.org/10.1016/j.neucom.2026.132604)

### Best observed accuracy during training

The [accuracy peaks CSV](supplements/results_20261201/accuracy_peaks.csv) lists the highest evaluated Top-1 before each run's last evaluation, the overall observed maximum, and the epoch of each value for 29 ImageNet-1K and CIFAR-100 training histories. Every peak is backed by an official test or validation result. The L=4 ResNet18 peaks are in its supplement above.

| Dataset | Configuration and method | Best observed Top-1 | Epoch | Last evaluation |
|---|---|---:|---:|---:|
| ImageNet-1K | ResNet34 L=2/T=2, triangular | 56.696% | 2 | 47.178% |
| ImageNet-1K | ResNet34 L=4/T=4, triangular | 60.206% | 1 | 48.622% |
| CIFAR-100 | ResNet18 L=2/T=2, full J | 78.90% | 60 of the continuation | 78.71% |
| CIFAR-100 | ResNet20 L=8/T=2, full J | 60.46% | 180 | 59.73% |

Both ImageNet-1K ResNet34 full-J runs reached their highest evaluated accuracy at epoch 10. Comparing the observed maxima from each method gives +8.798 pp at L=2/T=2 and +11.694 pp at L=4/T=4. The maxima come from different epochs.

## CIFAR100 T=4 table supplement

Each pair uses the same QCFS source, the fixed training split of 42,000 images and 160 fine-tuning epochs. Accuracy is Top-1 (%) on the official 10,000-image test set at epoch 160.

| Backbone | L | Direct ECL | Triangular BPTT | Full J | J − triangular (pp) |
|---|---:|---:|---:|---:|---:|
| ResNet34 | 2 | 77.62 | 79.23 | **80.31** | +1.08 |
| ResNet34 | 4 | 78.03 | 79.05 | **80.50** | +1.45 |
| VGG16 | 2 | 76.24 | 76.33 | **77.29** | +0.96 |
| VGG16 | 4 | 76.56 | 76.63 | **77.47** | +0.84 |

[Updated results table](RESULTS_TABLE.csv) · [Configurations, checkpoint hashes, endpoint tests and epoch histories](evidence_packed/table1_completion_20261126.jsonl)

## CIFAR-100 Dspike and AdaLi controls

Each backbone shares its (L=4) QCFS checkpoint, teacher, signed ECL forward, and fixed seed across the three arms. All arms use CE+KD for 160 epochs on the 50,000-image training set. The primary comparison uses each arm's epoch-160 accuracy on the official 10,000-image test set.

| Backbone | L | T | Full J (%) | Dspike (%) | AdaLi (%) | J − Dspike (pp) | J − AdaLi (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|
| ResNet-18 | 4 | 4 | **80.44** | 79.89 | 80.41 | +0.55 | +0.03 |
| ResNet-20 | 4 | 4 | **65.29** | 64.62 | 64.90 | +0.67 | +0.39 |
| VGG-16 | 4 | 2 | **76.75** | 73.70 | 76.31 | +3.05 | +0.44 |

ResNet-18 full J reached 80.76% at epoch 140. The table uses its 80.44% fixed-budget endpoint, which is three test images ahead of AdaLi. The supplement records each arm's highest observed checkpoint and the 160-epoch endpoint.

[Endpoint and peak CSV](ablations/dspike_adali/results.csv) · [Provenance and per-epoch tests](ablations/dspike_adali/evidence.json) · [Packed raw run records](evidence_packed/cifar100_dspike_adali_20261205.jsonl)

<!-- matched-r18-l2t4-start -->
## CIFAR-100 ResNet-18 at L=2, T=4 with matched BF16 fine-tuning

The runs share the QCFS checkpoint with 77.47% ANN Top-1, frozen teacher, signed ECL forward, and fixed seed. Each recipe uses BF16 CE+KD, batch size 1024, and all 50,000 training images for 160 epochs. The table reports epoch-160 accuracy on the official 10,000-image test set. The supplement records the highest measured official test checkpoints as well.

| Full J (%) | Dspike (%) | AdaLi (%) |
|---:|---:|---:|
| 80.93 | 79.92 | 80.51 |

At the matched endpoint, full J − Dspike is +1.01 pp and full J − AdaLi is +0.42 pp.

[Results CSV](supplements/cifar100_r18_l2t4_matched/results.csv) · [Comparison and provenance](supplements/cifar100_r18_l2t4_matched/comparison.json) · [AdaLi and Dspike trajectory Release](https://github.com/SongFan-zju/sparse-snn/releases/tag/surrogate-capture-cifar100-l2t4-20261205-bf16)
<!-- matched-r18-l2t4-end -->

<!-- vgg-l4-kd-start -->
## CIFAR-100 VGG-16 at L=4 with matched CE+KD

Fine-tuning starts from the same 76.53% QCFS source and uses the same signed ECL forward, frozen ResNet-18 teacher, CE plus 0.5 distillation loss at temperature 2, and all 50,000 training images for 160 epochs. The table uses the official 10,000-image test set.

| T | Direct | Triangular | ATan | Dspike | AdaLi | Full J |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 72.63 | 76.16 | — | 73.70 | 76.31 | 76.75 |
| 4 | 76.54 | — | — | — | — | 78.87 |

Dashes indicate cells without a completed CE+KD endpoint.

The T=4 Direct evaluation uses batch 512, matching the fine-tuned checkpoint evaluations. The historical direct evaluation at batch 256 is available in the evidence. The supplement records the highest measured checkpoints separately from the fixed endpoints.

[Results CSV](supplements/cifar100_vgg16_l4_ce_kd/results.csv) · [Protocol and checkpoint identifiers](supplements/cifar100_vgg16_l4_ce_kd/comparison.json) · [Packed evaluations](evidence_packed/cifar100_vgg16_l4_ce_kd_20261205.jsonl)
<!-- vgg-l4-kd-end -->

<!-- cifar-full-j-50k-start -->
## CIFAR-100 Full J with the complete training split

The table reports epoch-160 Top-1 on the official 10,000-image test set. Every cell uses 50,000 training images per epoch, a fixed seed, CE+KD and a single signed-ECL forward. The supplement records the source, teacher, batch size, precision and peak measured checkpoint for each run.

| Backbone | L | T=2 (%) | T=4 (%) |
|---|---:|---:|---:|
| ResNet-18 | 2 | 78.55 | 80.93 |
| ResNet-18 | 4 | 78.71 | 80.44 |
| ResNet-20 | 2 | 59.54 | 64.05 |
| ResNet-20 | 4 | 59.87 | 65.29 |
| ResNet-20 | 8 | 60.12 | 65.70 |
| ResNet-34 | 2 | 79.57 | 81.84 |
| ResNet-34 | 4 | 79.06 | 81.57 |
| VGG-16 | 2 | 76.93 | 79.02 |
| VGG-16 | 4 | 76.75 | 78.87 |

[Results CSV](supplements/cifar100_full_j_50k/results.csv) · [Recipes and provenance](supplements/cifar100_full_j_50k/comparison.json) · [Official evaluations](evidence_packed/cifar100_full_j_50k_20261206.jsonl)
<!-- cifar-full-j-50k-end -->

<!-- cifar-original-ann-start -->
### Original ReLU ANN references

| Backbone | Official test Top-1 (%) | Role in the reported conversion pipeline |
|---|---:|---|
| ResNet-18 | 80.43 | Actual initializer for the L=2 and L=4 QCFS sources |
| ResNet-20 | 68.83 | Independent public ReLU checkpoint |

The ResNet-20 L=2 and L=4 source chains begin with direct QCFS training from random initialization. The L=8 QCFS source starts from the earlier quantized L=4 weights.

[ANN reference CSV](supplements/cifar100_full_j_50k/relu_ann_references.csv) · [ANN evaluation and source provenance](supplements/cifar100_full_j_50k/relu_ann_references.json)
<!-- cifar-original-ann-end -->

<!-- r20-l4t4-tail-start -->
### ResNet-20 L=4, T=4 Full J continuation

The matched epoch-160 results remain 65.29% for Full J and 65.47% for Triangular BPTT. A 40-epoch continuation from the Full J checkpoint uses the same 50,000 training examples per epoch, teacher and CE+KD loss, with a lower LR. Its best measured checkpoint scores 65.82% at total epoch 180 (raw weights, +0.35 pp versus the original triangular endpoint).

[Continuation results](supplements/cifar100_full_j_50k/r20_l4t4_continuation.csv) · [Continuation recipe and checkpoint identifiers](supplements/cifar100_full_j_50k/r20_l4t4_continuation.json)
<!-- r20-l4t4-tail-end -->

## ATan comparison

The ATan baseline uses the standard slope $1/(1+\pi^2 z^2)$ for the threshold-normalized margin $z$, with $\alpha=2$. It uses the same signed hard forward, QCFS source, training images, fixed seed and 160 epochs as the corresponding comparison. The CSV records the actual batch and test split. [ATan definition](https://spikingjelly.readthedocs.io/zh-cn/latest/APIs/spikingjelly.activation_based.surrogate.html#spikingjelly.activation_based.surrogate.ATan)

| Dataset | Test images per configuration | Full J wins over ATan | Full J − ATan (pp) |
|---|---:|---:|---:|
| CIFAR100, official test | 10,000 | 12/12 | +0.51 to +10.96 |
| CIFAR10-DVS, fixed local test | 1,000 | 4/4 | +1.00 to +3.90 |
| DVS128 Gesture, official test | 288 | 3/4 | −0.69 to +2.43 |

On DVS128 Gesture / ResNet18 at L=4 and T=4, ATan classified 258/288 samples correctly (89.58%) and full J classified 256/288 correctly (88.89%).

[All 20 ATan results](ablations/atan/results.csv) · [Training and evaluation evidence](evidence_packed/atan_comparison_20261126.jsonl)

## DVS128 Gesture ResNet18 retraining

The follow-up updates student BN statistics on event inputs and, where indicated, uses the common QCFS ANN as a frozen teacher. The runs use T=4, the original QCFS source for each L, 160 epochs over the same 1,176 training samples, and the official 288-sample test split. The original 20 ATan comparisons retain their original recipes and endpoints.

| L | Recipe and endpoint | Full J | Control |
|---|---|---:|---:|
| 2 | Adaptive BN, CE, epoch 160 | 90.63% (261/288) | Triangular 90.63% (261/288) |
| 4 | Adaptive BN, CE, epoch 160 | 90.97% (262/288) | ATan 91.67% (264/288) |
| 4 | Adaptive BN, CE+KD, epoch 160 | 91.67% (264/288) | ATan 92.36% (266/288) |
| 4 | CE+KD rerun, unaveraged epoch 160 | 92.36% (266/288) | ATan 92.36% (266/288) |
| 4 | CE+KD rerun, predeclared epoch 101–160 weight average | 91.67% (264/288) | ATan 92.36% (266/288) |

In the rerun, unaveraged J reached 92.36% at epoch 80 versus 91.67% for ATan at the same epoch. This is an intermediate comparison. At epoch 100 and at the unaveraged epoch 160 endpoint, both scored 92.36%. The predeclared average uses a single model and scored two samples below the ATan endpoint. The saved epoch 80, 100 and 160 checkpoints and the averaged model were independently re-evaluated.

[Endpoint and intermediate results](supplements/dvs128_r18_retraining/results.csv) · [Training histories and checkpoint re-evaluations](evidence_packed/dvs128_r18_retraining_20261127.jsonl)

## DVS Full J follow-up at L=4

CIFAR10-DVS uses the SeAl-KD seed-42 split with 9,000 training samples and 1,000 held-out samples. Both backbones start from random weights for source training. DVS128 Gesture uses the official 1,176/288 split. The T=2 and T=4 inputs use identical sample membership within each dataset. All rows use 48-pixel inputs, a single signed ECL SNN forward per sample, and Full J fine-tuning with CE+KD. These follow-up runs use their own recipes and checkpoints.

| Dataset | Backbone | T | Starting SNN (%) | Best accuracy | Best epoch | Final accuracy | Final epoch |
|---|---|---:|---:|---:|---:|---:|---:|
| CIFAR10-DVS | ResNet-18 | 2 | 76.80 | **84.80%** (848/1000) | 140 | 84.80% | 160 |
| CIFAR10-DVS | ResNet-18 | 4 | 80.70 | **84.50%** (845/1000) | 160 | 84.50% | 160 |
| CIFAR10-DVS | VGG-16 | 2 | 72.30 | 83.30% (833/1000) | 80 | 83.00% | 160 |
| CIFAR10-DVS | VGG-16 | 4 | 82.40 | **84.60%** (846/1000) | 140 | 83.70% | 160 |
| DVS128 Gesture | ResNet-18 | 2 | 89.93 | 91.32% (263/288) | 60 | 90.97% | 80 |
| DVS128 Gesture | ResNet-18 | 4 | 92.36 | 92.71% (267/288) | 40 | 92.01% | 100 |
| DVS128 Gesture | VGG-16 | 2 | 83.33 | 90.97% (262/288) | 80 | 89.58% | 120 |
| DVS128 Gesture | VGG-16 | 4 | 88.89 | 92.01% (265/288) | 120 | 92.01% | 120 |

The starting score for Gesture ResNet-18 is a loaded Full J checkpoint. The other starting scores are direct signed ECL conversion. Best scores are selected from measured test checkpoints. On CIFAR10-DVS, ResNet-18 exceeds 84.20% at both fixed endpoints. VGG-16 exceeds 84.20% at its saved T=4 epoch-140 checkpoint. Its epoch-160 endpoint is 83.70%.

A separate Gesture ResNet-18 T=4 experiment averaged seven Full J checkpoints and refreshed BN statistics on the 1,176 training samples. The resulting single model scored **93.06% (268/288)**. Strictly exceeding 93.75% requires 271 correct predictions.

[Results and checkpoint hashes](supplements/dvs_full_j_targets/results.csv) · [Evaluation and configuration evidence](evidence_packed/dvs_full_j_targets_20261207.jsonl) · [Seed-42 split membership](splits/cifar10dvs_seal_seed42_membership.csv)

## DVS128 Gesture VGG-11 at L=4, T=4

The VGG-11 follows the published SLTT Gesture backbone layout. This run uses 64×64 event frames, 1,176 official training clips and all 288 official test clips. The ReLU ANN was trained from random initialization for 120 epochs, followed by 80 epochs of QCFS fitting. The two SNNs share that QCFS checkpoint and the same temporal ResNet-18 teacher, CE+KD recipe and 160-epoch budget.

| Stage or method | Accuracy (%) | Correct |
|---|---:|---:|
| ReLU ANN | 86.11 | 248/288 |
| QCFS ANN | 84.38 | 243/288 |
| Direct signed ECL | 83.33 | 240/288 |
| Triangular BPTT | 88.89 | 256/288 |
| Full J | 88.19 | 254/288 |

Full J gained 4.86 percentage points over direct signed ECL and finished 0.69 percentage points below triangular BPTT. An independent hard ECL evaluation of the saved epoch-160 Full J weights reproduced 254/288 in a single four-step inference pass per clip.

[Official test curves](supplements/dvs128_gesture_vgg11/results.csv) · [Protocol and checkpoint evidence](supplements/dvs128_gesture_vgg11/comparison.json) · [Packed epoch histories and test records](evidence_packed/dvs128_gesture_vgg11_20261211.jsonl)

## ResNet18 CE+KD on CIFAR100

Both stages use full J and standard signed ECL at L=2 and T=2, with a frozen ReLU teacher during training and updated student BN statistics. The original 42k CE recipe reached 77.23%. The first CE+KD recipe also changed the training batch and BN policy. The second stage continued from the first stage's SNN weights on all 50,000 official training images with a fresh optimizer.

| Stage | Training images per epoch | Epochs in stage | Official test Top-1 | Difference from Xia Table 4 (pp) |
|---|---:|---:|---:|---:|
| CE+KD from QCFS | 42,000 | 160 | 77.94% | −0.58 |
| CE+KD continuation | 50,000 | 120 | 78.13% | −0.39 |

The continuation reached 78.56% at epoch 100 and finished at 78.13% at the fixed epoch 120 endpoint. Xia et al. reported 78.52% for ResNet18 at T=2 under their own training and conversion protocol. [Xia et al., Table 4](https://doi.org/10.1016/j.neucom.2026.132604)

[Two fixed endpoints](supplements/r18_ce_kd/results.csv) · [Stage configurations, epoch histories and evaluation evidence](evidence_packed/r18_ce_kd_20261127.jsonl)

## Column-sum ablation

The diagonal control $M=\operatorname{diag}(J^\top\mathbf{1})$ preserves the sensitivity of total output charge to each input time. It places that sensitivity on the corresponding diagonal entry, removing the redistribution across output times. The two vector–Jacobian products agree when the upstream gradient is constant across time. The control constrains column sums and leaves gradient norms free to vary.

| Dataset | Backbone | L | T | QCFS ANN | Direct ECL | Triangular | M | Full J | J − M (pp) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CIFAR100 | ResNet18 | 2 | 2 | 77.47 | 75.05 | — | 75.58 | **77.23** | +1.65 |
| CIFAR10-DVS | ResNet20 | 2 | 4 | 72.40 | 65.00 | 72.50 | 62.00 | **76.20** | +14.20 |

Accuracy is Top-1 in percent after 160 fine-tuning epochs. Each pair shares the QCFS checkpoint, the signed hard forward, the training images and seed `2026100321`. CIFAR100 uses the official 10,000-image test set and 6.72 million training image presentations per arm. Its matched comparison covers M and full J. CIFAR10-DVS uses a fixed local 9,000/1,000 train/test split and 1.44 million training image presentations per arm.

CIFAR10-DVS M reached 73.30% at epoch 140 and finished at 62.00% at the fixed epoch 160 endpoint. An independent full test reproduced 62.00%, and checks on sampled currents from 19 activation sites matched the explicit column sums and the implemented backward. The cause of the late decline remains undetermined. The two endpoint gaps measure the effect of replacing J with this control under the recorded recipes.

[Results CSV](ablations/column_sum/results.csv) · [Train and test binding evidence](ablations/column_sum/evidence.json)

## Temporal credit ablations at T=4

The temporal-window and sign ablations use signed ECL inference and preserve the column sums of the local Jacobian. The temporal window keeps entries up to the named number of subsequent steps. The sign ablation removes only negative cross-time entries. Both place removed entries on the diagonal of their original input column.

| Method | CIFAR-100 / ResNet18 | CIFAR10-DVS / ResNet20 |
|---|---:|---:|
| Diagonal M | 1.00 | 62.00 |
| Next one step | 77.27 | 75.70 |
| Next two steps | 78.27 | 74.70 |
| Full J | 78.40 | 76.20 |
| Negative cross-time terms removed | 78.86 | 74.70 |
| Triangular BPTT | — | 72.50 |

Accuracy is Top-1 (%) after 160 epochs with a shared source within each dataset. CIFAR-100 uses the official 10,000-image test set. CIFAR10-DVS uses the fixed 1,000-sample held-out split. The direct CIFAR-100 ECL conversion from the same source scored 78.96%.
The CIFAR-100 diagonal M run fell to 2.10% at epoch 20 and reached 1.00% at the fixed endpoint. An independent check matched the source, training order, hard forward and diagonal backward.

The weight-direction probe uses one early and one late convolution in each of the two final CIFAR10-DVS checkpoints. It fixes the downstream gradient and measures the hard-forward cross-entropy on the held-out split after each normalized one-layer update. Complete training results are reported above.

[Accuracy and checkpoint hashes](ablations/temporal_credit/accuracy.csv) · [Weight-gradient alignment](ablations/temporal_credit/gradient_alignment.csv) · [Single-update results](ablations/temporal_credit/weight_updates.csv) · [Evaluation evidence](ablations/temporal_credit/evidence.json)

[CIFAR-100 surrogate gradient controls](supplements/cifar100_surrogate_controls_50k/README.md)

[Completed CIFAR-100 table](supplements/cifar100_completed_table/README.md)
