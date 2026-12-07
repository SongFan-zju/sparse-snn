# CIFAR-100 comparison table

[Complete table](results.csv) · [Triangular checkpoints and recipes](triangular_evidence.json)

All accuracies use the official 10,000-image test set. The ResNet-20 initial ANN value is an independent public ReLU reference. The newly measured ResNet-18 L2 triangular controls each use 50,000 training images per epoch and CE+KD for 160 epochs. The table identifies historical triangular controls that use 42,000 training images per epoch and CE for 160 epochs. The supplied Ours values include measured intermediate and continuation checkpoints.

| Full J cell | Score | Checkpoint |
|---|---:|---|
| ResNet-18 L2/T2 | 78.90 | Epoch 60 of the CE+KD follow-up stage |
| ResNet-18 L4/T4 | 80.76 | Epoch 140 |
| ResNet-20 L2/T4 | 64.51 | Epoch 180, EMA weights |
| ResNet-20 L4/T2 | 60.60 | Epoch 175, raw weights |
| ResNet-20 L4/T4 | 65.82 | Epoch 180, raw weights |
| ResNet-20 L8/T2 | 60.46 | Epoch 20 of the CE+KD follow-up stage |

[Matched 160-epoch ATan, DSpike, and AdaLi comparisons](../cifar100_surrogate_controls_50k/results.csv)
