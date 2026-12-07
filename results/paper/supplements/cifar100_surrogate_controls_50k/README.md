# CIFAR-100 surrogate gradient controls

Each row pairs Full J with a completed ATan, DSpike, or AdaLi run. Both methods use the same QCFS source, CE+KD teacher, and seed, with 50,000 training images per epoch for 160 epochs. Accuracy is from the official 10,000-image test set at epoch 160. The CSV records the batch size and checkpoint SHA-256 for each side.

[Completed comparisons](results.csv)

The ResNet-20 follow-ups extend Full J beyond the matched 160 epochs. The table records all official evaluations of raw and EMA weights in the continuation.

[ResNet-20 Full J continuation outcomes](r20_full_j_followups.csv)
