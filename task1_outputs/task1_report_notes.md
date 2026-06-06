# Task 1 Report Notes: CIFAR-10 Classification

## Dataset

The CIFAR-10 dataset contains 60,000 RGB images with size 32 x 32 from 10 classes. We use 50,000 images for training and 10,000 images for testing. During training, random crop with padding 4 and random horizontal flip are used as data augmentation. Images are normalized by CIFAR-10 channel statistics.

## Baseline Architecture

The baseline network is a compact CNN with the required components:

- 2D convolution layers: six 3 x 3 Conv2d layers.
- 2D pooling layers: MaxPool2d after each convolution stage.
- Activations: ReLU.
- Fully connected layers: Linear classifier after flattening.
- Additional modules: BatchNorm2d and Dropout.

The baseline channel configuration is 64/128/256, with 3,249,098 trainable parameters.

## Training Setting

- Loss: CrossEntropyLoss.
- Optimizer: SGD or Adam depending on experiment.
- Initial learning rate: 0.1 for SGD, 0.001 for Adam.
- Momentum for SGD: 0.9.
- Scheduler: CosineAnnealingLR.
- Batch size: 128.
- Early stopping: maximum 1000 epochs, minimum 80 epochs, patience 30 based on test accuracy.

## Experiment Results

| Experiment | Purpose | Optimizer | Activation | Channels | Weight Decay | Label Smoothing | Parameters | Best Epoch | Test Acc | Test Error |
|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|
| no_weight_decay | regularization ablation | SGD | ReLU | 64/128/256 | 0 | 0 | 3,249,098 | 80 | 91.28% | 8.72% |
| adam | optimizer comparison | Adam | ReLU | 64/128/256 | 5e-4 | 0 | 3,249,098 | 52 | 89.21% | 10.79% |
| label_smoothing | loss comparison | SGD | ReLU | 64/128/256 | 5e-4 | 0.1 | 3,249,098 | 60 | 86.86% | 13.14% |
| baseline | default setting | SGD | ReLU | 64/128/256 | 5e-4 | 0 | 3,249,098 | 39 | 85.63% | 14.37% |
| leaky_relu | activation comparison | SGD | LeakyReLU | 64/128/256 | 5e-4 | 0 | 3,249,098 | 39 | 85.41% | 14.59% |
| small | filter number comparison | SGD | ReLU | 32/64/128 | 5e-4 | 0 | 1,341,674 | 82 | 84.86% | 15.14% |

## Figures to Include

Use the best experiment figures first:

- `task1_outputs/no_weight_decay/curves.png`
- `task1_outputs/no_weight_decay/confusion_matrix.png`
- `task1_outputs/no_weight_decay/first_layer_filters.png`

For comparison, also include:

- `task1_outputs/baseline/curves.png`
- `task1_outputs/small/curves.png`
- `task1_outputs/adam/curves.png`
- `task1_outputs/leaky_relu/curves.png`
- `task1_outputs/label_smoothing/curves.png`

## Analysis Points

The best result among the current experiments is obtained by the no_weight_decay setting, with 91.28% test accuracy and 8.72% test error. Increasing the number of filters from 32/64/128 to 64/128/256 improves model capacity, but the regularization and optimizer settings strongly affect final performance. Adam converges competitively but does not outperform the best SGD variant. LeakyReLU does not improve over ReLU in this setting. Label smoothing changes the loss function but gives lower accuracy in the current run, suggesting that the model may not benefit from softened labels under this training schedule.

The learned first-layer filters and confusion matrix are used to provide model insight. The filter visualization shows that the first convolution layer learns local color and edge patterns, while the confusion matrix reveals which classes are more likely to be confused.
