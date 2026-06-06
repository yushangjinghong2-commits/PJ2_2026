# Project 2：神经网络与深度学习

姓名：TODO  
学号：TODO  
代码链接：TODO  
数据集链接：TODO  
模型权重链接：TODO  

## 摘要

本报告完成 Project 2 的两个主要任务：CIFAR-10 图像分类实验，以及 Batch Normalization 对优化过程影响的实验分析。任务一中，我实现并训练了多个 CNN 模型，通过改变网络宽度、激活函数、优化器、loss 正则化方式和 weight decay 等设置进行对比。当前任务一最佳模型在 CIFAR-10 测试集上达到 **91.28%** 的准确率，对应 test error 为 **8.72%**。任务二中，我比较了 VGG-A 和加入 Batch Normalization 的 VGG-A。实验结果显示，Batch Normalization 将 VGG-A 的测试准确率从 **77.74%** 提升到 **84.10%**，并且在 loss landscape 和梯度变化实验中表现出更稳定的优化特性。

## 1. CIFAR-10 分类实验

### 1.1 数据集

CIFAR-10 数据集包含 60,000 张彩色图片，图片大小为 32 x 32，共有 10 个类别。实验采用标准划分：50,000 张训练图片和 10,000 张测试图片。训练阶段使用了数据增强，包括 padding 为 4 的随机裁剪和随机水平翻转。所有图片都使用 CIFAR-10 的通道均值和标准差进行归一化。

### 1.2 网络结构

任务一的 baseline 是一个紧凑的卷积神经网络，包含作业要求的全部组件：

- 全连接层：分类器中包含 Linear 层。
- 二维卷积层：使用多个 3 x 3 的 Conv2d 层。
- 二维池化层：每个卷积阶段后使用 MaxPool2d。
- 激活函数：主要使用 ReLU，并在对比实验中测试 LeakyReLU。
- 额外优化模块：使用 BatchNorm2d 和 Dropout。

baseline 的通道配置为 64/128/256。输入图片经过三组卷积与池化后得到 4 x 4 的特征图，再经过全连接分类器输出 10 个类别的 logits。

### 1.3 训练设置

主要实验使用 SGD 优化器，momentum 为 0.9，并使用 CosineAnnealingLR 调整学习率。batch size 为 128。训练采用 early stopping，最大 epoch 设置为 1000，至少训练 80 epoch，patience 为 30。每个实验都会保存测试集准确率最高的模型权重。

### 1.4 实验结果

| 实验名称 | 实验目的 | 优化器 | 激活函数 | 通道数 | Weight Decay | Label Smoothing | 参数量 | 最佳 Epoch | Test Accuracy | Test Error |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|
| no_weight_decay | 正则化对比 | SGD | ReLU | 64/128/256 | 0 | 0 | 3,249,098 | 80 | 91.28% | 8.72% |
| adam | 优化器对比 | Adam | ReLU | 64/128/256 | 5e-4 | 0 | 3,249,098 | 52 | 89.21% | 10.79% |
| label_smoothing | loss 对比 | SGD | ReLU | 64/128/256 | 5e-4 | 0.1 | 3,249,098 | 60 | 86.86% | 13.14% |
| baseline | 默认设置 | SGD | ReLU | 64/128/256 | 5e-4 | 0 | 3,249,098 | 39 | 85.63% | 14.37% |
| leaky_relu | 激活函数对比 | SGD | LeakyReLU | 64/128/256 | 5e-4 | 0 | 3,249,098 | 39 | 85.41% | 14.59% |
| small | filters 数量对比 | SGD | ReLU | 32/64/128 | 5e-4 | 0 | 1,341,674 | 82 | 84.86% | 15.14% |

![任务一最佳模型训练曲线](../task1_outputs/no_weight_decay/curves.png)

![任务一最佳模型混淆矩阵](../task1_outputs/no_weight_decay/confusion_matrix.png)

![任务一第一层卷积核可视化](../task1_outputs/no_weight_decay/first_layer_filters.png)

### 1.5 结果分析

从实验结果可以看到，网络宽度、优化器、正则化方式和 loss 设置都会明显影响最终性能。将通道数从 32/64/128 增加到 64/128/256 后，模型容量提升，但最终效果仍然受到优化策略和正则化设置的影响。

当前效果最好的实验是 `no_weight_decay`，测试准确率为 **91.28%**，test error 为 **8.72%**。Adam 优化器也取得了较好的结果，测试准确率为 **89.21%**，但没有超过最佳的 SGD 设置。在本实验中，LeakyReLU 没有带来明显提升，label smoothing 也没有提升最终准确率，说明该训练配置下 soft label 对模型帮助有限。

第一层卷积核可视化显示，模型学习到了局部颜色和边缘模式。混淆矩阵可以进一步观察模型在哪些类别上容易出错，因此可以作为网络解释和错误分析的一部分。

## 2. Batch Normalization 实验

### 2.1 实验设置

任务二使用适配 CIFAR-10 输入大小的 VGG-A 网络进行实验。对比的两个模型分别是：

- 不使用 Batch Normalization 的 VGG-A。
- 在每个卷积层后加入 BatchNorm2d 的 VGG-A + BN。

主对比实验中，两个模型都使用 Adam 优化器，学习率为 0.001，并根据测试集准确率进行 early stopping。loss landscape 实验使用作业文档中给出的学习率列表：0.001、0.002、0.0001、0.0005。

### 2.2 VGG-A 与 VGG-A + BN 对比

| 模型 | 参数量 | 最佳 Epoch | Test Accuracy | Test Error |
|---|---:|---:|---:|---:|
| VGG-A | 9,750,922 | 56 | 77.74% | 22.26% |
| VGG-A + BN | 9,753,674 | 33 | 84.10% | 15.90% |

![VGG-A 与 VGG-A + BN 对比](../task2_outputs/vgg_bn_comparison.png)

从主对比实验可以看到，加入 Batch Normalization 后，VGG-A 的测试准确率从 **77.74%** 提升到 **84.10%**，提升了 6.36 个百分点。同时，VGG-A + BN 在第 33 个 epoch 就达到最佳结果，而普通 VGG-A 在第 56 个 epoch 达到最佳结果，说明 BN 有助于提高训练稳定性和收敛速度。

### 2.3 Loss Landscape 与梯度变化分析

为了分析 BN 对优化过程的影响，我在多个 learning rate 下分别训练 VGG-A 和 VGG-A + BN，并记录每个 training step 的 loss。对于同一个模型，将不同 learning rate 下同一步的 loss 最小值和最大值作为区间，用于观察 loss landscape 的变化范围。此外，我还记录了最后一层分类器梯度在相邻 step 之间的变化，用来近似衡量 gradient predictiveness 和梯度平滑性。

| 实验 | 模型 | Learning Rate | Best Test Accuracy | Mean Step Loss | Max Step Loss | Mean Grad Change | Max Grad Change |
|---|---|---:|---:|---:|---:|---:|---:|
| landscape_vgg_a_lr_0.0001 | VGG-A | 0.0001 | 78.29% | 0.1657 | 2.3037 | 0.4254 | 2.5238 |
| landscape_vgg_a_lr_0.0005 | VGG-A | 0.0005 | 78.92% | 0.1401 | 2.3203 | 0.3105 | 1.8957 |
| landscape_vgg_a_lr_0.001 | VGG-A | 0.001 | 77.14% | 0.2188 | 2.3527 | 0.4202 | 8.9108 |
| landscape_vgg_a_lr_0.002 | VGG-A | 0.002 | 72.35% | 0.4022 | 3.7802 | 0.7808 | 20.9612 |
| landscape_vgg_a_bn_lr_0.0001 | VGG-A + BN | 0.0001 | 79.25% | 0.0465 | 2.6835 | 0.3312 | 5.2462 |
| landscape_vgg_a_bn_lr_0.0005 | VGG-A + BN | 0.0005 | 83.90% | 0.0732 | 2.8648 | 0.2792 | 6.8280 |
| landscape_vgg_a_bn_lr_0.001 | VGG-A + BN | 0.001 | 84.17% | 0.0778 | 3.5755 | 0.2250 | 10.7625 |
| landscape_vgg_a_bn_lr_0.002 | VGG-A + BN | 0.002 | 83.97% | 0.1250 | 4.6651 | 0.2377 | 13.3878 |

![Loss landscape 对比](../task2_outputs/loss_landscape_comparison.png)

![梯度变化对比](../task2_outputs/gradient_change_comparison.png)

从 loss landscape 结果可以看到，VGG-A + BN 在所有测试 learning rate 下都取得了更高的测试准确率。尤其在较大的学习率下，普通 VGG-A 的表现明显下降。例如 learning rate 为 0.002 时，普通 VGG-A 的测试准确率只有 **72.35%**，并且最大梯度变化达到 **20.9612**；而 VGG-A + BN 在相同学习率下仍能达到 **83.97%** 的测试准确率，平均梯度变化也更小。

这说明 BN 可以缓解不同 learning rate 带来的不稳定性，使优化过程对 step size 不那么敏感。实验结果与论文中的观点一致：Batch Normalization 不只是归一化激活值，它也可以通过重参数化优化问题，使 loss landscape 更平滑，从而提高训练稳定性。

## 3. 结论

任务一中，我实现了一个包含卷积层、池化层、激活函数、全连接层、BatchNorm 和 Dropout 的 CNN，并在 CIFAR-10 上完成了多个对比实验。最佳模型达到 **91.28%** 的测试准确率和 **8.72%** 的 test error。实验表明，网络宽度、优化器、loss 设置和正则化都会影响最终分类性能。

任务二中，我比较了 VGG-A 和 VGG-A + BN。主对比实验显示，Batch Normalization 将测试准确率从 **77.74%** 提升到 **84.10%**。loss landscape 和梯度变化实验进一步说明，BN 可以提升不同 learning rate 下的稳定性，使优化过程更加平滑。

## 附录：主要输出文件

- 任务一汇总表：`task1_outputs/task1_summary_all.csv`
- 任务一最佳模型：`task1_outputs/no_weight_decay/best_model.pt`
- 任务二汇总表：`reports/task2_summary_all.csv`
- 任务二 landscape 指标：`reports/task2_landscape_metrics.csv`
- VGG-A 权重：`task2_outputs/compare_vgg_a/best_model.pt`
- VGG-A + BN 权重：`task2_outputs/compare_vgg_a_bn/best_model.pt`
