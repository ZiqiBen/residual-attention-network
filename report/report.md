# Residual Attention Networks for CIFAR-10 Image Classification

**Student:** Ziqi Ben

**UNI:** zb2389

**Project ID:** ZIQI

**Course:** Neural Networks and Deep Learning

**Date:** December 19, 2026

**Repository:** https://github.com/ZiqiBen/residual-attention-network

## Abstract

Residual Attention Networks combine residual feature extraction with learned soft masks intended to emphasize useful spatial and channel responses. This project implements a compact version of the architecture proposed by Wang et al. and evaluates it on CIFAR-10 under a limited student-compute budget. Three models were trained with the same data split, augmentation, optimizer, schedule, and random seed: a parameter-matched residual baseline, naive multiplicative attention, and residual attention. The comparison isolates the effect of the attention gate while keeping model sizes within 1.5%. The residual baseline achieved 88.93% test accuracy, naive attention achieved 88.73%, and residual attention achieved 87.91%. Thus, the compact residual-attention model did not improve classification accuracy in this experiment. Naive and residual attention also reached similar validation accuracy, unlike the degradation reported for deep stacks of naive attention modules in the original paper. These results suggest that the benefit of residual attention depends on architectural depth, training budget, or both. The implementation, configurations, metrics, figure-generation code, and report source are available in the accompanying repository.

## 1. Introduction

Convolutional neural networks ordinarily propagate every learned feature to the next layer. A visual attention mechanism instead learns which responses should be emphasized or suppressed for a particular image. Residual Attention Networks bring soft attention into a feed-forward classifier by pairing a feature-producing trunk with an encoder-decoder mask branch. Because the mask is differentiable, the full network can be optimized end to end.

The original Residual Attention Network reported strong results on CIFAR-10, CIFAR-100, and ImageNet. Reproducing its largest models is expensive: the published CIFAR experiments used networks as deep as 452 layers and trained for 160,000 iterations. This project therefore asks a narrower question: does the paper's residual-attention mechanism help a compact CIFAR-10 classifier when attention and non-attention models have nearly equal parameter counts and identical training budgets?

The project contributes (1) a clean PyTorch implementation of a bottom-up/top-down attention module, (2) a controlled comparison with a parameter-matched residual baseline, (3) an ablation of residual versus naive attention gating, and (4) a reproducible command-line workflow with tests, checkpointing, and generated learning curves.

## 2. Related Work

Residual learning adds an identity path around a learned transformation, making deep networks easier to optimize. Pre-activation residual units move normalization and activation before the convolutional transformations, further improving gradient flow. Soft visual attention uses continuous, differentiable weights and can therefore be trained with ordinary backpropagation.

Wang et al. combined these ideas in the Residual Attention Network. Each attention module contains a trunk branch and a mask branch. The mask uses a bottom-up/top-down encoder-decoder structure with skip connections so that it can combine global context with fine spatial detail. The paper also proposed attention residual learning to prevent repeated masks in a deep stack from progressively shrinking feature responses. The present work tests these ideas in a much smaller architecture and does not claim an exact reproduction of the paper's reported error rates.

## 3. Method

### 3.1 Residual building block

All models use two-convolution pre-activation residual blocks. Batch normalization and ReLU precede each 3x3 convolution. When spatial resolution or channel count changes, a 1x1 projection aligns the identity branch. Kaiming initialization is applied consistently to every comparison model.

### 3.2 Attention module

An attention module first processes its input with a residual block and then splits into two branches. The trunk branch applies two residual blocks to produce features T(x). The mask branch repeatedly max-pools features, processes them with residual blocks, and then upsamples them with bilinear interpolation. Skip connections join matching encoder and decoder resolutions. Two final 1x1 convolutions and a sigmoid produce a mixed spatial-and-channel mask M(x) in the interval [0, 1].

Naive multiplicative attention computes

```text
H(x) = M(x) * T(x).
```

The paper's attention residual learning instead computes

```text
H(x) = (1 + M(x)) * T(x).
```

The added identity term provides a direct path for trunk features when the mask approaches zero. In deep stacks this is intended to prevent signal attenuation caused by repeated multiplication by values below one.

### 3.3 Compact architecture

The attention networks contain three stages at 32x32, 16x16, and 8x8 resolution, with one attention module per stage. Their channel widths are 16, 32, and 64. Mask depths are two pooling levels in the first two stages and one level in the third. Two residual blocks follow the final attention stage before global average pooling and a ten-class linear classifier. Each attention model has 1,079,882 trainable parameters.

The baseline replaces attention modules with residual blocks and uses widths 22, 44, and 88. It has 1,064,216 trainable parameters, only 1.45% fewer than the attention models. This size matching prevents a parameter-count advantage from being mistaken for an attention effect.

## 4. Experimental Setup

### 4.1 Dataset and split

CIFAR-10 contains 60,000 color images at 32x32 resolution in ten classes. A deterministic seed-1 permutation divides the original 50,000 training images into 45,000 training and 5,000 validation examples. The official 10,000-image test set is untouched until final checkpoint evaluation.

Training augmentation consists of four-pixel zero padding, a random 32x32 crop, and random horizontal flipping. Images are normalized with CIFAR-10 channel statistics. Validation and test images receive normalization but no random augmentation.

### 4.2 Training protocol

Every model is trained for 30 epochs with batch size 256. The optimizer is SGD with Nesterov momentum 0.9, initial learning rate 0.1, and weight decay 1e-4. The learning rate is multiplied by 0.1 after epochs 15, 23, and 27. The checkpoint with the highest validation accuracy is retained and evaluated once on the test set.

Experiments ran on an Apple M3 Pro with 18 GB unified memory using the PyTorch MPS backend. The environment used Python 3.12.1, PyTorch 2.16.0, torchvision 0.29.2, NumPy 2.5.5, and Matplotlib 3.11.2. Training took 1,199 seconds for the baseline, 702 seconds for naive attention, and 699 seconds for residual attention. The shorter attention runtime results from its narrower channels despite the additional mask branches.

### 4.3 Comparisons

The experiment compares a residual baseline with no mask branch, naive attention using M(x)T(x), and residual attention using (1+M(x))T(x). Architecture is the only intended model-level difference; the dataset split, augmentation, seed, optimizer, schedule, and checkpoint-selection rule are otherwise identical.

## 5. Results

### 5.1 Main comparison

| Model | Parameters | Best epoch | Validation accuracy | Test accuracy |
|---|---:|---:|---:|---:|
| Residual baseline | 1,064,216 | 30 | **90.16%** | **88.93%** |
| Naive attention | 1,079,882 | 29 | 89.68% | 88.73% |
| Residual attention | 1,079,882 | 24 | 89.62% | 87.91% |

The residual baseline achieved the strongest validation and test accuracy. Naive attention finished only 0.20 percentage points below the baseline on the test set, whereas residual attention was 1.02 points below the baseline and 0.82 points below naive attention. Therefore, this experiment does not support the hypothesis that residual attention improves compact CIFAR-10 classification.

### 5.2 Training dynamics

![Training and validation loss and accuracy](figures/learning_curves.png)

All three models show a large improvement after the first learning-rate reduction at epoch 15. The baseline maintains slightly higher training accuracy and the highest final validation accuracy. Naive attention begins more slowly than residual attention, but the gap disappears by the first learning-rate decay. The two attention variants finish with nearly identical validation accuracy, so the residual gate does not provide a measurable optimization advantage in this shallow setting.

## 6. Discussion and Limitations

The negative result is informative because parameter count and training conditions were controlled. Attention is not automatically beneficial: its mask branch changes the computation and inductive bias, but it does not guarantee better generalization. The original paper's strongest evidence for attention residual learning came from repeatedly stacking many attention modules. This project uses only one module per stage, so naive masks are applied too few times to cause the severe cumulative attenuation observed in much deeper networks.

The training budget is also much smaller than the paper's 160,000-iteration protocol. Thirty epochs correspond to roughly 5,280 parameter updates, which may be insufficient for the mask branch to learn useful multi-scale gates. The channel widths and residual blocks also differ from the paper's largest architectures. Finally, all reported models use a single random seed. The observed differences are small enough that repeated seeds are needed before making a statistical claim about average performance.

Future work should repeat all models with at least three seeds, extend training, visualize learned masks, and increase the number of stacked attention modules while keeping parameter counts controlled. A matched noisy-label comparison would also test the paper's robustness claim.

## 7. Conclusion

This project implemented and evaluated a compact Residual Attention Network on CIFAR-10. Under a controlled 30-epoch, single-seed protocol, the parameter-matched residual baseline achieved 88.93% test accuracy, compared with 88.73% for naive attention and 87.91% for residual attention. Residual gating did not improve accuracy or final validation performance in the shallow architecture. The results do not contradict the original deep-network claim; instead, they indicate that the advantage of attention residual learning may depend on depth and training budget.

## References

1. F. Wang, M. Jiang, C. Qian, S. Yang, C. Li, H. Zhang, X. Wang, and X. Tang, “Residual Attention Network for Image Classification,” Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition, 2017.
2. K. He, X. Zhang, S. Ren, and J. Sun, “Deep Residual Learning for Image Recognition,” Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition, 2016.
3. K. He, X. Zhang, S. Ren, and J. Sun, “Identity Mappings in Deep Residual Networks,” European Conference on Computer Vision, 2016.

## Appendix: Reproducibility

The exact experiment configurations are stored in `configs/`. From a fresh environment, install `requirements.txt` and run:

```bash
python train.py --config configs/baseline.json
python train.py --config configs/naive_attention.json
python train.py --config configs/attention.json
python evaluate.py --checkpoint runs/baseline_seed1/best.pt --data-dir data
python evaluate.py --checkpoint runs/naive_attention_seed1/best.pt --data-dir data
python evaluate.py --checkpoint runs/attention_seed1/best.pt --data-dir data
```

The experiments used seed 1. Source commit `32f3447` defines the training protocol; subsequent commits add results and report artifacts without changing the trained models. Large checkpoints are excluded from Git and will be distributed through the LionDrive link in the repository README.
