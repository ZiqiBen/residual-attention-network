# Residual Attention Networks for CIFAR-10 Image Classification

**Student:** [Name]
**Course:** Neural Networks and Deep Learning
**Date:** [Date]
**Repository:** https://github.com/ZiqiBen/residual-attention-network

## Abstract

Write 150-200 words after experiments are complete. State the problem, the residual-attention method, the comparison protocol, the strongest numerical result, and the main conclusion. Do not copy the source paper's abstract.

## 1. Introduction

Explain why feed-forward visual attention is useful and state the project question:

1. Does a compact Residual Attention Network outperform a comparable residual baseline on CIFAR-10?
2. Does residual attention avoid the signal attenuation of naive multiplicative attention?
3. How robust is residual attention under symmetric label noise?

End with a concise list of this project's contributions.

## 2. Related Work

Summarize residual learning, soft visual attention, and the 2017 Residual Attention Network. Clearly distinguish claims from prior work from results produced in this project.

## 3. Method

### 3.1 Residual building block

Describe the pre-activation residual unit implemented in `src/ran/models.py`.

### 3.2 Attention module

The trunk branch produces features `T(x)`. The encoder/decoder mask branch uses pooling, bilinear upsampling, and multi-scale skip connections to produce `M(x)` in `[0,1]`.

Naive attention:

```text
H(x) = M(x) * T(x)
```

Residual attention:

```text
H(x) = (1 + M(x)) * T(x)
```

Explain why the added identity term preserves a direct information path when the learned mask is near zero.

### 3.3 Compact architecture

Document the three stages, channel widths, attention modules per stage, parameter counts, and how this compute-aware implementation differs from the full paper model.

## 4. Experimental Setup

### 4.1 Dataset and split

Report CIFAR-10 class count, image resolution, train/validation/test sizes, augmentation, normalization, and the deterministic split procedure.

### 4.2 Training protocol

Report optimizer, learning-rate schedule, batch size, epochs, weight decay, seeds, model-selection rule, hardware, framework versions, and wall-clock runtime.

### 4.3 Comparisons and ablations

- Residual baseline.
- Naive attention (`M*T`).
- Residual attention (`(1+M)*T`).
- Optional: residual attention under 30% symmetric label noise.

## 5. Results

### 5.1 Main comparison

| Model | Parameters | Seeds | Validation accuracy | Test accuracy |
|---|---:|---:|---:|---:|
| Residual baseline | TBD | TBD | TBD | TBD |
| Naive attention | TBD | TBD | TBD | TBD |
| Residual attention | TBD | TBD | TBD | TBD |

Report mean +/- standard deviation across seeds. Never insert values from the original paper into this project-results table.

### 5.2 Training dynamics

Insert `figures/learning_curves.png`. Discuss convergence, generalization gap, and whether naive gating shows optimization degradation.

### 5.3 Label-noise robustness

| Model | Noise rate | Test accuracy |
|---|---:|---:|
| Residual baseline | 30% | TBD |
| Residual attention | 30% | TBD |

Only make a robustness claim if both models are trained under the same noisy-label protocol.

## 6. Discussion and Limitations

Discuss whether results support the hypothesis, parameter/computation tradeoffs, sensitivity to seed, the reduced training schedule, the compact architecture, and why this is not an exact reproduction of the paper's best result.

## 7. Conclusion

Answer the research questions directly in one short paragraph.

## References

1. F. Wang et al., “Residual Attention Network for Image Classification,” CVPR, 2017.
2. K. He et al., “Deep Residual Learning for Image Recognition,” CVPR, 2016.
3. K. He et al., “Identity Mappings in Deep Residual Networks,” ECCV, 2016.

## Appendix: Reproducibility

Include exact commands, Git commit hash, environment versions, seeds, checkpoint filenames, and the LionDrive weights link.
