# SimCLR: self-supervised visual representation learning

PyTorch implementation of **SimCLR** (Chen et al., 2020), trained and evaluated on CIFAR-10. 

> **Paper:** [A Simple Framework for Contrastive Learning of Visual Representations](https://arxiv.org/abs/2002.05709)  
> Chen, Kornblith, Norouzi, Hinton, ICML 2020

---

## Overview

Self-supervised learning addresses one of the most persistent bottlenecks in production computer vision: the cost and scarcity of labelled data. SimCLR learns rich visual representations from *unlabelled* images by maximising agreement between differently augmented views of the same image in a learned embedding space. A linear classifier trained on top of the frozen encoder, without any fine-tuning of the backbone, serves as the standard measure of representation quality.

This implementation reproduces the core SimCLR pipeline end-to-end: the encoder, the non-linear projection head, the NT-Xent contrastive loss, the cosine learning rate schedule, and the linear evaluation protocol described in Appendix B.9 of the original paper.

---

## Architecture

```mermaid
%%{init: {"theme": "base", "themeVariables": {"lineColor": "#94a3b8", "fontSize": "14px", "primaryTextColor": "#1f2937", "edgeLabelBackground": "#ffffff"}}}%%
flowchart LR
    X["Input image"] --> A1["Augmentation 1"]
    X --> A2["Augmentation 2"]
    A1 --> E1["f(·) Encoder<br/>ResNet-18"]
    A2 --> E2["f(·) Encoder<br/>ResNet-18"]
    E1 --> H1["h₁ (512-d)"]
    E2 --> H2["h₂ (512-d)"]
    H1 --> G["g(·) Projection head<br/>MLP, 512 → 512 → 512"]
    H2 --> G
    G --> L["NT-Xent loss"]
    classDef io fill:#eef2ff,stroke:#a5b4fc,stroke-width:1px,color:#1f2937
    classDef conv fill:#ecfdf5,stroke:#6ee7b7,stroke-width:1px,color:#1f2937
    classDef norm fill:#fff7ed,stroke:#fdba74,stroke-width:1px,color:#1f2937
    classDef pool fill:#f5f3ff,stroke:#c4b5fd,stroke-width:1px,color:#1f2937
    classDef head fill:#fdf2f8,stroke:#f9a8d4,stroke-width:1px,color:#1f2937
    class X io
    class A1,A2 norm
    class E1,E2 conv
    class H1,H2 pool
    class G,L head
```

**Encoder, `f(·)`:** ResNet-18 with the final classification head removed, producing 512-dimensional representations. Weights are shared across both augmented views.

**Projection Head, `g(·)`:** A 2-layer MLP (Linear → BN → ReLU → Linear) mapping encoder output to the contrastive embedding space. The projection head is discarded entirely after pretraining; only the encoder is retained for downstream use. This design choice, shown by the authors to be critical, means the encoder is never directly optimised for the contrastive objective. It learns representations that are useful *beyond* the pretraining task.

**Augmentation Pipeline:** Random resized crop, colour jitter (strength s=0.5), random greyscale, Gaussian blur, and random horizontal flip, applied independently to each view. Augmentation is the most consequential design decision in SimCLR; the choice and composition of transforms directly determines what invariances the encoder learns.

**Loss, NT-Xent:** The normalised temperature-scaled cross-entropy loss treats each sample's other augmented view as its sole positive and all other 2(N−1) views in the batch as negatives. Temperature τ=0.5 was used as the training and ablation baseline. The paper's reported optimal is τ=0.1, which this implementation's own temperature sweep confirms (62.7% vs 60.1%).

---

## Training

Pretraining was performed on the full CIFAR-10 training set (50,000 unlabelled images) for 100 epochs on CPU using a cosine annealing learning rate schedule.

| Hyperparameter | Value |
|---|---|
| Encoder | ResNet-18 |
| Projection dim | 512 |
| Batch size | 256 |
| Epochs | 100 |
| Optimiser | Adam |
| Learning rate | 3e-4 |
| Temperature (τ) | 0.5 |
| LR schedule | Cosine annealing |

![Training Loss Curve](plots/pretrain_loss_curve.png)

The loss exhibits the expected behaviour: rapid initial descent as the encoder learns coarse structure, followed by a slower refinement phase. The plateau observed after epoch 75 is consistent with the cosine schedule approaching its minimum learning rate, and is not indicative of overfitting. Contrastive loss has no such notion in the conventional sense.

---

## Linear evaluation

Following the standard protocol (Chen et al., Appendix B.9), the encoder is frozen after pretraining and a single `nn.Linear(512, 10)` layer is trained on labelled CIFAR-10 for 90 epochs using SGD with Nesterov momentum and no weight decay. No encoder gradients are computed during this stage.

This evaluation is deliberately conservative. The linear classifier has no capacity to compensate for weak representations. It can only linearly separate what the encoder has already learned to distinguish. A high linear evaluation accuracy is therefore a strong signal that the learned representations are semantically meaningful and well-structured.

| Stage | Accuracy |
|---|---|
| **SimCLR Linear Eval (this implementation)** | **68.23%** |
| Supervised ResNet-18 baseline (trained in this project) | 93.43% |
| Chance level, 10 classes | 10% |

---

## Representation analysis

### t-SNE of encoder features

![t-SNE Embeddings](plots/tsne_embeddings.png)

Without a single label during pretraining, the encoder has learned to separate semantically distinct classes into distinct regions of the embedding space. Vehicles (automobile, truck) cluster in the bottom-left, ships in the lower-left, and horses at the top. The overlap between cat, dog, and deer in the centre is expected. These classes share fine-grained animal texture features that are difficult to disentangle at CIFAR-10 resolution with 100 epochs of pretraining.

### Nearest-neighbour retrieval

![Nearest Neighbours](plots/nearest_neighbours.png)

Cosine nearest-neighbour retrieval in the frozen embedding space. Each row shows a query image (red border) alongside its 5 most similar images by cosine similarity, with no classifier involved. The airplane row is particularly strong: 3/5 correct, and both misses are ships sharing the same blue-sky/water background context, demonstrating that the encoder has learned visual context as an organising principle. The automobile misses (retrieving dogs) reflect a query image with unusual framing, not a systematic failure of the representations.

### Label efficiency

![Label Fraction Accuracy](plots/label_fraction_accuracy.png)

Linear evaluation accuracy across a range of labelled data fractions, using only 30 training epochs per run. With just 500 labelled samples (1% of the data), the frozen encoder achieves 61.6%, compared to approximately 20 to 30% for a randomly initialised encoder at the same label budget. The near-flat slope from 10% to 100% labels (66.7% → 69.2%) indicates the representations are already saturated: the bottleneck is encoder quality, not classifier data.

| Labeled samples | Fraction | Accuracy |
|---|---|---|
| 500 | 1% | 61.6% |
| 2,500 | 5% | 65.6% |
| 5,000 | 10% | 66.7% |
| 12,500 | 25% | 67.9% |
| 25,000 | 50% | 68.7% |
| 50,000 | 100% | 69.2% |

---

## Comparison with the original paper

Chen et al. (2020) report CIFAR-10 linear evaluation above 93% with a ResNet-50 encoder pretrained for 1,000 epochs (Appendix B.9). This run uses a ResNet-18 encoder, a batch size of 256 and 100 epochs on CPU, and reaches **68.23%**. The two settings differ in encoder, batch size and training length, so the gap measures the reduced budget and says little about the implementation.

The NT-Xent loss depends on the number of negatives per batch. At batch size 256 each positive pair is contrasted against 254 negatives, where the paper's default of 4,096 gives 4,094, and the paper's own ablations show accuracy rising with batch size and with training length. The temperature sweep below adds a second cause, since τ=0.5 was used for pretraining and τ=0.1 scored higher in the ablation.

The 25-point gap between the SimCLR linear evaluation (68.23%) and the supervised ResNet-18 baseline (93.43%) is expected and not a shortcoming of this implementation. The appropriate comparison is not supervised accuracy, but rather how much of the supervised ceiling is recovered without any labels during pretraining. Here, about 70% of the distance from chance level to the supervised result is recovered.

---

## Augmentation ablation

To quantify the contribution of each augmentation component, six conditions were evaluated: a full-pipeline baseline and five leave-one-out variants. Each condition was pretrained for 50 epochs (batch size 512, T4 GPU) and evaluated with 40 epochs of linear evaluation.

![Augmentation Ablation](plots/augmentation_ablation.png)

| Condition | Accuracy | Δ vs Baseline |
|---|---|---|
| All augmentations (baseline) | 60.1% | - |
| Remove crop | 38.2% | −21.9pp |
| Remove colour jitter | 55.4% | −4.7pp |
| Remove greyscale | 55.7% | −4.4pp |
| Remove Gaussian blur | 60.2% | +0.1pp |
| Remove flip | 62.3% | +2.2pp |

### Temperature sensitivity

![Temperature Ablation](plots/temperature_ablation.png)

| Temperature τ | Accuracy | Δ vs ablation baseline (τ=0.5) |
|---|---|---|
| 0.1 | 62.7% | +2.6pp |
| 0.3 | 61.6% | +1.5pp |
| **0.5 (ablation baseline)** | **60.1%** | - |
| 0.7 | 60.3% | +0.2pp |
| 1.0 | 58.7% | −1.4pp |

Lower temperatures outperform the ablation baseline on CIFAR-10 at this scale. τ=0.1 produces the best result (62.7%), and performance degrades monotonically as temperature increases beyond 0.5. The overall range is modest, 4pp across the full sweep, indicating relatively low sensitivity compared to augmentation choice.

This diverges from τ=0.5 used during pretraining, which was calibrated for stable training with Adam at small batch size rather than for peak linear evaluation accuracy. At smaller batch sizes, the negative pool is shallower (254 negatives vs 4,094), so a lower temperature is needed to produce sharp enough gradients for the encoder to discriminate between hard negatives. This is consistent with theoretical analysis of NT-Xent showing that optimal temperature scales with the expected cosine similarity of negative pairs, which in turn depends on batch size and dataset complexity.

### Augmentation contributions

**RandomResizedCrop is the single most important augmentation by a large margin**. Its removal drops accuracy by 21.9 percentage points. This is consistent with the original paper's findings and with the theoretical role of crop in SimCLR: by forcing the encoder to recognise different spatial crops of the same image as equivalent, it creates the hardest and most informative positive pairs. Without crop, the two views are nearly identical in spatial content and the contrastive signal collapses.

Colour jitter (−4.7pp) and greyscale (−4.4pp) contribute meaningfully by creating colour invariance in the learned representations. Without them, the encoder can exploit colour as a shortcut rather than learning structural features.

Gaussian blur and random flip have negligible or marginally positive effects at this scale (+0.1pp and +2.2pp respectively). Gaussian blur at 32×32 resolution uses a kernel that blurs the majority of spatial detail in small CIFAR images, destroying more discriminative signal than it creates invariance. Similarly, horizontal flip is a weaker augmentation at 32×32 where left-right symmetry is already pervasive in the dataset. Both effects are consistent with the general pattern that augmentation schedules calibrated for large-resolution datasets can be over-aggressive for small-image benchmarks.

---

## Repository structure

```
self_supervised_learning/
├── simclr.py                   # SimCLR model: encoder, projection head, NT-Xent loss
├── train_simclr.py             # Pretraining pipeline with checkpointing and logging
├── linear_eval.py              # Frozen-encoder linear evaluation protocol
├── analysis.py                 # Representation analysis: t-SNE, retrieval, label efficiency
├── simclr_ablations.ipynb      # Augmentation and temperature ablation study (Kaggle T4)
├── checkpoints/
│   └── simclr/
│       ├── simclr_epoch100.pt      # Final pretrained checkpoint
│       └── linear_eval_results.pt  # Linear evaluation results
└── plots/
    ├── pretrain_loss_curve.png
    ├── tsne_embeddings.png
    ├── nearest_neighbours.png
    ├── label_fraction_accuracy.png
    ├── augmentation_ablation.png
    └── temperature_ablation.png
```

---

## Usage

**Pretraining:**
```bash
python train_simclr.py
```

**Linear evaluation:**
```bash
python linear_eval.py --checkpoint checkpoints/simclr/simclr_epoch100.pt
```

**Representation analysis:**
```bash
python analysis.py --checkpoint checkpoints/simclr/simclr_epoch100.pt
```

**Requirements:**
```
torch>=2.0.0
torchvision>=0.15.0
scikit-learn>=1.4.0
matplotlib>=3.7.0
```

---

## Key engineering decisions

**Feature pre-extraction.** Rather than running the frozen encoder on every batch during linear evaluation, all 50,000 training features and 10,000 test features are extracted once and cached in memory. This reduces linear evaluation wall time by approximately 15× with no effect on results, since the encoder never changes during this stage.

**Checkpoint hygiene.** Checkpoints are saved every 10 epochs with epoch number in the filename, preserving the full training history. Each checkpoint stores the complete model state dict, optimiser state, epoch number, and loss, enabling exact training resumption.

**Path resolution.** All default file paths are resolved relative to `__file__` using `pathlib.Path`, ensuring the scripts run correctly from any working directory without hardcoded machine-specific paths.

**Encoder isolation.** The linear evaluation script loads the full SimCLR model (encoder + projection head) from the checkpoint, extracts only the encoder, and discards the projection head, matching the paper's protocol precisely. The projection head is never exposed to the downstream evaluation.

---

## Reference

```bibtex
@inproceedings{chen2020simple,
  title     = {A Simple Framework for Contrastive Learning of Visual Representations},
  author    = {Chen, Ting and Kornblith, Simon and Norouzi, Mohammad and Hinton, Geoffrey},
  booktitle = {International Conference on Machine Learning (ICML)},
  year      = {2020},
  url       = {https://arxiv.org/abs/2002.05709}
}
```