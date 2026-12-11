# Contrastive self-supervised learning and SimCLR

Background for the [SimCLR implementation](README.md), drawn from SimCLR v1 ([Chen et al., 2020](https://arxiv.org/abs/2002.05709)) and SimCLR v2 ([Chen et al., 2020b](https://arxiv.org/abs/2006.10029)).

## The core idea

SimCLR learns image representations without labels, a generative model or clustering. It trains the encoder so that two augmented views of the same image land close together in embedding space and views of different images land apart.

```mermaid
%%{init: {"theme": "base", "themeVariables": {"lineColor": "#94a3b8", "fontSize": "14px", "primaryTextColor": "#1f2937", "edgeLabelBackground": "#ffffff"}}}%%
flowchart LR
    X["Image x"] --> T1["Augment t"]
    X --> T2["Augment t'"]
    T1 --> F1["Encoder f(·)"]
    T2 --> F2["Encoder f(·)"]
    F1 -- "h_i" --> G1["Projector g(·)"]
    F2 -- "h_j" --> G2["Projector g(·)"]
    G1 -- "z_i" --> L["NT-Xent loss"]
    G2 -- "z_j" --> L
    classDef io fill:#eef2ff,stroke:#a5b4fc,stroke-width:1px,color:#1f2937
    classDef norm fill:#fff7ed,stroke:#fdba74,stroke-width:1px,color:#1f2937
    classDef conv fill:#ecfdf5,stroke:#6ee7b7,stroke-width:1px,color:#1f2937
    classDef head fill:#fdf2f8,stroke:#f9a8d4,stroke-width:1px,color:#1f2937
    class X io
    class T1,T2 norm
    class F1,F2 conv
    class G1,G2,L head
```

Downstream tasks use the encoder output `h`, and the projector that produces `z` is discarded after pretraining.

## The four components

**Data augmentation** produces the two views of each image, and the paper finds it the most important design decision in SimCLR. The pipeline is a random crop and resize, a horizontal flip, colour jitter, random greyscale, Gaussian blur and normalisation. Colour distortion matters most, because without it the model can match colour histograms and skip learning semantics, which the paper shows in an extensive ablation.

**The encoder** `f(·)` can be any backbone (ResNet-50 in the original paper). Its output `h` is the representation that is kept and fine-tuned downstream.

**The projection head** `g(·)` is a small two-layer MLP that maps `h` to `z` during pretraining only. It absorbs augmentation-specific information and leaves `h` free to encode general semantics, and without it the encoder has to satisfy the contrastive objective directly, which degrades the representation.

**The NT-Xent loss** (normalised temperature-scaled cross-entropy) works on a batch of N images and so 2N views. The two views of one image form the positive pair, and the other 2(N−1) views in the batch serve as negatives with no explicit mining.

```
l(i,j) = -log [ exp(sim(z_i, z_j) / τ)
              / sum_{k != i} exp(sim(z_i, z_k) / τ) ]

sim(u, v) = uᵀv / (‖u‖ ‖v‖)      cosine similarity
```

The denominator sums over all 2N−1 other views, and the final loss averages both directions (i→j and j→i). It is a softmax cross-entropy whose correct class is the positive pair. The temperature τ sets how sharp the distribution is, so a lower τ weights hard negatives more heavily, and the paper reports 0.1 as the best value. Since more negatives give a better signal, SimCLR needs large batches (4096 to 8192), which is its main weakness against MoCo.

## What SimCLR v2 adds

Version 2 keeps the loss and framework and changes three things. It uses a larger encoder (a ResNet-152, three times wider), which gives much better representations. Its projector has three layers, and the first layer is kept for fine-tuning. It then uses the pretrained model as a teacher for knowledge distillation, aimed at semi-supervised learning with few labels.

## Where SimCLR fits

| Method | Year | Negatives | Momentum encoder | Key idea |
|:--|:--|:--|:--|:--|
| SimCLR | 2020 | Yes, large batch | No | Simple baseline |
| MoCo | 2020 | Yes, queue | Yes | Memory-efficient negatives without giant batches |
| BYOL | 2020 | No | Yes | Predictor and EMA target prevent collapse |
| SimSiam | 2020 | No | No | Stop-gradient alone, with no momentum |
| DINO | 2021 | No | Yes | ViT self-distillation, highly transferable features |
| MAE | 2021 | No | No | Masked reconstruction, now the dominant approach |

The field first moved away from large batches, then from negatives altogether (BYOL, SimSiam), and then from contrastive learning towards masked autoencoders (MAE). Contrastive methods remain central in multimodal work, since CLIP is contrastive.

Self-supervised pretraining on unlabelled data followed by fine-tuning on 1-10% of the labels often matches or beats full supervision on the whole labelled set, which is the main reason to use it. Today DINO gives the best off-the-shelf ViT features and MAE scales best for pretraining, while SimCLR remains the clearest method for understanding contrastive learning.
