# SimCLR on CIFAR-10

A PyTorch implementation of SimCLR ([Chen, Kornblith, Norouzi and Hinton, ICML 2020](https://arxiv.org/abs/2002.05709)), pretrained without labels on CIFAR-10 and scored by linear evaluation at 68.23%.

SimCLR learns visual representations from unlabelled images by pulling together two differently augmented views of the same image in an embedding space. A linear classifier trained on the frozen encoder, with no fine-tuning of the backbone, is the standard measure of representation quality. This implementation covers the encoder, the non-linear projection head, the NT-Xent loss, the cosine learning-rate schedule and the linear evaluation protocol of the paper's Appendix B.9.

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

The encoder `f(·)` is ResNet-18 with its classification head removed, giving 512-dimensional representations, and its weights are shared across both views. The projection head `g(·)` is a two-layer MLP (Linear, BN, ReLU, Linear) that maps encoder output to the contrastive space. It is discarded after pretraining and only the encoder is kept, so the encoder is never optimised directly for the contrastive objective, a choice the authors show matters.

Each view gets an independent random resized crop, colour jitter (strength s=0.5), random greyscale, Gaussian blur and random horizontal flip. The composition of these transforms decides which invariances the encoder learns, and the ablation below measures each one.

NT-Xent, the normalised temperature-scaled cross-entropy, treats each sample's other view as its only positive and the other 2(N−1) views in the batch as negatives. Pretraining and the ablation baseline use τ=0.5. The paper's best value is τ=0.1, and this implementation's own sweep agrees (62.7% against 60.1%).

## Training

Pretraining ran on all 50,000 CIFAR-10 training images, unlabelled, for 100 epochs on CPU.

| setting | value |
|:--|:--|
| encoder | ResNet-18 |
| projection dim | 512 |
| batch size | 256 |
| optimiser | Adam, lr 3e-4, cosine annealing |
| temperature τ | 0.5 |

![Training loss curve](plots/pretrain_loss_curve.png)

The loss falls fast while the encoder learns coarse structure and then refines slowly. The plateau after epoch 75 matches the cosine schedule nearing its minimum learning rate.

## Linear evaluation

Following Appendix B.9, the encoder is frozen and a single `nn.Linear(512, 10)` is trained on labelled CIFAR-10 for 90 epochs with SGD, Nesterov momentum and no weight decay. The linear layer can only separate what the encoder already distinguishes, so a high score here reflects the representation itself.

| model | accuracy |
|:--|--:|
| SimCLR linear evaluation | 68.23% |
| supervised ResNet-18 from this project | 93.43% |
| chance, 10 classes | 10% |

Chen et al. report above 93% with a ResNet-50 pretrained for 1,000 epochs at batch size 4,096. This run uses a ResNet-18, batch size 256 and 100 epochs on CPU, so the gap measures the smaller budget and says little about the implementation. NT-Xent depends on the number of negatives, 254 per positive pair here against 4,094 at the paper's default, and the paper's own ablations show accuracy rising with batch size and training length. The temperature sweep adds a second cause, since pretraining used τ=0.5 and τ=0.1 scored higher.

The useful comparison with the supervised baseline is how much of its ceiling comes back without labels. The run recovers about 70% of the distance from chance to the supervised result.

## Representation analysis

| t-SNE of encoder features | nearest-neighbour retrieval |
|:--:|:--:|
| ![t-SNE embeddings](plots/tsne_embeddings.png) | ![Nearest neighbours](plots/nearest_neighbours.png) |

Without labels in pretraining, the encoder places distinct classes in distinct regions. Vehicles (automobile, truck) cluster bottom-left, ships lower-left and horses at the top. Cat, dog and deer overlap in the centre, since they share fine animal texture that is hard to separate at CIFAR-10 resolution after 100 epochs.

The retrieval panel shows, for each query (red border), its five nearest images by cosine similarity in the frozen space, with no classifier involved. The airplane row gets 3 of 5 right, and both misses are ships on the same blue sky or water background, so the encoder uses visual context to organise images. The automobile misses, which retrieve dogs, come from a query with unusual framing.

![Label fraction accuracy](plots/label_fraction_accuracy.png)

Linear evaluation at each label fraction uses 30 training epochs per run. With 500 labels (1%) the frozen encoder reaches 61.6%, against roughly 20 to 30% for a randomly initialised encoder at the same budget. From 10% to 100% of labels the curve is nearly flat (66.7% to 69.2%), so encoder quality is the bottleneck and more classifier data adds little.

| labelled samples | fraction | accuracy |
|--:|--:|--:|
| 500 | 1% | 61.6% |
| 2,500 | 5% | 65.6% |
| 5,000 | 10% | 66.7% |
| 12,500 | 25% | 67.9% |
| 25,000 | 50% | 68.7% |
| 50,000 | 100% | 69.2% |

## Augmentation ablation

Six conditions, the full pipeline and five leave-one-out variants, each pretrained for 50 epochs (batch size 512, T4 GPU) and scored with 40 epochs of linear evaluation.

![Augmentation ablation](plots/augmentation_ablation.png)

| condition | accuracy | change |
|:--|--:|--:|
| all augmentations | 60.1% | |
| without crop | 38.2% | −21.9pp |
| without colour jitter | 55.4% | −4.7pp |
| without greyscale | 55.7% | −4.4pp |
| without Gaussian blur | 60.2% | +0.1pp |
| without flip | 62.3% | +2.2pp |

RandomResizedCrop matters most by a wide margin, and removing it costs 21.9 points, in line with the paper. Treating different crops of one image as equivalent creates the hardest and most informative positive pairs, and without crop the two views share nearly all their spatial content, so the contrastive signal collapses.

Colour jitter (−4.7pp) and greyscale (−4.4pp) build colour invariance, and without them the encoder can use colour as a shortcut for structure. Gaussian blur (+0.1pp) and flip (+2.2pp) have negligible or slightly positive effects at this scale. At 32×32 the blur kernel removes most of the detail in a CIFAR image, and left-right symmetry is already common in the dataset, which fits the general pattern that augmentation schedules tuned for large images are too aggressive for small-image benchmarks.

## Temperature sensitivity

![Temperature ablation](plots/temperature_ablation.png)

| τ | accuracy | change from τ=0.5 |
|--:|--:|--:|
| 0.1 | 62.7% | +2.6pp |
| 0.3 | 61.6% | +1.5pp |
| 0.5 | 60.1% | |
| 0.7 | 60.3% | +0.2pp |
| 1.0 | 58.7% | −1.4pp |

τ=0.1 scores best at 62.7%, and the whole sweep spans about 4 points, small beside the effect of augmentation choice. The τ=0.5 used in pretraining was set for stable training with Adam at a small batch size. With 254 negatives against 4,094, a lower temperature sharpens the gradients enough for the encoder to tell hard negatives apart, which fits analyses of NT-Xent in which the best temperature tracks the expected cosine similarity of negative pairs, itself a function of batch size and dataset.

## Engineering notes

Linear evaluation extracts all 50,000 training and 10,000 test features once and caches them in memory, which cuts its wall time by about 15× with no effect on results, since the encoder is frozen. Checkpoints are saved every 10 epochs with the epoch in the filename and store the model and optimiser state, epoch and loss, so training resumes exactly. Default paths resolve relative to `__file__` with `pathlib.Path`, so the scripts run from any working directory. The linear evaluation script loads the full SimCLR model, keeps the encoder and discards the projection head, as the paper's protocol requires.

## Usage

Setup is in the root README. Checkpoints are written to `checkpoints/simclr/` and are not committed.

<details>
<summary>Commands and files</summary>

```bash
python train_simclr.py
python linear_eval.py --checkpoint checkpoints/simclr/simclr_epoch100.pt
python analysis.py --checkpoint checkpoints/simclr/simclr_epoch100.pt
```

| file | contents |
|:--|:--|
| `simclr.py` | encoder, projection head and NT-Xent loss |
| `train_simclr.py` | pretraining with checkpointing and logging |
| `linear_eval.py` | frozen-encoder linear evaluation |
| `analysis.py` | t-SNE, retrieval and label efficiency |
| `simclr_ablations.ipynb` | augmentation and temperature ablations (Kaggle T4) |
| `plots/` | the figures on this page |

</details>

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
