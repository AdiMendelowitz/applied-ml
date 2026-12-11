# ViT-Tiny on CIFAR-10

A from-scratch ViT-Tiny trained on CIFAR-10 to 86.70% test accuracy, with attention visualisation, error analysis and a comparison against the project's ResNet-18.

| model | test accuracy | parameters | training |
|:--|--:|--:|:--|
| ViT-Tiny | 86.70% | 5.36M | about 46 min, 100 epochs on a Kaggle T4 |
| ResNet-18 | 93.43% | 11.2M | 50 epochs on a T4, time not recorded |

The 6.7-point gap fits Dosovitskiy et al. (2021), who show that ViTs need far more data than CNNs to match them, and CIFAR-10's 50,000 training images are well below that point. ViT-Tiny gets there with 52% fewer parameters than ResNet-18.

## Architecture

The configuration follows DeiT-Tiny (Touvron et al., 2021).

```mermaid
%%{init: {"theme": "base", "themeVariables": {"lineColor": "#94a3b8", "fontSize": "14px", "primaryTextColor": "#1f2937", "edgeLabelBackground": "#ffffff"}}}%%
flowchart LR
    IN["image<br/>32×32×3"] --> P["64 patches, 4×4<br/>Conv2d embed to 192"]
    P --> T["CLS token<br/>+ positional embeddings"]
    T --> B["12 Pre-LN blocks<br/>3 heads, MLP ratio 4"]
    B --> H["CLS output<br/>Linear 192→10"]
    classDef io fill:#eef2ff,stroke:#a5b4fc,stroke-width:1px,color:#1f2937
    classDef conv fill:#ecfdf5,stroke:#6ee7b7,stroke-width:1px,color:#1f2937
    classDef norm fill:#fff7ed,stroke:#fdba74,stroke-width:1px,color:#1f2937
    classDef head fill:#fdf2f8,stroke:#f9a8d4,stroke-width:1px,color:#1f2937
    class IN io
    class P,T norm
    class B conv
    class H head
```

Each image is cut into 64 non-overlapping 4×4 patches. A learnable CLS token is prepended, learned positional embeddings are added, and the class is read from the CLS token after 12 layers of multi-head self-attention. The blocks use Pre-LN (LayerNorm before each sublayer), the DeiT convention, which gives more stable gradients than the Post-LN of the original ViT. Attention runs through `F.scaled_dot_product_attention`, which uses Flash Attention on compatible hardware. Dropout is 0.1 in training and attention dropout 0.0, for 5,356,234 parameters in total.

The MLP layers hold about 66% of the parameters, since their size grows as `embed_dim x mlp_ratio x embed_dim`. The parts that matter most conceptually, the CLS token (192), positional embeddings (about 12,500) and patch embedding (about 9,400), are negligible by count. For comparison, ResNet-18 with its 3×3 CIFAR stem has 11,173,962 parameters, of which its 10-class head holds only about 5,100 (512 x 10 + 10), and most sit in the later stages where channels reach 256 and 512.

<details>
<summary>Parameter budget</summary>

| component | params | breakdown |
|:--|--:|:--|
| patch embedding | ~9,400 | Conv2d: 192 x 3 x 4 x 4 + biases |
| QKV projections (x12) | ~1.33M | 12 x (192 x 576) |
| output projections (x12) | ~0.44M | 12 x (192 x 192) |
| MLP layers (x12) | ~3.54M | 12 x (192x768 + 768x192) |
| LayerNorm (x24) | ~9,200 | 24 x 192 x 2 (scale + bias) |
| positional embeddings | ~12,500 | 65 x 192 (64 patches + CLS) |
| CLS token | 192 | |
| classification head | ~1,930 | 192 x 10 + 10 |
| total | ~5.36M | |

</details>

## Training

Training ran on a Kaggle T4 under PyTorch 2.5 with mixed precision (AMP) and batch size 128. The optimiser is AdamW (b1=0.9, b2=0.999) at a peak learning rate of 1e-3 with weight decay 0.05, which skips biases, LayerNorm parameters, the CLS token and positional embeddings, following Loshchilov and Hutter (2019). Decaying the CLS token or positional embeddings would shrink them regardless of what they have learned. The schedule is a 10-epoch linear warmup and then cosine annealing over the other 90 epochs, and the warmup keeps early training stable while attention weights are still untrained.

ViTs lack the locality and translation equivariance built into CNNs, so they need heavy regularisation on a dataset this small.

| technique | setting |
|:--|:--|
| TrivialAugmentWide | default |
| MixUp | alpha=0.2 |
| CutMix | alpha=1.0 |
| RandomErasing | p=0.25 |
| dropout | p=0.1 after each MLP and residual sublayer |
| label smoothing | eps=0.1 |
| gradient clipping | max norm 1.0 |
| weight decay | 0.05 on non-bias parameters |

![Training history](outputs/evaluation/training_history.png)

Train accuracy swings by 20 to 80% from epoch to epoch while test accuracy rises smoothly from about 50% at epoch 10 to 86.70% at epoch 96. MixUp and CutMix cause this, since the model trains against mixed-label targets and is scored on clean images, so only the test curve tracks convergence. ResNet's curves are smooth between learning-rate steps. Its test accuracy jumps from 79.12% to 91.37% at the first step (epoch 20 to 21) and is within 0.2 points of its best by epoch 40 of 50, while train accuracy pulls 6 points ahead by the end. ResNet trains on light augmentation (random crop and flip), and ViT needs mixed augmentation that makes its training metrics noisy.

<details>
<summary>Optimiser parameter groups</summary>

```python
decay_params    = [p for n, p in model.named_parameters()
                   if not any(nd in n for nd in ['bias', 'norm', 'cls_token', 'pos_embed'])]
no_decay_params = [p for n, p in model.named_parameters()
                   if any(nd in n for nd in ['bias', 'norm', 'cls_token', 'pos_embed'])]

optimizer = AdamW([
    {'params': decay_params,    'weight_decay': 0.05},
    {'params': no_decay_params, 'weight_decay': 0.0},
], lr=1e-3)
```

</details>

## Per-class results

![Per-class accuracy](outputs/evaluation/per_class_accuracy.png)

| class | accuracy | correct |
|:--|--:|--:|
| airplane | 89.4% | 894 |
| automobile | 94.4% | 944 |
| bird | 85.3% | 853 |
| cat | 69.5% | 695 |
| deer | 82.7% | 827 |
| dog | 79.6% | 796 |
| frog | 90.8% | 908 |
| horse | 92.2% | 922 |
| ship | 92.2% | 922 |
| truck | 91.0% | 910 |
| overall | 86.71% | 8,671 |

Each class has 1,000 test images. The training loop recorded 86.70% for the best checkpoint (epoch 96), and the per-class evaluation of that checkpoint counts 8,671 of 10,000, so the two passes differ by one image.

Cat (69.5%) and dog (79.6%) are the only classes below the overall figure, and eight of ten classes exceed 85%. The gap to ResNet-18 comes mostly from one hard pair, while ViT holds up on classes with distinctive texture or shape (automobile 94.4%, frog 90.8%, ship 92.2%).

![Confusion matrix](outputs/evaluation/confusion_matrix.png)

| true class | predicted as | count |
|:--|:--|--:|
| cat | dog | 146 |
| dog | cat | 112 |
| deer | horse | 60 |
| truck | automobile | 48 |
| deer | bird | 43 |

The cat and dog confusions run both ways (146 and 112), 19% of all errors between them, which points to a hard class boundary at 32×32 more than a bias in one direction. Deer is the only class with two large confusion targets, horse and bird.

## Error analysis

| sample predictions | misclassified samples |
|:--:|:--:|
| ![Sample predictions](outputs/evaluation/sample_predictions.png) | ![Misclassified samples](outputs/evaluation/misclassified_samples.png) |

Looking through the 1,329 misclassified images (13.3% error) shows three kinds of failure. Some images lose the deciding detail at 32×32, such as a cat seen from a low angle with a bird-like silhouette, or a distant deer on grass with a horse's leg-and-body profile, and any classifier at this resolution would miss them. Several ships photographed bow-on at a low angle become airplanes, since a wide hull against sky looks like an aircraft, which suggests the model leans on global contour gathered through the CLS token more than on local texture. Tight close-ups of cat faces sometimes become frogs, because a round face, open mouth and green background give a patch distribution close to frog, and this should fade at higher resolution. Cat predictions carry the lowest confidence (0.57 to 0.73) and distinctive classes the highest (frog 0.94, horse 0.92), so the model's uncertainty tracks the real difficulty.

## Attention

| CLS attention by head, layer 12 | CLS attention across layers | attention rollout |
|:--:|:--:|:--:|
| ![Per-head attention, layer 12](attention_maps/attn_layer12_heads.png) | ![Attention across layers](attention_maps/attn_all_layers.png) | ![Attention rollout](attention_maps/attn_rollout.png) |

`visualize_attention.py` draws the CLS token's attention per head and per layer, and the rollout of Abnar and Zuidema (2020), which multiplies attention through the layers to show which patches reach the class token.

## Comparison with ResNet-18

ResNet-18 leads by 6.7 points (93.43% against 86.70%). On 50,000 images the locality and translation equivariance built into convolutions are worth more than attention's flexibility, since ViT has to learn those relationships from data. ViT comes closest on classes with consistent global shapes (automobile, frog, ship), where attention over the whole image is competitive, and falls furthest behind on cat and deer, where fine local texture decides and attention across 64 patches gives too little signal.

ViT-Tiny has fewer parameters than ResNet-18, but attention does more work per parameter. Convolution costs O(k^2 x C_in x C_out x H x W), so with k=3 most compute is O(9 x C^2) per position, while self-attention costs O(n^2 x d) for n tokens of dimension d. Here n=65, and the 65x65 matrix is computed for every head, layer and batch. At 224×224 with 16×16 patches n is 197, the quadratic term dominates and ViT falls further behind ResNets, which also benefit from years of cuDNN convolution kernels. ResNet-18's training time was not recorded, so no speed ratio is quoted.

Dosovitskiy et al. (2021) show ViT trailing ResNets when pretrained on ImageNet (1.3M images), roughly level at ImageNet-21K (14M) and ahead at JFT-300M. CIFAR-10's 50,000 images are more than two orders of magnitude below that crossover, so a gap is expected. Each 3×3 convolution assumes nearby pixels are related and shares its filter across positions, while ViT starts with no such assumption and has to learn which of the 65x65 = 4,225 patch pairs matter, which at 5,000 images per class it never fully does.

## Usage

Setup is in the root README. The 86.70% run is `vit-cifar10-kaggle.ipynb` on a Kaggle GPU (T4 x2 accelerator), which saves checkpoints to `/kaggle/working/`. With the checkpoint at `checkpoints/best_vit_cifar10.pth` (not committed), `python evaluate_vit.py` and `python visualize_attention.py` run on CPU.

<details>
<summary>Configuration, CPU options and files</summary>

```python
img_size:     32     # CIFAR-10 image size
patch_size:   4      # 4x4 patches -> 64 patches total
embed_dim:    192    # embedding dimension
depth:        12     # transformer blocks
num_heads:    3      # attention heads
dropout:      0.1    # regularisation
```

```python
num_epochs:    100   # reduce to 50 for a quick test (~70-75% accuracy)
batch_size:    64    # CPU-efficient; use 128 on GPU
learning_rate: 0.001 # peak LR after warmup
weight_decay:  0.05  # AdamW regularisation
warmup_epochs: 10    # linear warmup
num_workers:   0     # set to 4 on GPU
```

Only the GPU row below was measured; the CPU rows are estimates.

| setup | accuracy | time |
|:--|--:|--:|
| 50 epochs, CPU | 70-75% | 6-12 hours |
| 100 epochs, CPU | 75-80% | 12-24 hours |
| 100 epochs, GPU | 86.70% | ~46 min |

To speed up CPU training, in order of impact: cut to `num_epochs=50` (about half the time, about 70-75%), use `batch_size=32`, comment out the AutoAugment transform in `get_cifar10_dataloaders()` (about 10-15% faster, slightly lower accuracy), or shrink the model to `embed_dim=96`, `depth=6`, `num_heads=2` (roughly 4x faster, about 65-70%).

| file | contents |
|:--|:--|
| `vit.py` | ViT-Tiny for local CPU training |
| `vit-cifar10-kaggle.ipynb` | GPU training notebook behind the 86.70% result |
| `vit-attention-viz-kaggle.ipynb` | attention visualisation notebook |
| `train_vit_cifar10.py`, `config_vit_cifar10.py` | CPU training script and its configuration |
| `evaluate_vit.py` | post-training evaluation and metrics |
| `visualize_attention.py` | attention maps and rollout |
| `vit_results.png` | training curves and per-class plot from the Kaggle run |
| `attention_maps/`, `outputs/evaluation/` | the figures on this page |

</details>

## References

- Dosovitskiy, A., Beyer, L., Kolesnikov, A., Weissenborn, D., Zhai, X., Unterthiner, T., Dehghani, M., Minderer, M., Heigold, G., Gelly, S., Uszkoreit, J., & Houlsby, N. (2021). *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale*. ICLR 2021. [arXiv:2010.11929](https://arxiv.org/abs/2010.11929)
- Touvron, H., Cord, M., Douze, M., Massa, F., Sablayrolles, A., & Jegou, H. (2021). *Training data-efficient image transformers & distillation through attention*. ICML 2021. [arXiv:2012.12877](https://arxiv.org/abs/2012.12877)
- Loshchilov, I., & Hutter, F. (2019). *Decoupled Weight Decay Regularization*. ICLR 2019. [arXiv:1711.05101](https://arxiv.org/abs/1711.05101)
- Abnar, S., & Zuidema, W. (2020). *Quantifying Attention Flow in Transformers*. ACL 2020. [arXiv:2005.00928](https://arxiv.org/abs/2005.00928)

