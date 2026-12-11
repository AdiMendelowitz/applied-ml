# SimCLR — Study Note (PyCharm version)

*Source: `simclr.py`, `train_simclr.py`, `linear_eval.py`, `simclr_ablations.ipynb`. Plain-markdown version of the Obsidian note — no callout folding, no mermaid.*

**Review ladder:** Day 0 (read only) -> Day 1 (attempt Recall/Q&A before checking) -> Day 3 -> Day 7 -> Day 14.

![SimCLR overview diagram](diagrams/simclr-diagram.svg)

---

## Contents
1. Augmentation & two views
2. Projector — why it exists
3. NT-Xent loss, step by step
4. Training pipeline gotchas
5. Linear evaluation protocol
6. Ablation results
7. Interview bank
8. Quick reference

---

## 1. Augmentation & two views
*~6 min*

**TL;DR:** SimCLR's whole training signal comes from teaching an encoder that two differently-augmented crops of the same image should map close together, and everything else in the batch should map far apart. No labels involved anywhere.

- `SimCLRAugmentation` is a plain callable, not an `nn.Module` — it has no learnable parameters, just deterministic-random image transforms.
- **`RandomResizedCrop(scale=(0.2, 1.0))` is the single most important augmentation.** It forces the encoder to recognize an object across scale and position — two crops of the same image can show entirely different regions, so the model can't cheat by memorizing location.
- `RandomApply([ColorJitter(...)], p=0.8)`: fires 80% of the time, not always. If color jitter always applied, fine — but applying it probabilistically leaves some clean color signal so the model doesn't learn to ignore color entirely, only to stop relying on it as the primary cue.
- `kernel_size = max(image_size // 10 | 1, 3)` — two small tricks: `//10` approximates the paper's "10% of image width" recommendation for blur kernel size; `| 1` (bitwise OR) forces the result odd, since `GaussianBlur` requires an odd kernel.

**Critical mistake — same random seed for both views:** If `torch.manual_seed()` is called between the two `SimCLRAugmentation` calls for a single image, both views come out identical — there's no contrastive signal left, and training silently does nothing useful. Never seed between the two augmentation calls.

---

## 2. Projector — why it exists
*~7 min*

**TL;DR:** The contrastive loss trains on the projector's output `z`, but every downstream task uses the encoder's output `h` instead — and this is intentional, not a shortcut.

```
image -> encoder -> h (512-d)  ->  projector -> z (128-d)  ->  NT-Xent loss
                    |
                    +-- this is what fine-tuning/linear-eval actually use
```

- **ProjectionHead** = `Linear -> BatchNorm1d -> ReLU -> Linear`, no activation after the final layer (an activation there would distort the geometry NT-Xent depends on).
- **The core finding:** the contrastive objective forces the projector to discard information that distinguishes augmented views of the same image — crop location, color shift, orientation. That information is useless for matching two views of the same image, but genuinely useful for classification. By confining that destruction to the projector, the encoder's `h` retains it.
- The projector is called a "sacrificial head" — it absorbs the invariances the loss demands, protecting the encoder's representation quality. Downstream accuracy measurably *increases* when evaluation uses `h` instead of `z`.
- `encoder.children()[:-1]` drops only the final `fc` classification layer from a torchvision ResNet, keeping everything through `AdaptiveAvgPool2d`. `weights=None` — random init, not ImageNet-pretrained, because using pretrained weights would confound the experiment (you couldn't tell how much of downstream accuracy came from contrastive pretraining vs. ImageNet supervision).

**Recall:** If you're fine-tuning downstream, do you start from `h` or `z`?
Answer: Always `h` (encoder output). `z` (projector output) has had view-distinguishing information deliberately stripped out by the contrastive objective — exactly the information a downstream classifier often needs.

---

## 3. NT-Xent loss, step by step
*~10 min — the mathematical core, worth the time*

**TL;DR:** NT-Xent is cross-entropy in disguise. Given one embedding, the "task" is to correctly pick its one true positive out of `2N-1` candidates in the batch — an ordinary classification problem where the batch itself is the class set.

**Step by step, for a batch of N images (2N augmented views total):**

| Step | Operation | Shape |
|---|---|---|
| 1 | `z = normalize(cat([z_i, z_j]))` — L2-normalize every embedding | (2N, D) |
| 2 | `sim = z @ z^T / tau` — pairwise cosine similarity / temperature | (2N, 2N) |
| 3 | mask the diagonal to -inf (a sample can't be its own match) | (2N, 2N) |
| 4 | build `labels`: row i's positive is at i+N; row i+N's positive is at i | (2N,) |
| 5 | `F.cross_entropy(sim, labels)` | scalar |

- **Why `z @ z^T` is cosine similarity, not just a dot product:** because every row was L2-normalized first, `||z||=1` for all rows, so `u^T v = cos(u,v)/(||u|| ||v||) = cos(u,v)`.
- **Critical — why the diagonal must be masked:** without it, every sample's strongest "match" is itself, trivially dominating the softmax and making the loss meaningless.
- **Why divide by temperature tau before the softmax:**

| tau | Effect |
|---|---|
| Low (0.1) | similarities amplified -> sharp softmax -> harsh penalty for near-misses -> stronger signal |
| High (1.0) | similarities compressed -> soft, lenient softmax -> weaker signal |

- **Why more negatives help:** with N=256, each sample has 510 negatives to push away; with N=4096, it has 8190. More negatives = richer gradient signal = better representations — this is SimCLR's fundamental batch-size dependency, and the exact limitation MoCo's decoupled negative queue was built to remove.

**Interview line — explain NT-Xent in one breath:** "It's cross-entropy applied to cosine similarities. Concatenate both augmented views into one 2N-row batch, L2-normalize, compute all pairwise cosine similarities, mask out self-similarity, and treat the correct augmented pair as the target class out of 2N-1 candidates. `F.cross_entropy` gives numerically stable log-softmax for free."

---

## 4. Training pipeline gotchas
*~5 min*

**TL;DR:** The standard `zero_grad -> forward -> backward -> step` loop applies here too — the SimCLR-specific traps are all about batch construction, not the optimizer.

- **Critical — `drop_last=True` is mandatory** in the DataLoader. NT-Xent's `labels` tensor is built assuming exactly N samples per batch (`labels = [N,...,2N-1, 0,...,N-1]`). A partial final batch breaks those index assumptions.
- **`model.forward(x)` vs `model(x)`:** calling `.forward()` directly bypasses `nn.Module.__call__`, which is what fires registered hooks and manages train/eval-dependent behaviour. Always call the model as `model(x)`.
- **Optimizer scope:** `Adam(model.parameters())` during pretraining includes both encoder and projector — both get updated every step, since the loss needs both to be trained end-to-end.

---

## 5. Linear evaluation protocol
*~9 min*

**TL;DR:** Linear eval answers one narrow question: is the pretrained representation linearly separable? Freezing an encoder correctly needs two independent mechanisms — missing either is a silent bug, not a crash.

| Protocol | Encoder | Classifier | Measures |
|---|---|---|---|
| Linear eval | frozen | `nn.Linear` (trained) | linear separability of representations |
| Fine-tuning | unfrozen | any (trained) | transfer-learning upper bound |
| KNN eval | frozen | k-NN, no training | geometric structure of the space |

**Critical — two freezing mechanisms, both required:**
`param.requires_grad = False` stops gradients from being computed/stored — the optimizer can't update the encoder even by accident.
`encoder.eval()` switches BatchNorm from batch statistics to the running statistics learned during pretraining.
Missing either causes a silent bug: freeze without `eval()` -> BatchNorm keeps recomputing stats from the small labeled dataset, drifting the normalization away from what pretraining learned, even though the weights never change. `eval()` without freezing -> gradients still flow; if the encoder ends up in the optimizer, its weights update anyway.

- **Extract-once caching:** the frozen encoder always returns the same features for the same image, so running it fresh every linear-eval epoch is wasted compute. Extracting once and caching on CPU turns `epochs x dataset_size` encoder passes into one pass — roughly a 15-40x speedup for the linear training phase on CIFAR-10.
- **Why SGD, not Adam, for the linear head:** linear eval is a benchmark protocol, not a metric to maximize. The paper specifies SGD + Nesterov momentum, `lr=0.1`, `weight_decay=0`. Adam would score slightly higher but the number would no longer be comparable to published results — reproduce the protocol exactly when the point is comparability.
- **Lighter augmentation for linear eval than pretraining:** only crop + flip on the linear-eval train set, nothing on test. Using pretraining-strength jitter/blur here would inflate accuracy beyond what the frozen representation alone earns.
- **`map_location="cpu"`** on every checkpoint load — makes the checkpoint loadable regardless of which device it was saved on; move to the target device explicitly afterward.

**Reference numbers (CIFAR-10, ResNet-18 encoder):**

| Encoder state | Expected accuracy |
|---|---|
| Random / untrained | 30-40% |
| SimCLR-pretrained, 100 epochs | 75-85% |
| SimCLR-pretrained, 200 epochs | 82-88% |
| Fully supervised baseline | ~93% |

Below ~70% typically signals a pretraining problem: weak augmentation, misconfigured temperature, or too small a batch for meaningful negative counts.

---

## 6. Ablation results
*~7 min — your own experimental data*

**TL;DR:** Crop is non-negotiable (-22.2 pp without it); color jitter and grayscale matter substantially; blur and flip are close to irrelevant at CIFAR-10's 32x32 resolution.

**Augmentation ablation** (baseline 60.4% top-1):

| Condition removed | Top-1 | Delta vs baseline |
|---|---|---|
| none (all augs, baseline) | 60.4% | — |
| Crop | 38.2% | **-22.2 pp** |
| Color jitter | 53.6% | -6.8 pp |
| Grayscale | 56.2% | -4.1 pp |
| Gaussian blur | 61.9% | +1.5 pp |
| Horizontal flip | 61.7% | +1.3 pp |

- **Why crop dominates:** without it, both views are the same full image, just deterministically resized — nearly identical, so the contrastive task becomes trivial and the encoder can "win" by learning to copy inputs rather than extract semantic structure (representation collapse).
- **Why blur/flip barely matter here:** at 32x32, `GaussianBlur(kernel=3)` has minimal perceptual effect — blur matters far more at ImageNet's 224x224. CIFAR-10 classes are mostly left-right symmetric, so flip invariance is learned incidentally without needing the explicit augmentation.

**Temperature ablation** (fixed full augmentation, batch 512):

| tau | Top-1 |
|---|---|
| **0.1** | **62.75%** (best) |
| 0.3 | 61.63% |
| 0.5 | 60.09% (paper's default) |
| 0.7 | 60.31% |
| 1.0 | 58.71% |

**Why tau=0.1 wins here but the paper recommends tau=0.5:** The paper's tau=0.5 default assumes large-batch training (4,096 samples -> 8,190 negatives per sample), where the task is already hard at that temperature. At batch 512 (1,022 negatives), the task is inherently easier, so a lower temperature is needed to restore equivalent difficulty. Rule of thumb: optimal temperature scales down with batch size. Don't copy tau from a paper using a 4x larger batch than yours.

---

## 7. Interview bank
*~8 min — attempt each before checking*

**Q: Why does the encoder use `h`, not `z`, for downstream tasks?**
A: The contrastive loss forces the projector to discard information that's irrelevant to matching augmented views (crop location, color, orientation) — information that's actually useful for classification. Confining that loss to the projector protects the encoder's representation, so `h` retains more of what downstream tasks need.

**Q: Why is NT-Xent described as "cross-entropy in disguise"?**
A: It reframes contrastive learning as multi-class classification: given one embedding, identify its one true positive out of 2N-1 candidates drawn from the current batch. `F.cross_entropy` handles this directly, with the batch itself acting as the (changing) set of classes.

**Q: Name the two mechanisms required to correctly freeze an encoder, and what each one alone misses.**
A: `requires_grad=False` stops gradient flow but doesn't fix BatchNorm's behaviour. `eval()` locks BatchNorm to running statistics but doesn't stop gradients. Missing either causes a silent correctness bug, not a crash — you have to use both.

**Q: Why does linear evaluation use SGD instead of Adam?**
A: Linear eval is a benchmark protocol meant to produce numbers comparable across papers, not a score to maximize. The original paper specifies SGD + Nesterov at lr=0.1 with zero weight decay; deviating (e.g., to Adam) may score higher but breaks comparability to published results.

---

## 8. Quick reference
*~3 min*

**Key takeaways, ranked by how often they get missed in practice:**
1. Projector is sacrificial — always evaluate/fine-tune from `h`, never `z`.
2. NT-Xent is cross-entropy; the batch size *is* the negative-set size.
3. Augmentation hierarchy: crop >> jitter >> grayscale >> blur ~= flip.
4. Optimal temperature scales down with smaller batch size.
5. Extract-once caching is a general pattern for any frozen-backbone evaluation, not SimCLR-specific.
6. Freezing an encoder needs both `requires_grad=False` and `.eval()`.

**Run details for the ablation numbers above:** ResNet-18 encoder, CIFAR-10, 50 pretrain epochs, 40 eval epochs, batch size 512, T4 GPU, SimCLR v2 projector.

**Reference:** Chen, Kornblith, Norouzi, Hinton, *A Simple Framework for Contrastive Learning of Visual Representations* (SimCLR), ICML 2020 — arXiv:2002.05709.
