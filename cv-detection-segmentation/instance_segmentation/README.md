# Instance segmentation and lesion analysis

From-scratch RoI Align, Hungarian matching loss, focal loss and a convolutional mask head, combined with fine-tuned Mask R-CNN and EfficientNet models for end-to-end dermoscopic lesion analysis on the ISIC 2018 challenge.

```mermaid
%%{init: {"theme": "base", "themeVariables": {"lineColor": "#94a3b8", "fontSize": "14px", "primaryTextColor": "#1f2937", "edgeLabelBackground": "#ffffff"}}}%%
flowchart LR
    IN["dermoscopic image"] --> S["Mask R-CNN<br/>ResNet-50-FPN"]
    S --> C["lesion crop<br/>224×224"]
    C --> E["EfficientNet-B0"]
    E --> OUT["7-class diagnosis"]
    classDef io fill:#eef2ff,stroke:#a5b4fc,stroke-width:1px,color:#1f2937
    classDef conv fill:#ecfdf5,stroke:#6ee7b7,stroke-width:1px,color:#1f2937
    classDef pool fill:#f5f3ff,stroke:#c4b5fd,stroke-width:1px,color:#1f2937
    classDef head fill:#fdf2f8,stroke:#f9a8d4,stroke-width:1px,color:#1f2937
    class IN,OUT io
    class S conv
    class C pool
    class E head
```

| module | contents | reference |
|:--|:--|:--|
| `hungarian_loss.py` | bipartite matching loss for set prediction with GIoU, L1 box regression, cross-entropy and scipy linear sum assignment | Carion et al., ECCV 2020 |
| `roi_align.py` | RoI Align with bilinear interpolation, from scratch in PyTorch | He et al., ICCV 2017 |
| `mask_head.py` | convolutional head producing per-instance binary masks | He et al., ICCV 2017 |
| `focal_loss.py` | alpha-balanced multi-class focal loss, exactly weighted CE at gamma=0 | Lin et al., ICCV 2017 |
| `isic_pipeline.py` | lesion segmentation and classification, chaining Mask R-CNN with EfficientNet | |

## Results

Full logs, per-class recall tables, training curves and analysis are in [`ISIC2018_results.md`](ISIC2018_results.md).

Lesion segmentation (Task 1) uses Mask R-CNN with a ResNet-50-FPN, trained on 2,594 images of ISIC 2018 Task 1 (`tschandl/isic2018-challenge-task1-data-segmentation`) with an 80/20 random split, 512 x 512 input and horizontal flip as the only augmentation.

| method | thresholded Jaccard (T=0.65) |
|:--|--:|
| ISIC 2018 challenge winner | 0.802 |
| best run (Run 5) | 0.7822 |
| estimated across runs | 0.780 +/- 0.003 |

Disease classification (Task 3) trains EfficientNet on HAM10000 (`kmader/skin-cancer-mnist-ham10000`), 7 classes, with a lesion-level stratified 80/20 split on `lesion_id`, 224 x 224 input, progressive unfreezing, CosineAnnealingLR and albumentations augmentation. The primary metric is balanced accuracy, the mean per-class recall.

| model | balanced accuracy | MEL recall |
|:--|--:|--:|
| ISIC 2018 challenge winner | 0.885 | |
| B0, weighted CE (Run 5) | 0.7457 | 0.624 |
| B0, focal loss gamma=2.0 (Run 6) | 0.7376 | 0.592 |
| B3, weighted CE (Run 7) | 0.7498 | 0.505 |

B0 has 4,016,515 parameters and B3 10,706,991. All results are validation estimates on a single random split. Identical configurations vary by about 2pp between runs, driven by the stochastic lesion-level split.

The end-to-end pipeline chains the Task 1 Mask R-CNN with the Run 5 EfficientNet-B0 and was evaluated on 50 HAM10000 validation images. Task 1 and HAM10000 use disjoint ISIC image ID ranges, so there is no Jaccard ground truth and segmentation is judged by eye.

| metric | value |
|:--|--:|
| detection failures | 0 / 50 (0.0%) |
| classification failures given detection | 15 / 50 (30.0%) |
| full pipeline success | 35 / 50 (70.0%) |
| pipeline balanced accuracy | 0.5219 |
| standalone classifier (Run 5) | 0.7457 |

The 22pp gap between the pipeline and the standalone classifier comes from the shift to crop-based input. EfficientNet-B0 was trained on full resized images and in the pipeline receives a tight crop, losing the context it relies on.

![Pipeline outputs](outputs/pipeline/pipeline_outputs.png)

## Notebooks

`isic2018-task1-segmentation.ipynb` trains and evaluates Mask R-CNN on Task 1. `isic2018-task3-classification.ipynb` covers EfficientNet training, the focal loss and B3 experiments, the confusion matrix and per-class F1. `isic_pipeline.ipynb` evaluates the pipeline and its failure cases on 50 HAM10000 images. Notebooks are committed without outputs (`nbstripout`), and the Kaggle links and full training logs are in `ISIC2018_results.md`.

## Setup and tests

Setup is in the root README. GPU training ran on a Kaggle T4, and the local scripts run on CPU. `pytest cv-detection-segmentation/instance_segmentation/ -v` runs 42 tests across three files.

| test file | tests | covers |
|:--|--:|:--|
| `test_hungarian.py` | 17 | GIoU bounds, cost matrix, assignment optimality, set prediction loss |
| `test_roi_align_mask_head.py` | 12 | output shape, bilinear interpolation, gradient flow |
| `test_focal_loss.py` | 13 | CE equivalence at gamma=0, monotone down-weighting, input validation |

<details>
<summary>Usage examples</summary>

Focal loss

```python
import torch
from focal_loss import focal_loss

logits  = torch.randn(32, 7)          # (N, C) raw model outputs
targets = torch.randint(0, 7, (32,))  # (N,) ground-truth class indices
alpha   = torch.tensor([1.5, 1.2, 0.8, 3.0, 1.1, 0.5, 4.0])  # per-class weights

loss = focal_loss(logits, targets, alpha, gamma=2.0)
```

Hungarian matching loss

```python
import torch
from hungarian_loss import SetPredictionLoss

criterion = SetPredictionLoss(num_classes=91)

pred_logits = torch.randn(2, 100, 92)   # (B, num_queries, num_classes + 1)
pred_boxes  = torch.rand(2, 100, 4)     # (B, num_queries, 4) normalised cx cy w h
targets = [
    {"labels": torch.tensor([1, 2]), "boxes": torch.rand(2, 4)},
    {"labels": torch.tensor([3]),    "boxes": torch.rand(1, 4)},
]

losses = criterion(pred_logits, pred_boxes, targets)
# losses: {"loss_ce": tensor, "loss_bbox": tensor, "loss_giou": tensor}
```

RoI Align

```python
import torch
from roi_align import RoIAlign

roi_align = RoIAlign(output_size=(7, 7), spatial_scale=1.0 / 16)

feature_map = torch.randn(1, 256, 32, 32)                      # (B, C, H, W)
boxes       = torch.tensor([[0, 10., 10., 50., 50.]])           # (N, 5): batch_idx x1 y1 x2 y2

features = roi_align(feature_map, boxes)                        # (N, 256, 7, 7)
```

End-to-end pipeline

```python
import torch
from isic_pipeline import ISICPipeline

# Both models must be pre-loaded and on the same device before passing to the pipeline.
pipeline = ISICPipeline(
    segment_model=seg_model,   # Mask R-CNN, expects [0, 1] float input
    class_model=cls_model,     # EfficientNet, expects ImageNet-normalised input
    img_size=224,
    score_threshold=0.5,
    jaccard_threshold=0.65,
)

image  = torch.rand(3, 512, 512)   # (3, H, W) float in [0, 1]
result = pipeline.predict(image)

print(result.class_label)          # predicted class index
print(result.class_probabilities)  # softmax probabilities, shape (C,)
print(result.detection_failed)     # True if Mask R-CNN found no lesion
```

</details>

## References

Carion, N. et al. End-to-End Object Detection with Transformers. ECCV 2020.
arXiv:2005.12872.

Codella, N. et al. Skin Lesion Analysis Toward Melanoma Detection 2018.
arXiv:1902.03368, 2019.

He, K. et al. Mask R-CNN. ICCV 2017. arXiv:1703.06870.

Lin, T.-Y. et al. Focal Loss for Dense Object Detection. ICCV 2017.
arXiv:1708.02002.

Tan, M. and Le, Q. EfficientNet: Rethinking Model Scaling for Convolutional
Neural Networks. ICML 2019. arXiv:1905.11946.

Tschandl, P., Rosendahl, C., and Kittler, H. The HAM10000 Dataset.
Scientific Data, 2018.

Zhu, X. et al. Deformable DETR: Deformable Transformers for End-to-End
Object Detection. ICLR 2021. arXiv:2010.04159.
