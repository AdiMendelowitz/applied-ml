# PCB defect detection with YOLOv8n

Ultralytics YOLOv8n, starting from its pretrained weights, fine-tuned on a six-class printed-circuit-board defect dataset. The detection metrics used to evaluate it are written from scratch in NumPy.

| Test set, 801 images, 1,621 instances | |
|:--|--:|
| mAP@0.5 | 0.9896 |
| mAP@0.5:0.95 | 0.6025 |
| Precision | 0.9769 |
| Recall | 0.9837 |

The model has 3,006,818 parameters and 8.1 GFLOPs and takes 6.0 MB on disk. It runs in 3.9 ms per image on a Tesla T4, or about 6 ms with pre- and post-processing. The 0.39 gap between the two mAP figures fits the difficulty of localising small defects, whose boxes span roughly 3 to 7% of the image width and height.

![Normalised confusion matrix over the six defect classes and background](plots/confusion_matrix_normalized.png)

![Training and validation losses, precision, recall and mAP over 50 epochs](plots/training_curves.png)

## Dataset

The six classes are mouse_bite, spur, missing_hole, short, open_circuit and spurious_copper, with roughly balanced instance counts. The 8,001 matched image-label pairs are split 80/10/10 at random with seed 42, and [`yolov8_pcb.md`](yolov8_pcb.md) documents where the data comes from.

## Metrics from scratch

[`metrics.py`](metrics.py) implements `compute_iou`, `non_max_suppression`, `compute_ap` and `compute_map` in NumPy, and [`test_metrics.py`](test_metrics.py) covers them with 25 unit tests on synthetic boxes.

```bash
python -m pytest "Advanced CV & Efficient Models/code/detection/" -v
```

<details>
<summary>Files</summary>

| File | Contents |
|:--|:--|
| `metrics.py` | IoU, non-maximum suppression, average precision and mAP |
| `test_metrics.py` | 25 unit tests for the metrics |
| `yolov8_pcb_kaggle.ipynb` | Kaggle training notebook |
| `yolov8_pcb.md` | Dataset, training configuration, test results, training dynamics and error analysis |
| `plots/` | Confusion matrices, precision-recall and F1 curves, and training curves |

</details>
