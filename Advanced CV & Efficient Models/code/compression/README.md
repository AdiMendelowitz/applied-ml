# Model compression

Three compression techniques applied to a ResNet-18 trained from scratch on CIFAR-10 (93.43% top-1, 11.17M parameters, 42.70 MB). Every benchmark runs on a CPU, and latency is the single-sample median over 100 runs.

| Method | Params | Size | Latency | Top-1 |
|:--|--:|--:|--:|--:|
| ResNet-18, FP32 baseline | 11.17M | 42.70 MB | 9.47 ms | 93.43% |
| Static INT8 (PTQ) | 11.17M | 10.80 MB | 6.21 ms | 93.44% |
| Dynamic INT8 | 11.17M | 42.69 MB | 18.80 ms | 93.44% |
| 40% L1 unstructured pruning | 11.17M | 42.70 MB | 9.47 ms | 93.27% |
| SmallCNN, distilled | 0.17M | 0.65 MB | 0.86 ms | 78.33% |
| SmallCNN, CE baseline | 0.17M | 0.65 MB | 0.84 ms | 78.97% |

Static PTQ is the most practical choice for this architecture, with 3.95x less memory, a 1.52x speedup, no loss of accuracy and no retraining. Distillation cuts parameters 65.6x and latency 14.4x at a cost of 15.10 points, and at this compression ratio it does no better than training the student on labels alone. Distillation yields a different architecture, so its rows do not compare directly with the quantisation and pruning rows, which all keep the ResNet-18 weights. Pruning leaves latency at the baseline because unstructured sparsity gives no CPU speedup without sparse kernels.

## Knowledge distillation

A SmallCNN student with 170,378 parameters, 65.6x fewer than the teacher and with no skip connections, learns to match the ResNet-18 teacher's output distribution (Hinton, Vinyals and Dean, [arXiv:1503.02531](https://arxiv.org/abs/1503.02531)). The loss combines the soft-target KL term with cross-entropy, where `z_s` and `z_t` are the student and teacher logits, `T` the temperature and `alpha` the weight of the KL term. The `T^2` factor rescales the gradients so that `alpha` behaves the same at every temperature.

```
L = alpha * T^2 * KL(softmax(z_t/T) || softmax(z_s/T)) + (1 - alpha) * CE(z_s, y)
```

```mermaid
%%{init: {"theme": "base", "themeVariables": {"lineColor": "#94a3b8", "fontSize": "14px", "primaryTextColor": "#1f2937", "edgeLabelBackground": "#ffffff"}}}%%
flowchart LR
    B1["Block 1<br/>Conv 3->32, 3x3, BN, ReLU<br/>MaxPool(2) to 16x16"] --> B2["Block 2<br/>Conv 32->64, 3x3, BN, ReLU<br/>MaxPool(2) to 8x8"]
    B2 --> B3["Block 3<br/>Conv 64->256, 3x3, BN, ReLU<br/>AdaptiveAvgPool to 1x1"]
    B3 --> L["Linear(256, 10)"]
    classDef conv fill:#ecfdf5,stroke:#6ee7b7,stroke-width:1px,color:#1f2937
    classDef head fill:#fdf2f8,stroke:#f9a8d4,stroke-width:1px,color:#1f2937
    class B1,B2,B3 conv
    class L head
```

| Model | Params | Size | Latency | Top-1 |
|:--|--:|--:|--:|--:|
| ResNet-18, teacher | 11,173,962 | 42.63 MB | 12.44 ms | 93.43% |
| SmallCNN, distilled | 170,378 | 0.65 MB | 0.86 ms | 78.33% |
| SmallCNN, CE baseline | 170,378 | 0.65 MB | 0.84 ms | 78.97% |

The CE-only baseline beats the distilled student by 0.64 points with these hyperparameters, which fits the capacity-gap view. At 65x compression the student's capacity is the binding constraint, and with `alpha=0.3` the KL term adds noise to the dominant CE signal that the extra inter-class information in the soft targets does not offset. A larger student or a higher `alpha` would be expected to move the gap in distillation's favour.

[`visualize_soft_targets.py`](visualize_soft_targets.py) plots the teacher's softmax at T = 1, 2, 4 and 8. At T=1 the correct class takes almost all the probability. At T=4 the similarity between classes shows, with a cat sample giving real weight to dog and deer and a ship sample spreading towards airplane and truck. At T=8 the distribution nears uniform and the class signal fades, which is why T=4 is the operating temperature.

<details>
<summary>Hyperparameters and commands</summary>

| Parameter | Value |
|:--|:--|
| Temperature T | 4.0 |
| KL weight alpha | 0.3 |
| CE weight (1 - alpha) | 0.7 |
| Epochs | 30 |
| Batch size | 128 |
| Optimiser | Adam (lr=1e-3) |
| Scheduler | CosineAnnealingLR |

Distillation and the CE baseline train in `distillation-kaggle.ipynb` on a Kaggle T4 (about 25 minutes) with the `resnet_input` dataset attached. The benchmark and the soft-target plot run locally on a CPU, and the plot needs the teacher checkpoint.

```bash
python "Advanced CV & Efficient Models/code/compression/inference_benchmark.py"
python "Advanced CV & Efficient Models/code/compression/visualize_soft_targets.py"
```

</details>

## Post-training quantisation

PTQ is applied to the ResNet-18 checkpoint with `torch.ao.quantization`, following Jacob et al. ([CVPR 2018](https://arxiv.org/abs/1712.05877)), and both dynamic and static schemes are evaluated on a CPU.

```
x_int = clamp(round(x_float / scale) + zero_point, q_min, q_max)
```

Dynamic quantisation stores weights as INT8 and quantises activations at run time on each forward pass. PyTorch cannot apply it to Conv2d, so only the final Linear layer (5,120 of 11.17M parameters) is quantised, the size barely changes and dequantisation overhead slows the convolution-heavy model down. Static PTQ fuses each convolution with its batch norm to avoid intermediate requantisation, then calibrates the activation observers on 100 training batches (12,800 samples), with per-channel weight quantisation and per-tensor unsigned INT8 activations.

| Method | Size | Latency | Top-1 | Change |
|:--|--:|--:|--:|--:|
| FP32 baseline | 42.70 MB | 9.47 ms | 93.43% | |
| INT8 dynamic, Linear only | 42.69 MB | 18.80 ms | 93.44% | +0.01 |
| INT8 static (PTQ) | 10.80 MB | 6.21 ms | 93.44% | +0.01 |

Static PTQ shrinks the model 3.95x and speeds it up 1.52x with no measurable loss, in line with the well-calibrated INT8 results on ResNet-class models in Nagel et al. (2021).

```bash
python "Advanced CV & Efficient Models/code/compression/quantization.py"
```

## Unstructured pruning

L1 magnitude pruning (Han et al., [NeurIPS 2015](https://arxiv.org/abs/1506.02626)) is applied to every Conv2d weight with `torch.nn.utils.prune.l1_unstructured`. The network is then fine-tuned for 5 epochs with SGD (lr=1e-3, momentum=0.9, weight_decay=5e-4) with the masks fixed, and `prune.remove` makes the masks permanent.

| Target sparsity | Actual | Before fine-tuning | After | Against baseline |
|:--|--:|--:|--:|--:|
| 0% (baseline) | 0.0% | 93.43% | 93.43% | |
| 20% | 20.0% | 93.45% | 93.17% | -0.26 |
| 40% | 40.0% | 93.21% | 93.27% | -0.16 |
| 60% | 60.0% | 91.56% | 93.16% | -0.27 |

Five epochs of fine-tuning bring every sparsity level back to within 0.27 points of the dense model, and at 60% they close a 1.87-point drop. None of this reaches run time, though, because unstructured pruning zeroes single weights inside a dense float32 tensor without changing its shape, and CPU kernels multiply zeros like any other value. Real size and latency savings would need structured pruning that removes whole filters or channels. Pruning runs in `pruning_kaggle.ipynb` on a Kaggle T4 with the `resnet_input` dataset attached.

<details>
<summary>Files</summary>

| File | Contents |
|:--|:--|
| `distillation.py` | SmallCNN student, distillation loss, `build_student` factory |
| `train_distillation.py` | Training script with distillation and CE baseline modes |
| `quantization.py` | Dynamic and static INT8 post-training quantisation |
| `inference_benchmark.py` | Teacher against student latency and accuracy |
| `visualize_soft_targets.py` | Soft-target distributions at T = 1, 2, 4, 8 |
| `distillation-kaggle.ipynb` | Distillation training notebook (Kaggle T4) |
| `pruning_kaggle.ipynb` | L1 unstructured pruning notebook (Kaggle T4) |

</details>

## References

- Hinton, G., Vinyals, O., and Dean, J. (2015). Distilling the Knowledge in a Neural Network. arXiv:1503.02531.
- Han, S., Pool, J., Tran, J., and Dally, W. (2015). Learning both Weights and Connections for Efficient Neural Networks. NeurIPS 2015.
- Jacob, B. et al. (2018). Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference. CVPR 2018.
- Nagel, M. et al. (2021). A White Paper on Neural Network Quantization. arXiv:2106.08295.
