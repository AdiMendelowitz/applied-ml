# Efficient architectures

EfficientNet and ConvNeXt in PyTorch, built from `nn.Module` primitives with no `torchvision.models`, plus a tool that compares the theoretical and empirical receptive fields of both.

| File | Contents |
|:--|:--|
| [`efficientnet.py`](efficientnet.py) | EfficientNet-B0, B1 and B4 |
| [`convnext.py`](convnext.py) | ConvNeXt-Tiny, Small and Base |
| [`receptive_field_analysis.py`](receptive_field_analysis.py) | Theoretical and empirical receptive fields |

## EfficientNet

EfficientNet (Tan and Le, [ICML 2019](https://arxiv.org/abs/1905.11946)) scales width, depth and input resolution together through compound coefficients (phi_w, phi_d, phi_r) set from a baseline found by architecture search (B0). Every variant shares one block structure and changes only the channel counts, the number of block repeats per stage and the input resolution. That block is MBConv, the Mobile Inverted Bottleneck.

```mermaid
%%{init: {"theme": "base", "themeVariables": {"lineColor": "#94a3b8", "fontSize": "14px", "primaryTextColor": "#1f2937", "edgeLabelBackground": "#ffffff"}}}%%
flowchart TD
    IN["Input"] --> E["1x1 pointwise conv<br/>expand channels by expand_ratio, omitted when ratio=1"]
    E --> N1["BN + SiLU"]
    N1 --> D["kxk depthwise conv<br/>k=3 or 5, stride as specified per stage"]
    D --> N2["BN + SiLU"]
    N2 --> SE["Squeeze-Excitation<br/>se_ratio=0.25"]
    SE --> P["1x1 pointwise conv<br/>project back to out_channels"]
    P --> N3["BN"]
    N3 --> ADD(("+"))
    IN -. "residual, only when stride=1 and in_channels == out_channels" .-> ADD
    classDef io fill:#eef2ff,stroke:#a5b4fc,stroke-width:1px,color:#1f2937
    classDef conv fill:#ecfdf5,stroke:#6ee7b7,stroke-width:1px,color:#1f2937
    classDef norm fill:#fff7ed,stroke:#fdba74,stroke-width:1px,color:#1f2937
    classDef pool fill:#f5f3ff,stroke:#c4b5fd,stroke-width:1px,color:#1f2937
    classDef add fill:#f8fafc,stroke:#cbd5e1,stroke-width:1px,color:#1f2937
    class IN io
    class E,D,P conv
    class N1,N2,N3 norm
    class SE pool
    class ADD add
```

Squeeze-Excitation gates the channels. A global average pool reduces each channel to a scalar, a two-layer MLP bottleneck (`se_ratio=0.25`) with a sigmoid turns those into per-channel multipliers, and the block multiplies them in element-wise. Stochastic depth (drop path) rises linearly from 0.0 at the first block to 0.2 at the last, following the original paper's schedule.

| Variant | Width | Depth | Dropout | Params |
|:--|--:|--:|--:|--:|
| B0 | 1.0 | 1.0 | 0.2 | 5.3M |
| B1 | 1.0 | 1.1 | 0.2 | 7.8M |
| B4 | 1.4 | 1.8 | 0.4 | 19M |

```python
from efficient_architectures.efficientnet import efficientnet_b0

model = efficientnet_b0(num_classes=1000)
```

## ConvNeXt

ConvNeXt (Liu et al., [CVPR 2022](https://arxiv.org/abs/2201.03545)) starts from a ResNet-50 and applies a series of independently motivated training and architecture changes to close the gap with vision transformers. The result is a pure ConvNet that matches or beats Swin Transformer accuracy at lower inference cost.

```mermaid
%%{init: {"theme": "base", "themeVariables": {"lineColor": "#94a3b8", "fontSize": "14px", "primaryTextColor": "#1f2937", "edgeLabelBackground": "#ffffff"}}}%%
flowchart TD
    IN["Input<br/>C channels, H x W"] --> DW["7x7 depthwise conv<br/>groups=C"]
    DW --> LN["LayerNorm2d<br/>channel-wise, NCHW format"]
    LN --> PW1["1x1 pointwise conv<br/>expand to 4*C"]
    PW1 --> G["GELU"]
    G --> PW2["1x1 pointwise conv<br/>project back to C"]
    PW2 --> LS["Multiply by layer_scale<br/>per-channel learnable scalar, init=1e-6"]
    LS -- "stochastic depth on the block output" --> ADD(("+"))
    IN -. "residual" .-> ADD
    classDef io fill:#eef2ff,stroke:#a5b4fc,stroke-width:1px,color:#1f2937
    classDef conv fill:#ecfdf5,stroke:#6ee7b7,stroke-width:1px,color:#1f2937
    classDef norm fill:#fff7ed,stroke:#fdba74,stroke-width:1px,color:#1f2937
    classDef pool fill:#f5f3ff,stroke:#c4b5fd,stroke-width:1px,color:#1f2937
    classDef add fill:#f8fafc,stroke:#cbd5e1,stroke-width:1px,color:#1f2937
    class IN io
    class DW,PW1,PW2 conv
    class LN,G norm
    class LS pool
    class ADD add
```

Compared with ResNet, a 7x7 depthwise convolution replaces the 3x3 convolution, giving a larger receptive field per parameter that matches Swin's window size. Layer Normalisation replaces Batch Normalisation, normalising each sample instead of each batch, and is implemented as `LayerNorm2d` by permuting to NHWC and back. GELU replaces ReLU throughout, and an inverted bottleneck that expands then contracts replaces the standard bottleneck. Layer scale starts each residual branch near zero to stabilise training, and stochastic depth on the residual branch grows with depth. The stem is a non-overlapping 4x4 stride-4 patchify convolution, like ViT's patch embedding, and each downsampling step between stages is a LayerNorm followed by a 2x2 stride-2 convolution.

| Variant | Stage depths | Stage widths | Drop path | Params |
|:--|:--|:--|--:|--:|
| Tiny | 3, 3, 9, 3 | 96, 192, 384, 768 | 0.1 | 28M |
| Small | 3, 3, 27, 3 | 96, 192, 384, 768 | 0.4 | 50M |
| Base | 3, 3, 27, 3 | 128, 256, 512, 1024 | 0.5 | 89M |

```python
from efficient_architectures.convnext import convnext_tiny

model = convnext_tiny(num_classes=1000)
```

## Receptive field analysis

[`receptive_field_analysis.py`](receptive_field_analysis.py) computes the theoretical and empirical receptive fields of EfficientNet-B0 and ConvNeXt-Tiny and plots them side by side in `receptive_field_comparison.png`, written beside the script.

```bash
python "Advanced CV & Efficient Models/code/efficient_architectures/receptive_field_analysis.py"
```

The theoretical receptive field follows the recurrence below, where `cumulative_stride` is the product of every stride from the input to the current layer. It assumes no padding loss, so it is an upper bound on the region that can influence one output neuron.

```
RF_new = RF_prev + (kernel_size - 1) * cumulative_stride
```

| On a 224x224 input | Receptive field | Share of input width | Spatial layers |
|:--|--:|--:|--:|
| EfficientNet-B0 | 1003 px | 448% | 16 |
| ConvNeXt-Tiny | 1421 px | 634% | 24 |

Both exceed the input, so every output neuron can in principle see the whole image. ConvNeXt's is larger because each 7x7 depthwise layer adds (7 - 1) × `cumulative_stride` pixels, against (3 - 1) × `cumulative_stride` for EfficientNet's 3x3 depthwise layers.

The empirical receptive field comes from gradient attribution. For each hook point the script builds a fresh input (seed 0, scaled by 0.1), runs a forward pass, takes the gradient of the centre neuron's activation and measures the bounding box of gradients above 1e-3 of the peak. That is the region the centre neuron actually responds to, usually smaller than the theoretical bound because early-layer gradients decay quickly away from the centre.

## References

- Tan, M. and Le, Q. V. (2019). EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks. ICML 2019. https://arxiv.org/abs/1905.11946
- Liu, Z., Mao, H., Wu, C.-Y., Feichtenhofer, C., Darrell, T., and Xie, S. (2022). A ConvNet for the 2020s. CVPR 2022. https://arxiv.org/abs/2201.03545
- Howard, A. G. et al. (2017). MobileNets: Efficient Convolutional Neural Networks for Mobile Vision Applications. arXiv:1704.04861.
- Hu, J., Shen, L., and Sun, G. (2018). Squeeze-and-Excitation Networks. CVPR 2018.
