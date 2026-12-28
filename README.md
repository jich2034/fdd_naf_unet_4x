# FFD_NAF_U_Net_SR_X4 (4x Super-Resolution)

Export and verification scripts for converting the PyTorch 4x super-resolution model (`FFD_NAF_U_Net_SR_X4`) to ONNX and sharing a single exported file across ONNX Runtime, OpenVINO (CPU), and MATLAB R2026a.

## Model Specifications

| Item | Value |
| :--- | :--- |
| Model class | `FFD_NAF_U_Net_SR_X4` (`in_channels=3`, `out_channels=3`, `features=96`) |
| Scale factor | `4x` (e.g., `36x36` -> `144x144` during training; `40x40` -> `160x160` padded for inference) |
| Stem / Tail | `PixelUnshuffle (×4)` + `head` (`48 -> 72 -> 96`, `96×9×9`) / `nearest ×4` + `tail` (`3×36×36`) + `bilinear ×4` residual (`3×144×144`) |
| Bottleneck channels | `192` (`192×4×4` for a `36×36` input; `192×5×5` for a `40×40` input) |
| Blocks per stage | `6` (encoder) / `4` (bottleneck) / `6` (decoder) `LargeKernelBlock`s |
| Depthwise kernel size | `k=5` (`padding=2`) in `LargeKernelBlock` |
| Normalization / Gating | `GroupNorm(num_groups=4)` (`LayerNorm2d`) + `SimpleGate` + Channel Attention |
| Input / Output range | `float32`, `[0.0, 1.0]` (`torch.clamp` exported as ONNX `Clip`) |
| Input / Output names | `input_img` / `output_img` (`NCHW`, dynamic `batch_size`, height, width) |
| ONNX opset | `14` (`do_constant_folding=True`) |
| Exported ONNX | `realSR_df2k_s36k5_naf_unet_4x.onnx` |


## Architecture

### FFD_NAF_U_Net_SR_X4
```mermaid
flowchart TB
    classDef io fill:#f3f4f6,stroke:#4b5563,stroke-width:2px,color:#111827,font-weight:bold;
    classDef resize fill:#dcfce7,stroke:#16a34a,stroke-width:1.5px,color:#14532d;
    classDef conv fill:#dbeafe,stroke:#2563eb,stroke-width:1.5px,color:#1e3a8a;
    classDef block fill:#ffedd5,stroke:#ea580c,stroke-width:2px,color:#7c2d12,font-weight:bold;
    classDef bottle fill:#fee2e2,stroke:#dc2626,stroke-width:2px,color:#7f1d1d,font-weight:bold;
    classDef op fill:#fef9c3,stroke:#ca8a04,stroke-width:2px,color:#713f12,font-weight:bold;

    subgraph Row1["Encoder & Bottleneck"]
        direction LR
        In["Input (LQ)<br/>3×36×36"]:::io
        Unshuf["PixelUnshuffle (×4)<br/>48×9×9"]:::resize
        Head["Head (Conv3×3 ×2)<br/>96×9×9"]:::conv
        Enc["Encoder<br/>LargeKernelBlock ×6<br/>96×9×9"]:::block
        Down["Downsample (s=2)<br/>192×4×4"]:::resize
        Bot["Bottleneck<br/>LargeKernelBlock ×4<br/>192×4×4"]:::bottle

        In --> Unshuf --> Head --> Enc --> Down --> Bot
    end

    subgraph Row2["Decoder & Gridless Tail"]
        direction LR
        Up["Upsample + Interp<br/>96×9×9"]:::resize
        Cat(("©<br/>Concat")):::op
        DecConv["Conv 1×1<br/>96×9×9"]:::conv
        Dec["Decoder<br/>LargeKernelBlock ×6<br/>96×9×9"]:::block
        TailUp["Nearest Interp (×4)<br/>96×36×36"]:::resize
        Tail["Gridless Tail<br/>Conv3×3 ×2<br/>3×36×36"]:::conv
        ResUp["Bilinear Interp (×4)<br/>3×144×144"]:::resize
        BaseUp["Bilinear Interp (×4)<br/>3×144×144"]:::resize
        Add(("⊕<br/>Add")):::op
        Out["Output (SR)<br/>3×144×144"]:::io

        FromBot --> Up --> Cat --> DecConv --> Dec --> TailUp --> Tail --> ResUp --> Add --> Out
        SkipEnc -.-> Cat
        SkipIn -.-> BaseUp --> Add
    end

    Row1 --> Row2
```
### LargeKernelBlock Structure
```mermaid
flowchart TB
    classDef io fill:#f3f4f6,stroke:#4b5563,stroke-width:1.5px,color:#111827,font-weight:bold;
    classDef conv fill:#dbeafe,stroke:#2563eb,stroke-width:1.5px,color:#1e3a8a;
    classDef norm fill:#fef3c7,stroke:#d97706,stroke-width:1.5px,color:#78350f;
    classDef gate fill:#f3e8ff,stroke:#9333ea,stroke-width:1.5px,color:#581c87;
    classDef op fill:#fef9c3,stroke:#ca8a04,stroke-width:2px,color:#713f12,font-weight:bold;
    classDef skip fill:#f8fafc,stroke:#64748b,stroke-width:1.5px,stroke-dasharray:4 3,color:#334155;

    subgraph Part1["Spatial Mixing & Gating"]
        direction LR
        X["Input x<br/>(C ch)"]:::io
        DW["DWConv k×k<br/>(X2: k=7, X4: k=5)"]:::conv
        LN1["LN"]:::norm
        C1["Conv 3×3<br/>(2C ch)"]:::conv
        LN2["LN"]:::norm
        SG["SimpleGate<br/>(C ch)"]:::gate

        X --> DW --> LN1 --> C1 --> LN2 --> SG
    end

    subgraph Part2["Channel Attention & Residual"]
        direction LR
        FromSG["From SimpleGate<br/>(C ch)"]:::skip
        CA["Channel Attention<br/>(GAP → Conv1×1 → SG → Conv1×1 → Sigmoid)"]:::gate
        C2["Conv 3×3<br/>(C ch)"]:::conv
        LN3["LN"]:::norm
        SkipX["Residual Skip<br/>from Input x (C ch)"]:::skip
        Add(("⊕<br/>Add")):::op
        Y["Output<br/>(C ch)"]:::io

        FromSG --> CA --> C2 --> LN3 --> Add --> Y
        SkipX -.-> Add
    end

    Part1 --> Part2
```

> `LN`: `LayerNorm2d` (implemented internally with `GroupNorm(num_groups=4)`).

## Visual Comparison

Evaluated with `realSR_df2k_s36k5_naf_unet_4x.onnx` on `test/face_13.png` (input size: `195 × 195`, output size: `780 × 780`, PSNR: `34.77 dB` vs. Bicubic 4x).

| Input (LQ, `195 × 195`) | Output (U-Net SR 4x, `780 × 780`) |
| :---: | :---: |
| <img src="test/face_13.png" alt="LQ face_13" width="320" /> | <img src="test/face_13_SR4x.png" alt="SR 4x face_13" width="320" /> |

## Directory Structure

```text
4x/
|--  train_4x_real_sr.py               # Model definition (FFD_NAF_U_Net_SR_X4)
|--  export_unet_x4_to_onnx.py         # ONNX export script (opset 14)
|--  verify_onnx_x4.py                 # PyTorch vs. ONNX Runtime numerical check
`--  test_openvino_fixed_no_patch.py   # OpenVINO CPU inference test

```

## Setup

```bat
pip install torch onnx onnxruntime openvino==2026.1.0 opencv-python numpy
```

## Usage

### 1. Export to ONNX

```bat
python export_unet_x4_to_onnx.py
```

### 2. Verify PyTorch vs. ONNX Runtime

```bat
python verify_onnx_x4.py
```

### 3. Run OpenVINO CPU Inference

```bat
python test_openvino_fixed_no_patch.py
```

## Notes & Constraints

* **Input size divisibility constraints**: Because the initial `PixelUnshuffle` layer uses `downscale_factor=4`, both the input height and width must be **multiples of 4**. For multi-scale inference, reflect-pad the input to a **multiple of 16** before running inference, then crop the output back to `original_size × 4`.
* **OpenVINO version and device**: Verified with `openvino==2026.1.0` on `"CPU"` (`2026.4.1` can crash during `model.reshape()` on some environments). Because OpenVINO's `"GPU"` plugin targets Intel GPUs, specify `"CPU"` on systems equipped with NVIDIA GPUs.
* **MATLAB R2026a interoperability**: The exported `opset_version=14` ONNX model can be shared directly by loading it with `importONNXFunction` using `'InputDataPermutation', 'none'` and `'OutputDataPermutation', 'none'`.

## Verification & Benchmark

### PyTorch vs. ONNX Runtime (`CPUExecutionProvider`)

| Input Shape | Output Shape | `max_diff` | `mean_diff` |
| :--- | :--- | :--- | :--- |
| `(1, 3, 36, 36)` | `(1, 3, 144, 144)` | `1.490116e-06` | `6.576274e-08` |
| `(1, 3, 52, 52)` | `(1, 3, 208, 208)` | `1.907349e-06` | `7.849154e-08` |
| `(1, 3, 64, 80)` | `(1, 3, 256, 320)` | `2.220273e-06` | `8.623896e-08` |
| `(1, 3, 256, 256)` | `(1, 3, 1024, 1024)` | `2.698749e-04` | `7.058562e-06` |

### OpenVINO CPU Inference (`227x227` -> padded `240x240` -> output `908x908`)

| CPU | OpenVINO Version | Inference Time |
| :--- | :--- | :--- |
| Intel Core i5-1235U | `2026.1.0` | `95.90 ms` |
| Intel Core i5-8400 | `2026.1.0` | `142.09 ms` |

## Pretrained ONNX Model

Place `realSR_df2k_s36k5_naf_unet_4x.onnx` inside `4x/` before running verification or inference scripts.

* **Google Drive **: `https://drive.google.com/file/d/1O8gEDczTQbw7XzSmOS197SrRaVEIOXbE/view?usp=sharing`
* **SHA-256**: `5db26a4ce4223de6e8d67f8a98ab13633762359ced5c124e9036cf04f294664d`

## License

* **Repository code**: Licensed under the MIT License (see `LICENSE`). Training checkpoints (`.pth`, `.ckpt`) are not distributed in this repository.
* **Published ONNX models (`.onnx`)**: Trained on `DIV2K` and `Flickr2K`. Because `DIV2K` is restricted to **academic research purposes only**, please use the published `.onnx` models for academic research and non-commercial purposes only, in accordance with both datasets' terms.
* **Dataset (`DIV2K`)**: Not included in this repository. Made available for **academic research purposes only**; copyright for all images belongs to their original owners. Users must obtain the dataset separately from the official distribution page and follow its terms.
* **Dataset (`Flickr2K`)**: Not included in this repository. Images were collected via the Flickr API, and copyright belongs to their original owners. Users must obtain the dataset separately from the official distribution page (`LimBee/NTIRE2017`) and comply with its terms.

## References

* Eirikur Agustsson and Radu Timofte, *"NTIRE 2017 Challenge on Single Image Super-Resolution: Dataset and Study,"* CVPR Workshops 2017 (DIV2K).
* Bee Lim, Sanghyun Son, Heewon Kim, Seungjun Nah, and Kyoung Mu Lee, *"Enhanced Deep Residual Networks for Single Image Super-Resolution,"* CVPR Workshops 2017 (Flickr2K).
* Liangyu Chen, Xiaojie Chu, Xiangyu Zhang, and Jian Sun, *"Simple Baselines for Image Restoration,"* ECCV 2022 (NAFNet, conceptual inspiration for `SimpleGate` and channel attention).
* Olaf Ronneberger, Philipp Fischer, and Thomas Brox, *"U-Net: Convolutional Networks for Biomedical Image Segmentation,"* MICCAI 2015 (U-Net).
