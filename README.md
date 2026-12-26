# FFD_NAF_U_Net_SR_X4 (4x Super-Resolution)

Export and verification scripts for converting the PyTorch 4x super-resolution model (`FFD_NAF_U_Net_SR_X4`) to ONNX and sharing a single exported file across ONNX Runtime, OpenVINO (CPU), and MATLAB R2026a.

## Model Specifications

| Item | Value |
| :--- | :--- |
| Model class | `FFD_NAF_U_Net_SR_X4` (`in_channels=3`, `out_channels=3`, `features=96`) |
| Scale factor | `4x` (e.g., `36x36` -> `144x144`, `256x256` -> `1024x1024`) |
| Input / Output range | `float32`, `[0.0, 1.0]` (`torch.clamp` exported as ONNX `Clip`) |
| Input / Output names | `input_img` / `output_img` (`NCHW`, dynamic `batch_size`, height, width) |
| ONNX opset | `14` (`do_constant_folding=True`) |
| Checkpoint | `checkpoints/naflk_sr_df2k36_final.pth` |
| Exported ONNX | `realSR_df2k_s36k5_naf_unet_4x.onnx` |

## Architecture

<!-- Insert your architecture diagram (Mermaid block or image link) here -->

In the decoder skip connection, the Python conditional `if out.shape[2:] != s.shape[2:]:` is removed so that `F.interpolate(out, size=s.shape[2:], mode="bilinear", align_corners=False)` always runs. This prevents shape mismatch errors caused by constant boolean folding during ONNX tracing when `dynamic_axes` is enabled.

## Directory Structure

```text
4x/
├── train_4x_real_sr.py               # Model definition (FFD_NAF_U_Net_SR_X4)
├── export_unet_x4_to_onnx.py         # ONNX export script (opset 14)
├── verify_onnx_x4.py                 # PyTorch vs. ONNX Runtime numerical check
├── test_openvino_fixed_no_patch.py   # OpenVINO CPU inference test
├── checkpoints/                      # Trained weights (ignored by Git)
└── realSR_df2k_s36k5_naf_unet_4x.onnx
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
