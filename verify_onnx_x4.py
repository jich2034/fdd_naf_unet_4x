# Verify numerical consistency between PyTorch and ONNX Runtime for FFD_NAF_U_Net_SR_X4.
import os
import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn

from train_4x_real_sr import FFD_NAF_U_Net_SR_X4


class OnnxSafeWrapper(nn.Module):
    def __init__(self, base_model):
        super().__init__()
        self.model = base_model

    def forward(self, x):
        out = self.model(x)
        return torch.clamp(out, 0.0, 1.0)


def load_export_model(pth_path):
    base_model = FFD_NAF_U_Net_SR_X4(in_channels=3, out_channels=3, features=96)
    if os.path.exists(pth_path):
        checkpoint = torch.load(pth_path, map_location="cpu", weights_only=False)
        state_dict = checkpoint["model_state_dict"] if "model_state_dict" in checkpoint else checkpoint
        base_model.load_state_dict(state_dict, strict=True)
    return OnnxSafeWrapper(base_model).eval()


def verify_onnx_x4(export_model, onnx_path, test_shapes=None, atol=1e-4):
    if test_shapes is None:
        test_shapes = [
            (1, 3, 36, 36),
            (1, 3, 52, 52),
            (1, 3, 64, 80),
            (1, 3, 256, 256),
        ]

    export_model.eval()
    session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name

    for shape in test_shapes:
        x = torch.rand(*shape, dtype=torch.float32)

        with torch.no_grad():
            pt_out = export_model(x).cpu().numpy()

        ort_out = session.run([output_name], {input_name: x.numpy()})[0]

        expected_shape = (shape[0], shape[1], shape[2] * 4, shape[3] * 4)
        assert ort_out.shape == expected_shape, (
            f"形状不一致: input={shape}, got={ort_out.shape}, expected={expected_shape}"
        )

        max_diff = float(np.max(np.abs(pt_out - ort_out)))
        mean_diff = float(np.mean(np.abs(pt_out - ort_out)))
        status = "OK" if max_diff <= atol else "CHECK"
        print(
            f"[{status}] input={shape} -> output={ort_out.shape} "
            f"| max_diff={max_diff:.6e}, mean_diff={mean_diff:.6e}"
        )


if __name__ == "__main__":
    model = load_export_model("checkpoints/naflk_sr_df2k36_final.pth")
    verify_onnx_x4(model, "realSR_df2k_s36k5_naf_unet_4x.onnx")
