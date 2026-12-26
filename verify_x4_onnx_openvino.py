import os
import numpy as np
import openvino as ov
import torch

from train_4x_real_sr import FFD_NAF_U_Net_SR_X4
from export_unet_x4_to_onnx import OnnxSafeWrapper


def calc_psnr(a: np.ndarray, b: np.ndarray, data_range: float = 1.0) -> float:
    mse = float(np.mean((a - b) ** 2))
    if mse == 0.0:
        return float("inf")
    return float(10.0 * np.log10((data_range ** 2) / mse))


def verify_pytorch_vs_openvino(
    pth_path: str = "checkpoints/naflk_sr_df2k36_final.pth",
    onnx_path: str = "realSR_df2k_s36k5_naf_unet_4x.onnx",
    test_sizes=((40, 40), (256, 256)),
    seed: int = 0,
):
    if not os.path.exists(onnx_path):
        raise FileNotFoundError(f"ONNX ファイルが見つかりません: {onnx_path}")

    # 1. PyTorch モデルの準備（書き出し時と同じ OnnxSafeWrapper + eval）
    base_model = FFD_NAF_U_Net_SR_X4(in_channels=3, out_channels=3, features=96)
    if os.path.exists(pth_path):
        checkpoint = torch.load(pth_path, map_location="cpu", weights_only=False)
        state_dict = (
            checkpoint["model_state_dict"]
            if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint
            else checkpoint
        )
        base_model.load_state_dict(state_dict, strict=True)
    else:
        print(f"警告: {pth_path} が見つからないため初期重みで比較します。")

    pt_model = OnnxSafeWrapper(base_model).eval()
    core = ov.Core()

    torch.manual_seed(seed)
    for h, w in test_sizes:
        # 値域 [0.0, 1.0] の 8 の倍数テスト入力
        x_pt = torch.rand(1, 3, h, w, dtype=torch.float32)
        x_np = x_pt.numpy()

        with torch.no_grad():
            y_pt = pt_model(x_pt).numpy()

        # 推論スクリプトと同じ手順で reshape -> FP32 CPU コンパイル
        ov_model = core.read_model(onnx_path)
        ov_model.reshape({0: ov.PartialShape([1, 3, h, w])})
        compiled = core.compile_model(
            ov_model,
            "CPU",
            config={"INFERENCE_PRECISION_HINT": "f32"},
        )
        outputs = compiled.create_infer_request().infer({0: x_np})
        y_ov = list(outputs.values())[0]

        diff = np.abs(y_pt - y_ov)
        max_err = float(diff.max())
        mean_err = float(diff.mean())
        psnr = calc_psnr(y_pt, y_ov, data_range=1.0)
        shape_ok = y_pt.shape == y_ov.shape == (1, 3, h * 4, w * 4)

        print(f"=== 入力サイズ: {h}x{w} ===")
        print(f"出力形状  : PyTorch={y_pt.shape}, OpenVINO={y_ov.shape} (一致: {shape_ok})")
        print(f"最大誤差  : {max_err:.8f} (255換算: {max_err * 255.0:.4f})")
        print(f"平均誤差  : {mean_err:.8f}")
        print(f"PSNR      : {psnr:.2f} dB")


if __name__ == "__main__":
    verify_pytorch_vs_openvino(
        pth_path="checkpoints/naflk_sr_df2k36_final.pth",
        onnx_path="realSR_df2k_s36k5_naf_unet_4x.onnx",
        test_sizes=((40, 40), (256, 256)),
    )
