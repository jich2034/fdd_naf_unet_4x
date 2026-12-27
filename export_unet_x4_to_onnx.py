# Export FFD_NAF_U_Net_SR_X4 (4x) PyTorch weights to ONNX (opset 14).
import os
import torch
import torch.nn as nn

from train_4x_real_sr import FFD_NAF_U_Net_SR_X4


class OnnxSafeWrapper(nn.Module):
    def __init__(self, base_model):
        super().__init__()
        self.model = base_model

    def forward(self, x):
        out = self.model(x)
        # ONNX の Clip ノードとして出力値域を [0.0, 1.0] に固定
        return torch.clamp(out, 0.0, 1.0)


def export_unet_x4_to_onnx(pth_path, onnx_output_path):
    base_model = FFD_NAF_U_Net_SR_X4(in_channels=3, out_channels=3, features=96)

    if os.path.exists(pth_path):
        print(f"[4倍特化U-Net] 重み {pth_path} をロード中...")
        checkpoint = torch.load(pth_path, map_location="cpu", weights_only=False)
        state_dict = (
            checkpoint["model_state_dict"]
            if "model_state_dict" in checkpoint
            else checkpoint
        )
        base_model.load_state_dict(state_dict, strict=True)
    else:
        print("重みファイルが見つかりません。スクラッチのまま出力します。")

    export_model = OnnxSafeWrapper(base_model).eval()

    # 推論時は縦横を 8 の倍数にパディングする前提のため、
    # トレース用のダミー入力も 8 の倍数 [1, 3, 40, 40] に揃える
    dummy_input = torch.randn(1, 3, 40, 40, dtype=torch.float32)

    print("NAFUNET を一本道ONNX形式にエクスポート中...")
    with torch.no_grad():
        torch.onnx.export(
            export_model,
            dummy_input,
            onnx_output_path,
            export_params=True,
            opset_version=14,
            do_constant_folding=True,
            input_names=["input_img"],
            output_names=["output_img"],
            dynamic_axes={
                "input_img":  {0: "batch_size", 2: "height", 3: "width"},
                "output_img": {0: "batch_size", 2: "out_height", 3: "out_width"},
            },
        )
    print(f"4倍超解像U-NetのONNX化が完了しました。保存先: {onnx_output_path}")


if __name__ == "__main__":
    export_unet_x4_to_onnx(
        "checkpoints/naflk_sr_df2k36_final.pth",
        "realSR_df2k_s36k5_naf_unet_4x.onnx",
    )
