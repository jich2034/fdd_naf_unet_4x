# Compare multiple-of-8 reflect padding behavior for FFD_NAF_U_Net_SR_X4.
import torch
import torch.nn.functional as F


def pad_to_multiple(x: torch.Tensor, multiple: int = 8):
    _, _, h, w = x.shape
    pad_h = (multiple - h % multiple) % multiple
    pad_w = (multiple - w % multiple) % multiple
    if pad_h or pad_w:
        mode = "reflect" if (pad_h < h and pad_w < w) else "replicate"
        x = F.pad(x, (0, pad_w, 0, pad_h), mode=mode)
    return x, h, w


def calc_psnr(a: torch.Tensor, b: torch.Tensor, data_range: float = 1.0) -> float:
    mse = F.mse_loss(a, b).item()
    if mse == 0.0:
        return float("inf")
    return 10.0 * torch.log10(torch.tensor((data_range ** 2) / mse)).item()


@torch.no_grad()
def compare_36_vs_40(model, lq_36: torch.Tensor, data_range: float = 1.0):
    """
    lq_36: 形状 [B, 3, 36, 36]、値域 [0, data_range] の低解像度テンソル
    """
    device = next(model.parameters()).device
    lq_36 = lq_36.to(device)

    # 1. 基準: 36x36 のまま推論（デコーダーの 8x8 -> 9x9 補間を通すため train モードで no_grad 実行）
    was_training = model.training
    model.train()
    ref_144 = model(lq_36)

    # 2. 比較対象: 40x40（8の倍数）にパディングして eval 推論 -> 左上 144x144 を切り抜き
    model.eval()
    lq_40, orig_h, orig_w = pad_to_multiple(lq_36, multiple=8)
    pad_160 = model(lq_40)
    pad_144 = pad_160[:, :, : orig_h * 4, : orig_w * 4]

    # 元のモードへ復元
    model.train(was_training)

    # 全体および領域別の誤差（右端・下端 16px = 入力のパディング境界 4px x 4倍）
    diff = (ref_144 - pad_144).abs()
    psnr_all = calc_psnr(ref_144, pad_144, data_range=data_range)
    psnr_inner = calc_psnr(ref_144[:, :, :-16, :-16], pad_144[:, :, :-16, :-16], data_range=data_range)
    max_err = diff.max().item()
    mean_err = diff.mean().item()

    print(f"lq_36 shape : {tuple(lq_36.shape)} -> ref shape : {tuple(ref_144.shape)}")
    print(f"lq_40 shape : {tuple(lq_40.shape)} -> out shape : {tuple(pad_160.shape)} -> crop : {tuple(pad_144.shape)}")
    print(f"PSNR (全体 144x144)       : {psnr_all:.2f} dB")
    print(f"PSNR (境界除く 128x128)   : {psnr_inner:.2f} dB")
    print(f"Mean abs diff / Max diff  : {mean_err:.6f} / {max_err:.6f}")

    return ref_144, pad_144


if __name__ == "__main__":
    # 例: 定義済みの FFD_NAF_U_Net_SR_X4 を読み込んで実行
    from train_4x_real_sr import FFD_NAF_U_Net_SR_X4
    model = FFD_NAF_U_Net_SR_X4(in_channels=3, out_channels=3, features=96)
    model.load_state_dict(torch.load("checkpoints/naflk_unet_realSR_4x_df2k36_best.pth", map_location="cpu", weights_only=False))

    torch.manual_seed(0)
    sample_lq = torch.rand(1, 3, 36, 36)
    compare_36_vs_40(model, sample_lq, data_range=1.0)
