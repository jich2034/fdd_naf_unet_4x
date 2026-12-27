# Degradation pipeline utilities in this file are adapted from KAIR
# (https://github.com/cszn/KAIR), Copyright (c) 2019 Kai Zhang,
# licensed under the MIT License. See THIRD_PARTY_NOTICES.md for details.
# Modifications: customized LQ degradation settings for 2x/4x super-resolution.

import math
import torch
import cv2
import numpy as np

def calculate_y_channel_psnr(img_sr_bgr, img_gt_bgr, border=8):
    if border > 0:
        img_sr_eval = img_sr_bgr[border:-border, border:-border, :]
        img_gt_eval = img_gt_bgr[border:-border, border:-border, :]
    else:
        img_sr_eval = img_sr_bgr.copy()
        img_gt_eval = img_gt_bgr.copy()

    b = img_sr_eval[:, :, 0].astype(np.float32)
    g = img_sr_eval[:, :, 1].astype(np.float32)
    r = img_sr_eval[:, :, 2].astype(np.float32)
    y_sr = 16.0 + (65.481 * r + 128.553 * g + 24.966 * b) / 255.0

    b = img_gt_eval[:, :, 0].astype(np.float32)
    g = img_gt_eval[:, :, 1].astype(np.float32)
    r = img_gt_eval[:, :, 2].astype(np.float32)
    y_gt = 16.0 + (65.481 * r + 128.553 * g + 24.966 * b) / 255.0

    mse = np.mean((y_sr - y_gt) ** 2)
    if mse == 0: return float('inf')
    return 20 * np.log10(255.0 / np.sqrt(mse))

def cubic(x):
    # MATLABの「imresize」関数（現時点では「双三次補間 / bicubic」のみ対応）
    absx = torch.abs(x)
    absx2 = absx**2
    absx3 = absx**3
    
    # 距離に応じて重みを計算（0〜1の範囲、および1〜2の範囲で数式を分岐）
    # 修正: .type_as(absx) よりもモダンで安全な .to(absx.dtype) を使用
    return (1.5*absx3 - 2.5*absx2 + 1) * ((absx <= 1).to(absx.dtype)) + \
        (-0.5*absx3 + 2.5*absx2 - 4*absx + 2) * (((absx > 1)*(absx <= 2)).to(absx.dtype))

def calculate_weights_indices(in_length, out_length, scale, kernel, kernel_width, antialiasing):
    if (scale < 1) and (antialiasing):
        # 縮小かつアンチエイリアス有効時：補間とアンチエイリアスを同時に行うため、カーネル幅を広げて修正カーネルを使用する
        kernel_width = kernel_width / scale

    # 出力空間の座標系
    x = torch.linspace(1, out_length, out_length)

    # 入力空間の座標系。出力空間の「0.5」が入力空間の「0.5」にマッピングされ、
    # 出力空間の「0.5 + scale」が入力空間の「1.5」にマッピングされるように、逆写像（インバースマッピング）を計算する。
    u = x / scale + 0.5 * (1 - 1 / scale)

    # 計算に関与する可能性のある、最も左側のピクセルはどこか？
    left = torch.floor(u - kernel_width / 2)

    # 計算に関与する可能性のある、最大ピクセル数はいくつか？
    # 注意：ここで余分に1ピクセル多く見積もっても問題ありません。対応する重みがすべてゼロであれば、この関数の最後で排除されます。
    P = math.ceil(kernel_width) + 2

    # k番目の出力ピクセルを計算する際に関与する入力ピクセルのインデックスは、indicesマトリクスのk行目に格納される。
    indices = left.view(out_length, 1).expand(out_length, P) + torch.linspace(0, P - 1, P).view(
        1, P).expand(out_length, P)

    # k番目の出力ピクセルを計算するために使用される重みは、weightsマトリクスのk行目に格納される。
    distance_to_center = u.view(out_length, 1).expand(out_length, P) - indices
    
    # cubic（3次畳み込み）カーネルを適用
    if (scale < 1) and (antialiasing):
        weights = scale * cubic(distance_to_center * scale)
    else:
        weights = cubic(distance_to_center)
        
    # 各行の重みの合計が1になるように、重みマトリクスを正規化する。
    weights_sum = torch.sum(weights, 1).view(out_length, 1)
    weights = weights / weights_sum.expand(out_length, P)

    # 重みの列がすべてゼロである場合、それを取り除く（最初と最後の列のみを考慮）。
    weights_zero_tmp = torch.sum((weights == 0), 0)
    
    # 修正: テンソルを数値に変換して比較
    if not math.isclose(weights_zero_tmp[0].item(), 0, rel_tol=1e-6):
        indices = indices.narrow(1, 1, P - 2)
        weights = weights.narrow(1, 1, P - 2)
    if not math.isclose(weights_zero_tmp[-1].item(), 0, rel_tol=1e-6):
        indices = indices.narrow(1, 0, P - 2)
        weights = weights.narrow(1, 0, P - 2)
        
    weights = weights.contiguous()
    indices = indices.contiguous()
    sym_len_s = -indices.min() + 1
    sym_len_e = indices.max() - in_length
    indices = indices + sym_len_s - 1
    return weights, indices, int(sym_len_s), int(sym_len_e)

def imresize_np(img, scale, antialiasing=True):
    # --------------------------------------------
    # NumPy画像用のリサイズ関数 [値の範囲: 0, 1]
    # --------------------------------------------
    # 注意: 倍率（scale）は高さ(H)と幅(W)で同じである必要があります。
    # 入力: img: NumPy配列、HWC または HW 形式 [値の範囲: 0, 1]
    # 出力: HWC または HW 形式 [値の範囲: 0, 1]（四捨五入などの丸め処理なし）
    
    # float64による型エラーを防ぐため、最初から float32 に変換してテンソル化
    img_tensor = torch.from_numpy(img).float()
    
    need_squeeze = True if img_tensor.dim() == 2 else False
    if need_squeeze:
        img_tensor = img_tensor.unsqueeze(2)  # インプレース処理を避け、安全に変更

    in_H, in_W, in_C = img_tensor.size()
    out_C, out_H, out_W = in_C, math.ceil(in_H * scale), math.ceil(in_W * scale)
    kernel_width = 4
    kernel = 'cubic'

    # リサイズ処理を行うために、望ましい次元の順序を返します。
    # 基本戦略は、スケール因子（倍率）が最も小さい次元から順にリサイズを行うことです。
    # ※現在の実装ではこの処理（次元の自動並び替え）はサポートしていません。

    # 重み（weights）とインデックス（indices）を計算
    weights_H, indices_H, sym_len_Hs, sym_len_He = calculate_weights_indices(
        in_H, out_H, scale, kernel, kernel_width, antialiasing)
    weights_W, indices_W, sym_len_Ws, sym_len_We = calculate_weights_indices(
        in_W, out_W, scale, kernel, kernel_width, antialiasing)
        
    # --- 高さ(H)方向の処理 ---
    # 対称コピー（パディング処理）
    img_aug = torch.empty((in_H + sym_len_Hs + sym_len_He, in_W, in_C), dtype=torch.float32)
    img_aug.narrow(0, sym_len_Hs, in_H).copy_(img_tensor)

    sym_patch = img_tensor[:sym_len_Hs, :, :]
    inv_idx = torch.arange(sym_patch.size(0) - 1, -1, -1, dtype=torch.long)
    sym_patch_inv = sym_patch.index_select(0, inv_idx)
    img_aug.narrow(0, 0, sym_len_Hs).copy_(sym_patch_inv)

    sym_patch = img_tensor[-sym_len_He:, :, :]
    inv_idx = torch.arange(sym_patch.size(0) - 1, -1, -1, dtype=torch.long)
    sym_patch_inv = sym_patch.index_select(0, inv_idx)
    img_aug.narrow(0, sym_len_Hs + in_H, sym_len_He).copy_(sym_patch_inv)

    out_1 = torch.empty((out_H, in_W, in_C), dtype=torch.float32)
    kernel_width = weights_H.size(1)
    
    # 型一致を保証するため、重みも確実に float32 に変換
    weights_H = weights_H.float()
    weights_W = weights_W.float()

    for i in range(out_H):
        idx = int(indices_H[i][0])
        for j in range(out_C):
            out_1[i, :, j] = img_aug[idx:idx + kernel_width, :, j].transpose(0, 1).mv(weights_H[i])

    # --- 幅(W)方向の処理 ---
    # 对称コピー（パディング処理）
    out_1_aug = torch.empty((out_H, in_W + sym_len_Ws + sym_len_We, in_C), dtype=torch.float32)
    out_1_aug.narrow(1, sym_len_Ws, in_W).copy_(out_1)

    sym_patch = out_1[:, :sym_len_Ws, :]
    inv_idx = torch.arange(sym_patch.size(1) - 1, -1, -1, dtype=torch.long)
    sym_patch_inv = sym_patch.index_select(1, inv_idx)
    out_1_aug.narrow(1, 0, sym_len_Ws).copy_(sym_patch_inv)

    sym_patch = out_1[:, -sym_len_We:, :]
    inv_idx = torch.arange(sym_patch.size(1) - 1, -1, -1, dtype=torch.long)
    sym_patch_inv = sym_patch.index_select(1, inv_idx)
    out_1_aug.narrow(1, sym_len_Ws + in_W, sym_len_We).copy_(sym_patch_inv)

    out_2 = torch.empty((out_H, out_W, in_C), dtype=torch.float32)
    kernel_width = weights_W.size(1)
    for i in range(out_W):
        idx = int(indices_W[i][0])
        for j in range(out_C):
            out_2[:, i, j] = out_1_aug[:, idx:idx + kernel_width, j].mv(weights_W[i])
            
    if need_squeeze:
        out_2 = out_2.squeeze()

    return out_2.numpy()


def imread_uint(path, n_channels=3):
    # --------------------------------------------
    # 指定したチャンネル数（RGBなど）の uint8 画像を取得する関数
    # --------------------------------------------
    # 入力: 画像のファイルパス
    # 出力: HxWx3（RGB または グレーの3チャンネル並び）、あるいは HxWx1（グレーの1チャンネル）
    if n_channels == 1:
        img = cv2.imread(path, 0)  # cv2.IMREAD_GRAYSCALE (グレースケールとして読み込み)
        img = np.expand_dims(img, axis=2)  # HxWx1 の形状に拡張
    elif n_channels == 3:
        img = cv2.imread(path, cv2.IMREAD_UNCHANGED)  # BGR または グレースケールとして読み込み
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)  # グレースケール画像を GGG (3チャンネル化) に変換
        else:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # BGR 形式から RGB 形式へ変換
    return img

# --------------------------------------------
# matlab's imwrite
# --------------------------------------------
def imsave(img, img_path):
    img = np.squeeze(img)
    if img.ndim == 3:
        img = img[:, :, [2, 1, 0]]
    cv2.imwrite(img_path, img)

def imwrite(img, img_path):
    img = np.squeeze(img)
    if img.ndim == 3:
        img = img[:, :, [2, 1, 0]]
    cv2.imwrite(img_path, img)


def imssave(imgs, img_path):
    """
    複数の画像（リスト形式）を一括保存する関数
    引数:
        imgs: リ送られた、サイズが WxHxC の N枚の画像を含むリスト
        img_path: 保存先のベースとなるファイルパス
    """
    # ファイルパスから、拡張子を除いたファイル名と拡張子を分離
    img_name, ext = os.path.splitext(os.path.basename(img_path))
    
    for i, img in enumerate(imgs):
        # OpenCVの書き込み(imwrite)はBGR形式である必要があるため、3チャンネル(RGB)の場合はBGRに変換する
        if img.ndim == 3:
            img = img[:, :, [2, 1, 0]]  # RGB から BGR へ並び替え
            
        # 連番付きの新しい保存先パスを生成 (例: base_0000.png, base_0001.png)
        new_path = os.path.join(os.path.dirname(img_path), img_name + str('_{:04d}'.format(i)) + '.png')
        cv2.imwrite(new_path, img)


# --------------------------------------------
# NumPy配列の型変換：浮動小数点 [0, 1] と 整数(uint) の相互変換
# --------------------------------------------

def uint2single(img):
    """8ビット整数(uint8: 0~255)画像を 32ビット浮動小数点(float32: 0.0~1.0)画像に変換する"""
    return np.float32(img / 255.)


def single2uint(img):
    """32ビット浮動小数点(0.0~1.0)画像を 8ビット整数(uint8: 0~255)画像に変換する（四捨五入して丸める）"""
    return np.uint8((img.clip(0, 1) * 255.).round())


def uint162single(img):
    """16ビット整数(uint16: 0~65535)画像を 32ビット浮動小数点(float32: 0.0~1.0)画像に変換する"""
    return np.float32(img / 65535.)


def single2uint16(img):
    """32ビット浮動小数点(0.0~1.0)画像を 16ビット整数(uint16: 0~65535)画像に変換する（四捨五入して丸める）"""
    return np.uint16((img.clip(0, 1) * 65535.).round())
