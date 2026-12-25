import os
import sys

# ⭕ 【超重要】ファイルの一番上、他のインポートよりも「前」にこの4行を書きます
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

import glob
import random
import h5py
import cv2
import numpy as np
import math
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim import lr_scheduler
from torch.utils.data import Dataset, DataLoader, Sampler
from torch.utils.tensorboard import SummaryWriter
# import torch.linalg as LA

from utils import utils_image as util
from utils import utils_blindsr as blindsr

from tqdm import tqdm

import scipy
from scipy import ndimage
import lpips

# =====================================================================
# モデル定義 実世界超解像（RealSR）
# =====================================================================
class LayerNorm2d(nn.Module):
    def __init__(self, channels, eps=1e-6):
        super().__init__()
        self.gn = nn.GroupNorm(num_groups=4, num_channels=channels, eps=eps)
    def forward(self, x):
        return self.gn(x)

class SimpleGate(nn.Module):
    def forward(self, x):
        x1, x2 = torch.chunk(x, 2, dim=1)
        return x1 * x2

class LargeKernelBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        # 7x7 大局カーネル (padding = kernel_size // 2)
        self.dwconv = nn.Conv2d(channels, channels, kernel_size=11, padding=5, groups=channels, bias=True)
        self.norm_dw = LayerNorm2d(channels)

        # メイン通り道：2倍に拡張して SimpleGate で元のチャンネル数に戻す
        self.conv1 = nn.Conv2d(channels, channels * 2, kernel_size=3, padding=1, bias=True)
        self.norm1 = LayerNorm2d(channels * 2)
        self.sg = SimpleGate()

        # チャンネル・アテンション (CA)
        mid_channels = int(max(1, channels // 4))
        self.ca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, mid_channels * 2, kernel_size=1, bias=True),
            SimpleGate(),
            nn.Conv2d(mid_channels, channels, kernel_size=1, bias=True),
            nn.Sigmoid()
        )

        # 最終調整層
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=True)
        self.norm2 = LayerNorm2d(channels)

    def forward(self, x):
        residual = x
        out = self.norm_dw(self.dwconv(x))

        # Conv -> LayerNorm(内部GroupNorm) -> SimpleGate の黄金順序
        out = self.conv1(out)
        out = self.norm1(out)
        out = self.sg(out)

        out = out * self.ca(out)

        out = self.conv2(out)
        out = self.norm2(out)

        return residual + out

class Downsample(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels * 2, kernel_size=2, stride=2, bias=True)
    def forward(self, x):
        return self.conv(x)

class FFD_NAF_U_Net_SR_X2(nn.Module):
    # 🌟 features のデフォルト値を2倍タスクでも完璧に「64」へ完全換装！
    def __init__(self, in_channels=3, out_channels=3, features=64):
        super().__init__()
        self.sf = 2  # 2倍超解像
        
        # 1. あなたが発見した黄金比：2倍Unshuffleにより、入力の3ch画像は 3 * 2^2 = 12ch へ。
        # 入力 48x48 ➔ 内部空間は綺麗な偶数の「24x24 (12ch)」からスタートします。
        self.unshuffle = nn.PixelUnshuffle(downscale_factor=self.sf)
        in_ch = in_channels * (self.sf ** 2) # 3 * 4 = 12ch

        # 2. 黄金のヘッド展開リレー：不純物（0.3固定）を混ぜず、12ch ➔ 48ch ➔ features(64ch) へ！
        self.head = nn.Sequential(
            nn.Conv2d(in_ch, 48, kernel_size=3, padding=1, bias=True),
            LayerNorm2d(48),
            nn.ReLU(inplace=True),
            nn.Conv2d(48, features, kernel_size=3, padding=1, bias=True),
            LayerNorm2d(features)
        )

        # 🧱 1階層目 (解像度: 24x24、features=64、2連ブロック)
        self.enc = nn.Sequential(*[LargeKernelBlock(features) for _ in range(2)])
        self.down = Downsample(features) # 64ch ➔ 128ch (24x24 ➔ 12x12 へ縮小)

        # 🕳️ 最深ボトルネック（解像度: 12x12、最大チャンネル数: 128ch、7x7大局4連ブロック）
        self.bottleneck = nn.Sequential(*[LargeKernelBlock(features * 2) for _ in range(4)])

        # 🧱 デコーダー階層 (解像度: 12 ➔ 24、128ch ➔ 64ch、2連ブロック)
        # 上がってきた out(64ch) + 合流する s(64ch) = 計128ch を、features*2 (128) で完璧に迎え撃ちます！
        self.up = nn.ConvTranspose2d(features * 2, features, kernel_size=2, stride=2, bias=True)
        self.dec_conv = nn.Conv2d(features * 2, features, kernel_size=1, bias=True)
        self.dec = nn.Sequential(*[LargeKernelBlock(features) for _ in range(2)])

        # 🌟 テールの PixelShuffle の倍率を「4倍」に完全ロック！
        # 24x24 の最終特徴マップを 4倍 することで、24 × 4 ＝ ジャスト「96x96」のGTサイズへ大復活！
        # 必要な出力チャンネル数： 3ch * (4^2) = 48チャンネル
        self.tail = nn.Sequential(
            nn.Conv2d(features, features, kernel_size=3, padding=1, bias=True),
            LayerNorm2d(features),
            nn.Conv2d(features, out_channels * (4 ** 2), kernel_size=3, padding=1, bias=True)
        )
        self.shuffle = nn.PixelShuffle(upscale_factor=4)

    def forward(self, x):
        b, c, h, w = x.shape  # x: [B, 3, 48, 48]

        # 1. 劣化入力画像を 2倍Unshuffle ➔ [B, 12, 24, 24] へスマート圧縮
        x_unshuffled = self.unshuffle(x)

        # 2. 不純物ゼロのピュアな 12ch のまま、黄金のヘッドリレーへダイレクト突入！
        s = self.head(x_unshuffled)  # [B, 64, 24, 24] へ整合完了！
        s = self.enc(s)              
        
        out = self.down(s)          # [B, 128, 12, 12]
        out = self.bottleneck(out)   

        # デコーダー進行（スキップ接続もシンプルに合流！）
        out = self.up(out)           # [B, 64, 24, 24]
        out = torch.cat([out, s], dim=1) # [B, 128, 24, 24] ➔ 綺麗に合流！
        out = self.dec_conv(out)     # チャンネル数を 64 に再圧縮
        out = self.dec(out)          

        # 3. 出力層（4倍 PixelShuffle により、一気に 96x96 全面へ綺麗に復元！）
        out = self.tail(out)         
        res_detail = self.shuffle(out) # [B, 3, 96, 96] ➔ 正解画像(GT)の 96x96 と完全シンクロ！

        # 4. 🌟【鉄壁のグローバルスキップ合流】
        # AIが弾き出してくれた res_detail の本物の最終形状(H, W)を直接ターゲットに指定して
        # 入力画像 x を bilinear 拡大させ、キャンバスの大きさを 100% 完全自動同期させます！
        target_h, target_w = res_detail.shape[2], res_detail.shape[3]
        base_upscaled = F.interpolate(
            x, 
            size=(target_h, target_w), 
            mode='bilinear', 
            align_corners=False
        )

        return base_upscaled + res_detail


class FFD_NAF_U_Net_SR_X4(nn.Module):
    # 🌟 features のデフォルト値を完璧に「64」へ完全換装！
    def __init__(self, in_channels=3, out_channels=3, features=64):
        super().__init__()
        self.sf = 4  # 4倍超解像

        # 1. あなたの発見した黄金比：2倍Unshuffleにより、入力の3chは 3 * 2^2 = 12ch へ。
        # 端数の切り捨てバグを物理的に完全封殺し、内部を綺麗な偶数の世界（12x12）にします！
        self.unshuffle = nn.PixelUnshuffle(downscale_factor=2)
        in_ch = in_channels * (2 ** 2) # 3 * 4 = 12ch

        # 2. 黄金のヘッド展開リレー：不純物（0.3固定）を混ぜず、12ch ➔ 48ch ➔ features(64ch) へ！
        self.head = nn.Sequential(
            nn.Conv2d(in_ch, 48, kernel_size=3, padding=1, bias=True),
            LayerNorm2d(48),
            nn.ReLU(inplace=True),
            nn.Conv2d(48, features, kernel_size=3, padding=1, bias=True),
            LayerNorm2d(features)
        )

        # 🧱 1階層目 (解像度: 12x12、features=64)
        self.enc = nn.Sequential(*[LargeKernelBlock(features) for _ in range(2)])
        self.down = Downsample(features) # 64ch ➔ 128ch (12x12 ➔ 6x6 へ縮小)

        # 🧱 2階層目 (解像度: 6x6、features=128) ➔ 綺麗な偶数のまま最深部へ
        self.enc_deep = nn.Sequential(*[LargeKernelBlock(features * 2) for _ in range(2)])
        self.down_deep = Downsample(features * 2) # 128ch ➔ 256ch (6x6 ➔ 3x3 へ縮小)

        # 🕳️ 最深ボトルネック (解像度: 3x3、最大チャンネル数: 256ch、7x7大局6連)
        self.bottleneck = nn.Sequential(*[LargeKernelBlock(features * 4) for _ in range(4)])

        # 🧱 デコーダー深層 (解像度: 3 ➔ 6、256ch ➔ 128ch)
        # 上がってきた out(128ch) + 合流する s_deep(128ch) = 計256ch を、features*4 (256) で完璧に迎え撃ちます！
        self.up_deep = nn.ConvTranspose2d(features * 4, features * 2, kernel_size=2, stride=2, bias=True)
        self.dec_deep_conv = nn.Conv2d(features * 4, features * 2, kernel_size=1, bias=True)
        self.dec_deep = nn.Sequential(*[LargeKernelBlock(features * 2) for _ in range(2)])

        # 🧱 デコーダー表層 (解像度: 6 ➔ 12、128ch ➔ 64ch)
        # 上がってきた out(64ch) + 合流する s(64ch) = 計128ch を、features*2 (128) で完璧に迎え撃ちます！
        self.up = nn.ConvTranspose2d(features * 2, features, kernel_size=2, stride=2, bias=True)
        self.dec_conv = nn.Conv2d(features * 2, features, kernel_size=1, bias=True)
        self.dec = nn.Sequential(*[LargeKernelBlock(features) for _ in range(2)])

        # 🌟 テールの PixelShuffle の倍率を「8倍」に完全ロック！
        # 12x12 の最終特徴マップを 8倍 することで、12 × 8 ＝ ジャスト「96x96」のGTサイズへ大復活！
        # 必要な出力チャンネル数： 3ch * (8^2) = 192チャンネル
        self.tail = nn.Sequential(
            nn.Conv2d(features, features, kernel_size=3, padding=1, bias=True),
            LayerNorm2d(features),
            nn.Conv2d(features, out_channels * (8 ** 2), kernel_size=3, padding=1, bias=True)
        )
        self.shuffle = nn.PixelShuffle(upscale_factor=8)

    def forward(self, x):
        b, c, h, w = x.shape  # x: [B, 3, 24, 24]

        # 1. 劣化入力画像を 2倍Unshuffle ➔ [B, 12, 12, 12] へスマート圧縮
        x_unshuffled = self.unshuffle(x)

        # 2. 不純物ゼロのピュアな 12ch のまま、黄金のヘッドリレーへダイレクト突入！
        s = self.head(x_unshuffled)  # [B, 64, 12, 12] へ整合完了！
        s = self.enc(s)

        s_deep = self.down(s)        # [B, 128, 6, 6]
        s_deep = self.enc_deep(s_deep)

        out = self.down_deep(s_deep) # [B, 256, 3, 3]
        out = self.bottleneck(out)

        # デコーダー深層（鉄壁のサイズ自動整合ガード！）
        out = self.up_deep(out)
        if s_deep.shape[2:] != out.shape[2:]:
            s_deep = F.interpolate(s_deep, size=out.shape[2:], mode='nearest')
        out = torch.cat([out, s_deep], dim=1) # [B, 256, 6, 6] ➔ 綺麗に合流！
        out = self.dec_deep_conv(out)
        out = self.dec_deep(out)

        # デコーダー表層（ここも同様に鉄壁サイズガードを配置！）
        out = self.up(out)
        if s.shape[2:] != out.shape[2:]:
            s = F.interpolate(s, size=out.shape[2:], mode='nearest')
        out = torch.cat([out, s], dim=1) # [B, 128, 12, 12] ➔ 綺麗に合流！
        out = self.dec_conv(out)
        out = self.dec(out)

        # 3. 出力層（8倍 PixelShuffle により、一気に 96x96 全面へ綺麗に復元！）
        out = self.tail(out)
        res_detail = self.shuffle(out) # [B, 3, 96, 96] ➔ 正解画像(GT)の 96x96 と完全シンクロ！

        # 4. 🌟【鉄壁のグローバルスキップ合流】
        # AIが弾き出してくれた res_detail の本物の最終形状(H, W)を直接ターゲットに指定して
        # 入力画像 x を bilinear 拡大させ、キャンバスの大きさを 100% 完全自動同期させます！
        target_h, target_w = res_detail.shape[2], res_detail.shape[3]
        base_upscaled = F.interpolate(
            x,
            size=(target_h, target_w),
            mode='bilinear',
            align_corners=False
        )

        return base_upscaled + res_detail


# =====================================================================
# 📦 2. 損失関数
# =====================================================================
class CharbonnierLoss(nn.Module):
    def __init__(self, eps=1e-3): # 🌟論文の標準値は 1e-3 (10のマイナス3乗) が多いです
        super().__init__()
        self.eps_sq = eps ** 2  # 🌟 ここで最初から二乗（ε^2）を作っておく

    def forward(self, x, y):
        diff = x - y
        # (diffの二乗) ＋ (epsの二乗) の平方根
        return torch.mean(torch.sqrt(diff * diff + self.eps_sq))

class HybridSpectralLoss(nn.Module):
    def __init__(self, eps=1e-3, fft_weight=0.02):
        super().__init__()
        self.charbonnier = CharbonnierLoss(eps=eps)
        self.fft_weight = fft_weight
    def forward(self, pred, gt):
        l_spa = self.charbonnier(pred, gt)
        pred_fft = torch.fft.rfft2(pred, norm='ortho')
        gt_fft = torch.fft.rfft2(gt, norm='ortho')
        l_freq = torch.mean(torch.abs(pred_fft - gt_fft))
        return l_spa + self.fft_weight * l_freq

# =====================================================================
# 📈 5. 厳密なYチャンネル（輝度）PSNR・直交ロス計算関数 (MATLAB準拠)
# =====================================================================

def calculate_orthogonal_loss_bak(model, beta=1e-4):
    """クラスではなく関数として定義したバージョン"""
    ortho_loss = 0.0
    count = 0
    
    for m in model.modules():
        if isinstance(m, nn.Conv2d) and m.groups == 1:
            W = m.weight
            W_flat = W.view(W.size(0), -1)
            
            if W_flat.size(0) > W_flat.size(1):
                I = torch.eye(W_flat.size(1), device=W.device, dtype=W.dtype)
                W_tW = torch.matmul(W_flat.t(), W_flat)
            else:
                I = torch.eye(W_flat.size(0), device=W.device, dtype=W.dtype)
                W_tW = torch.matmul(W_flat, W_flat.t())
            
            ortho_loss += LA.norm(W_tW - I, ord='fro') ** 2
            count += 1
            
    if count == 0:
        return torch.tensor(0.0, device=next(model.parameters()).device)
        
    return beta * (ortho_loss / count)

def calculate_orthogonal_loss(model, beta=1e-4):
    """
    画質（PSNR）向上に特化した直交損失
    1x1 Convを除外し、フィルター間の不要な重複（冗長性）だけを削る
    """
    ortho_loss = 0.0
    count = 0
         
    for m in model.modules():
        # 条件追加: kernel_size が 1 より大きい（3x3 など）メインの畳み込み層だけを対象にする
        if m.__class__.__name__ == 'Conv2d' and getattr(m, 'groups', 1) == 1:
            if hasattr(m, 'kernel_size') and m.kernel_size[0] <= 1:
                continue # 1x1 Conv (CA層やデコーダーのチャンネル調整) は画質低下を招くためスキップ
                
            W = m.weight
            W_flat = W.view(W.size(0), -1)
                         
            # グラム行列（フィルター間の類似度マップ）を計算
            if W_flat.size(0) > W_flat.size(1):
                W_tW = torch.matmul(W_flat.t(), W_flat)
                dim = W_flat.size(1)
            else:
                W_tW = torch.matmul(W_flat, W_flat.t())
                dim = W_flat.size(0)
            
            # 【画質向上のためのトリック】
            # 自分自身との類似度（対角成分）の縛りを緩め、他のフィルターとの重複（非対角成分）だけを0に近づける
            I = torch.eye(dim, device=W.device, dtype=W.dtype)
            diff = W_tW * (1.0 - I) # 対角成分をゼロにして消し去る
            
            # 残った非対角成分（冗長な重なり）の二乗和をペナルティにする
            ortho_loss += (diff ** 2).sum()
            count += 1
                 
    if count == 0:
        return torch.tensor(0.0, device=next(model.parameters()).device)
             
    return beta * (ortho_loss / count)

# =====================================================================
# 📦 3. Windowsマルチプロセス安全・無限サンプラー
# =====================================================================
class WindowsSafeInfiniteRandomSampler(Sampler):
    def __init__(self, data_source):
        super().__init__()
        self.num_samples = len(data_source)

    def __iter__(self):
        return self._InfiniteIterator(self.num_samples)

    class _InfiniteIterator:
        def __init__(self, num_samples):
            self.num_samples = num_samples
            self.current_idx = 0
            # 初回呼び出し時のインデックスシャッフル
            self._reset_order()

        def _reset_order(self):
            self.order = torch.randperm(self.num_samples).tolist()
            self.current_idx = 0

        def __iter__(self):
            return self

        def __next__(self):
            if self.current_idx >= self.num_samples:
                self._reset_order()

            idx = self.order[self.current_idx]
            self.current_idx += 1
            return idx

# --------------------------------------------
# worker_init_fn
# --------------------------------------------

def worker_init_fn(worker_id):
    # 各ワーカーに一意のシードを割り振る
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


# =====================================================================
# 💾 4. 128px HDF5 直読み超高速Dataset (Cubic縮小・シングル劣化仕様)
# =====================================================================
class DIV2KH5Dataset(Dataset):
    def __init__(self, h5_path, upscale_factor=4):
        super().__init__()
        self.h5_path = h5_path
        self.sf = upscale_factor  # 2 または 4

        self.h5_file = None
        self.patches_dataset = None

        with h5py.File(self.h5_path, 'r') as f:
            self.total_patches = len(f['patches'])
            self.h5_patch_size = f['patches'].shape[1]

        # モデルへの入力解像度(LQ)をあなたの狙い通り「64x64」に完全固定！
        self.lq_size = self.h5_patch_size // self.sf
        
        # 倍率（sf）に応じて、正解画像(GT)が保持すべき正確なサイズを逆算
        self.gt_size = self.lq_size * self.sf  

        print(f"データセット初期化完了")
        print(f"   ➔ 設定倍率: x{self.sf} 超解像タスク")
        print(f"   ➔ 入力LQサイズ: {self.lq_size}x{self.lq_size} ➔ 正解GTサイズ: {self.gt_size}x{self.gt_size}")
        print(f"   ➔ 総パッチ数: {self.total_patches} 枚")

    def __len__(self):
        return self.total_patches

    def __getitem__(self, idx):
        if self.h5_file is None:
            self.h5_file = h5py.File(self.h5_path, 'r', swmr=True)
            self.patches_dataset = self.h5_file['patches']

        # 1. 📦 HDF5から 128x128 のオリジナルパッチをクリーンに直読み [0 〜 255 の生BGR画像]
        img_orig_np = self.patches_dataset[idx]

        # =====================================================================
        # 🌟【大正解の順序】：劣化を施す「前」に、128pxの段階でまず完璧にデータ拡張！
        # =====================================================================
        # これにより、拡張された後の高画質画像に対して、
        # 正しい座標(0,0)からJPEGの8x8格子や異方性ボケが100%正確な物理法則で焼き付けられます！
        if np.random.random() > 0.5: img_orig_np = np.ascontiguousarray(img_orig_np[:, ::-1, :]) # 左右反転
        if np.random.random() > 0.5: img_orig_np = np.ascontiguousarray(img_orig_np[::-1, :, :]) # 上下反転
        rot_k = np.random.randint(0, 4)
        if rot_k > 0: img_orig_np = np.ascontiguousarray(np.rot90(img_orig_np, rot_k))           # 回転拡張

        # 2. 拡張されきった最高画質のパッチを、そのまま正解ベース画像「img_gt_base」へ！
        img_gt_base = img_orig_np.copy()  # のクリーンな生GT（BGR）

        # 3. 本家公式レンジへのアジャスト：BGR ➔ RGB反転 ＆ [0.0 〜 1.0] への完全浮動小数点化！ [INDEX]
        img_gt_rgb = cv2.cvtColor(img_gt_base, cv2.COLOR_BGR2RGB)
        img_gt_input = img_gt_rgb.astype(np.float32) / 255.0

        # =====================================================================
        # 🔨【本物の退化リレー】：拡張済みの綺麗な画像に対して、BSRGANエンジンを完全駆動！
        # =====================================================================
        # 第一引数: すでに反転・回転が完了している [0.0 〜 1.0] レンジのフル解像度 RGB 画像 [INDEX]
        # sf: 2倍仕様 / lq_patchsize: あなたの神ハックサイズ「64」をダイレクト指定！ [INDEX, INDEX]
        # 
        # 完璧な物理法則に従って「Wぼかし×Wリサイズ×Wノイズ×ダブルJPEG」の嵐を駆け抜け、
        # 最後の random_crop により、位置・サイズが1ミリの狂いもなく完全シンクロした
        # 『本物の劣化画像 (img_L_np: 64x64)』と『本物の正解画像 (img_H_np: 128x128)』が返ってきます！！！ [INDEX]
        img_lq_np, img_gt_np = blindsr.degradation_bsrgan_32(
            img_gt_input, 
            sf=self.sf
        )

        # 4. 🔀 形状入れ替え（HWC ➔ CHW）を行ってテンソル化
        # すべての劣化と拡張が終わった最高のデータです。末尾での /255.0 や反転は挟まず、ストレートにパック！ [INDEX]
        img_gt = torch.from_numpy(np.ascontiguousarray(img_gt_np)).permute(2, 0, 1).float()
        img_lq = torch.from_numpy(np.ascontiguousarray(img_lq_np)).permute(2, 0, 1).float()

        # 訓練ループの while 冒頭へ、完全シンクロした L 和 H が一寸の狂いもなく返ります！ [INDEX]
        return img_lq, img_gt


# =====================================================================
# 🔍 6. 128px版・倍率自動可変型 検証関数 (Kodak24生フォルダ直接読み込み対応)
# =====================================================================
def validate_model(model, img_paths, upscale_factor=4, device=torch.device('cuda'), criterion_perceptual=None):

    # 乱数状態の一時退避
    py_random_state = random.getstate()
    np_random_state = np.random.get_state()
    
    # 検証専用のマジックナンバー「42」で完全固定
    random.seed(42)
    np.random.seed(42)

    model.eval()
    psnr_list = []
    lpips_list = []  # 🌟 LPIPS追加：スコア記録用リスト

    with torch.no_grad():
        for path in img_paths:
            img_gt_orig = cv2.imread(path, cv2.IMREAD_COLOR)
            if img_gt_orig is None: continue
            
            h_orig, w_orig, _ = img_gt_orig.shape

            # 1. 🧱 16の倍数ミラーパディングガード（U-Netの割り切れ保証）
            h_pad = (16 - h_orig % 16) % 16
            w_pad = (16 - w_orig % 16) % 16
            if h_pad != 0 or w_pad != 0:
                img_gt_strict = cv2.copyMakeBorder(img_gt_orig, 0, h_pad, 0, w_pad, cv2.BORDER_REFLECT)
            else:
                img_gt_strict = img_gt_orig.copy()
                
            h_even, w_even, _ = img_gt_strict.shape

            # 2. 🎨 [0.0 〜 1.0] の「純粋な RGB」にコンバート
            img_gt_rgb = cv2.cvtColor(img_gt_strict, cv2.COLOR_BGR2RGB)
            img_gt_input = img_gt_rgb.astype(np.float32) / 255.0

            # 🌟【超解像のベース縮小】
            img = cv2.resize(
                img_gt_input, 
                (w_even // upscale_factor, h_even // upscale_factor), 
                interpolation=cv2.INTER_CUBIC
            )

            # 🌟【検証専用スリム化劣化ループ】
            shuffle_order = random.sample(range(4), 4)
            jpeg_prob = 0.9

            for i in shuffle_order:
                # ぼかし処理1
                if i == 0:
                    img = blindsr.add_blur_32(img, upscale_factor)  # ⭕ 共通化
                
                # ぼかし処理2（ダブルブラーの再現）
                elif i == 1:
                    img = blindsr.add_blur_32(img, upscale_factor)  # ⭕ 共通化

                # ガウスノイズ処理
                elif i == 2:
                    img = blindsr.add_Gaussian_noise_32(img)  # ⭕ 共通化

                # JPEG圧縮ノイズ処理
                elif i == 3:
                    if random.random() < jpeg_prob:
                        img = blindsr.add_JPEG_noise(img)

            # 最終JPEG圧縮ノイズを焼き付ける
            img_lq_np = blindsr.add_JPEG_noise(img)

            # 3. 🔀 形状入れ替え（HWC ➔ CHW）を行ってテンソル化
            img_lq_tensor = torch.from_numpy(np.ascontiguousarray(img_lq_np)).permute(2, 0, 1).float()
            img_lq_tensor = img_lq_tensor.unsqueeze(0).to(device)

            # 🚀 モデル推論（フルサイズの一枚絵のまま通過！）
            output_tensor = model(img_lq_tensor)
            
            # 【LPIPS用のテンソルキープ】
            # 後処理で削る前の、モデルから出てきた直後の浮動小数点テンソル[0.0 ~ 1.0]をクローン
            sr_lpips_in = output_tensor.clone().clamp(0.0, 1.0)
            
            # 後処理：バッチ次元解除 ➔ クリップ ➔ HWCに戻して NumPy 配列へ
            output_tensor = output_tensor.squeeze(0).cpu().clamp(0.0, 1.0).permute(1, 2, 0).numpy()
            img_sr_np = (output_tensor * 255.0).round().astype(np.uint8)
            
            # RGB ➔ BGRに戻して元のOpenCVパイプラインへ引き戻す
            img_sr_np = np.ascontiguousarray(img_sr_np[:, :, ::-1])

            # 4. 🌟【完璧なスライスカット】：upscale_factorの座標へジャストカット復元
            if h_pad != 0 or w_pad != 0:
                img_sr_np = img_sr_np[0:h_orig * upscale_factor, 0:w_orig * upscale_factor, :]
                img_gt_final = img_gt_orig
            else:
                img_gt_final = img_gt_strict

            # 厳密なY-PSNR計算 (境界の 8px を除外して測定)
            psnr = util.calculate_y_channel_psnr(img_sr_np, img_gt_final, border=8)
            psnr_list.append(psnr)

            # =====================================================================
            # 🌟【LPIPS（知覚損失）のサイズ不一致を完全封殺して計算】
            # =====================================================================
            # 正解画像（img_gt_strict）をテンソル化し、モデル出力（sr_lpips_in）と縦横サイズを「完璧に一致」させます
            gt_lpips_tensor = torch.from_numpy(np.ascontiguousarray(img_gt_input)).permute(2, 0, 1).float()
            gt_lpips_in = gt_lpips_tensor.unsqueeze(0).to(device)

            # LPIPSネットワークに入力して評価 (範囲を LPIPS の仕様 [-1.0 ~ 1.0] に内部変換)
            sr_lpips_norm = sr_lpips_in * 2.0 - 1.0
            gt_lpips_norm = gt_lpips_in * 2.0 - 1.0
            
            perceptual_loss = criterion_perceptual(sr_lpips_norm, gt_lpips_norm).mean().item()
            lpips_list.append(perceptual_loss)

    # 【乱数の完全復元リレー】
    random.setstate(py_random_state)
    np.random.set_state(np_random_state)

    model.train() 
    return np.mean(psnr_list), np.mean(lpips_list)

"""
# --------------------------------------------
# CustomMultiStepLR
# --------------------------------------------
"""
import bisect
from torch.optim.lr_scheduler import _LRScheduler

class CustomMultiStepLR(_LRScheduler):
    """
    🌟 【PyTorch公式の IndexError バグを完全消滅させる、鉄壁のカスタムスケジューラー】
    イテレーションベースで数万歩走らせても、bisect（二分探索）を使うことで、
    100%安全に、かつミリ単位で正確にマイルストーンでの 1/10 減衰を実行します。
    """
    def __init__(self, optimizer, milestones, gamma=0.1, last_epoch=-1):
        self.milestones = sorted(milestones)
        self.gamma = gamma
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        count = bisect.bisect_right(self.milestones, self.last_epoch)
        return [base_lr * (self.gamma ** count) for base_lr in self.base_lrs]

# ==========================================
# 🏃 1. 訓練メインパイプライン（関数化）
# ==========================================
def main():
    """
    KAIR方式（完全イテレーション管理）
    """
    is_transfer_learning = False  # 💡TrueにするとFlickr2K用の転移学習モードに自動切替
    upscale_factor = 4

    real_batch_size = 8           # VRAM制限に合わせた物理サイズ
    virtual_batch_size = 32       # BatchNorm2dが最高に安定する理想のバッチサイズ
    accumulation_steps = virtual_batch_size // real_batch_size

    updates_per_epoch = 100    # 1エポックあたりの重み更新回数を「100回」に完全固定
    epochs = 300              # 総アップデート数 100,000回 (100回 × 1000エポック)
    total_updates = epochs * updates_per_epoch
    warmup_iters = 10 * updates_per_epoch       # 5,000回 (50エポック分)
    
    # base_lr = 3e-4             # フェーズ1：DF2Kデータセット
    base_lr = 3e-5             # フェーズ2：OSTデータセット
    orth_lambda = 1e-4

    checkpoint_dir = "checkpoints"
    os.makedirs(checkpoint_dir, exist_ok=True)

    suffix = "ost" if is_transfer_learning else "df2k"
    checkpoint_path = os.path.join(checkpoint_dir, f"naflk_unet_realSR_2x_{suffix}_latest.pth")
    best_model_path = os.path.join(checkpoint_dir, f"naflk_unet_realSR_2x_{suffix}_best.pth")

    # 🌟 KAIR方式：再開（Resume）用フラグ
    is_resume = False              # 途中から再開する場合は True にする
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = FFD_NAF_U_Net_SR_X4().to(device)
    criterion = HybridSpectralLoss(eps=1e-6, fft_weight=0.02).to(device)
    # 🌟 LPIPS追加：VGGバックボーンのLPIPS評価器を生成（評価モード、GPUへ）
    criterion_perceptual = lpips.LPIPS(net='vgg').to(device).eval()

    # 🌟 【新設計】MultiStepLR 用のマイルストーン（アップデート回数基準）の作成
    # 100,000アップデートに対して、[6万歩, 9万歩, 9.5万歩] で落とします。
    milestones_iters = [
        int(total_updates * 0.50),  # 50%（3.2万回）: 3e-4 ➔ 3e-5（大まかなノイズ除去の完成）！
        int(total_updates * 0.90)   # 90%（5.8回）: 3e-6 ➔ 3e-7（極小歩幅の超精密デバッグモード）
    ]

    # 直交化を完全に停止するアップデート回数（95,000更新目にロック）
    orth_stop_updates = milestones_iters[0]

    # ベースとなるオプティマイザ (初期LRを本振りの1/10である 3e-5 に設定)
    optimizer = optim.AdamW(model.parameters(), lr=base_lr, weight_decay=1e-4)

    # ウォームアップ(1,000回更新で 3e-6 から 3e-5 へ立ち上げ)
    scheduler_wu = lr_scheduler.LinearLR(optimizer, start_factor=0.1, total_iters=warmup_iters)

    # メインの MultiStepLR (マイルストーンをウォームアップ分シフト)
    scheduler_main = CustomMultiStepLR(
        optimizer, 
        milestones=[m_iter - warmup_iters for m_iter in milestones_iters], 
        gamma=0.1
    )
    # 合体（1,000イテレーション目でロック)
    scheduler = lr_scheduler.SequentialLR(
        optimizer, 
        schedulers=[scheduler_wu, scheduler_main], 
        milestones=[warmup_iters]
    )

    if is_resume:
        # パターン1: 完全な続きからの再開（モデル、オプティマイザ、スケジューラを最後に全ロード）
        div2k_dataset = DIV2KH5Dataset(h5_path="E:/datasets/div2k_train_patches128.h5", upscale_factor=upscale_factor)
        flickr_lite_dataset = DIV2KH5Dataset(h5_path="E:/datasets/flickr2k_128px_vgg_high_info.h5", upscale_factor=upscale_factor)
        dataset = torch.utils.data.ConcatDataset([div2k_dataset, flickr_lite_dataset])
        print(f"🌱 【フェーズ1】DF2K (x{upscale_factor}超解像) スクラッチ学習を開始します。")
        if os.path.exists(checkpoint_path):
            print(f"🔄 中断データ(Resume)を検出しました。完全復元を開始します: {checkpoint_path}")
            checkpoint = torch.load(checkpoint_path, map_location=device)
            model.load_state_dict(checkpoint['model_state_dict'])
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])  # 👈 ここで一度古い state_dict がロードされますが...
            start_epoch = checkpoint['epoch'] + 1
            best_lpips = checkpoint['best_lpips']

            print(f"   ➔ 🛠️ 復元成功: Epoch {checkpoint['epoch']} の状態から学習を再開します。 (Best: {best_lpips:.4f})")
        else:
            raise FileNotFoundError(f"❌ 再開用ファイル(resume_path)が見つかりません: {resume_path}")

    elif is_transfer_learning:
        # パターン2: 前フェーズからの引き継ぎ（モデルの重みだけを一番最初にロード）
        dataset = DIV2KH5Dataset(h5_path="E:/datasets/ost_train_patches128.h5", upscale_factor=upscale_factor)
        model_load_path = os.path.join(checkpoint_dir, "naflk_sr_df2k_final.pth")
        if os.path.exists(model_load_path):
            print(f"📦 先ほど完走したフェーズ1の最終重みを完全ロードしました: {model_load_path}")
            model.load_state_dict(torch.load(model_load_path, map_location=device))
        else:
            raise FileNotFoundError(f"❌ 転移学習元の重みファイルが見つかりません: {model_load_path}")
        print(f"🔄 【フェーズ2】OSTテクスチャ (x{upscale_factor}超解像) 転移学習を開始します。")
        start_epoch = 1
        best_lpips = float('inf')
    else:
        # パターン3: まったくの最初から（スクラッチ学習）
        div2k_dataset = DIV2KH5Dataset(h5_path="E:/datasets/div2k_train_patches128.h5", upscale_factor=upscale_factor)
        dataset = DIV2KH5Dataset(h5_path="E:/datasets/flickr2k_128px_vgg_high_info.h5", upscale_factor=upscale_factor)
        #dataset = torch.utils.data.ConcatDataset([div2k_dataset, flickr_lite_dataset])
        print(f"🌱 【フェーズ1】DF2K (x{upscale_factor}超解像) スクラッチ学習を開始します。")
        start_epoch = 1
        best_lpips = float('inf')

    # DataLoaderの構築
    # dataset = DIV2KH5Dataset(h5_path=h5_path, upscale_factor=upscale_factor)
    sampler = WindowsSafeInfiniteRandomSampler(dataset)
    train_loader = DataLoader(
        dataset=dataset, batch_size=real_batch_size, sampler=sampler,
        num_workers=2, worker_init_fn=worker_init_fn, pin_memory=True, drop_last=True
    )
    data_iter = iter(train_loader)
    val_img_paths = sorted(glob.glob(os.path.join('E:/datasets/Kodak24', '*.png')))

    # 視覚化ツールの初期化
    writer = SummaryWriter('runs/ost')
    global_update_count = (start_epoch - 1) * updates_per_epoch

    # 訓練ループ本体
    for epoch in range(start_epoch, epochs + 1):  # 🌟 epochsまで回すため +1
        model.train()
        
        # 🌟 このエポック（100回更新分）の平均を出すための積算カウンター
        running_loss = 0.0
        running_orth_sum = 0.0
        running_orth_last = 0.0

        optimizer.zero_grad(set_to_none=True)

        # tqdmの進捗バー（100回更新で満タン、終わったら leave=False で消去）
        pbar = tqdm(total=updates_per_epoch, desc=f"Epoch [{epoch}/{epochs}]", leave=False)
        
        update_step = 0      # 実際に重みが更新された数 (0〜100)
        accum_count = 0      # 勾配累積のカウンター (0〜4)

        # 🌟 100回重みが更新されるまで、このエポックのwhileループを回し続ける
        while update_step < updates_per_epoch:
            img_lq, img_gt = next(data_iter)

            # =====================================================================
            # 🖼️ 【学習開始直前・B=8完全同期セーフティストップ回路】
            # =====================================================================
            import matplotlib.pyplot as plt
            import sys
    
            print("🔍 [目視デバッグ] Flickr78万枚の DataLoader から最初のバッチを引き出して検査中...")
            img_lq_check, img_gt_check = next(data_iter)
            desired_pairs = 8
            # 🌟 現在のリアルなバッチサイズ（今回は 8）を動的に引っこ抜きます！
            current_batch_size = img_lq_check.shape[0] 
            # 表示するペアの数を、バッチサイズの上限（8枚なら4組）に完璧にアジャスト
            display_pairs = current_batch_size // 2 

            print(f"   ➔ 劣化入力画像(img_lq)のテンソル形状: {img_lq_check.shape} (期待値: [B, 3, 32, 32])")
            print(f"   ➔ 正解高画質(img_gt)のテンソル形状: {img_gt_check.shape} (期待値: [B, 3, 128, 128])")
            print(f"   ➔ 数値レンジ: img_lq [{img_lq_check.min():.2f} 〜 {img_lq_check.max():.2f}], img_gt [{img_gt_check.min():.2f} 〜 {img_gt_check.max():.2f}]")

            # 縦列を表示ペア数（4行）× 横2列（LQとGTの対比）の美しいキャンバスを生成！
            fig, axes = plt.subplots(display_pairs, 2, figsize=(10, 3 * display_pairs))
            fig.suptitle("🔥 [Flickr 4倍戦] 開始直前・H/L完全同期チェック (左:劣化LQ / 右:正解GT)", fontsize=14, color='cyan')

            if display_pairs == 1:
                axes = np.expand_dims(axes, axis=0)
            # バッチ内のペア数分（4回）だけ、1マスのすれ違いもなく安全に展開ループ
            for idx in range(display_pairs):
                lq_img = img_lq_check[idx].permute(1, 2, 0).cpu().numpy()
                gt_img = img_gt_check[idx].permute(1, 2, 0).cpu().numpy()
        
                # 左列：劣化画像（img_lq）
                ax_lq = axes[idx, 0]
                ax_lq.imshow(lq_img)
                ax_lq.set_title(f"LQ {idx+1} ({lq_img.shape[0]}x{lq_img.shape[1]})", fontsize=10)
                ax_lq.axis('off')
        
                # 右列：それと「1chの狂いもなく完全同期した」正解画像（img_gt）
                ax_gt = axes[idx, 1]
                ax_gt.imshow(gt_img)
                ax_gt.set_title(f"GT {idx+1} ({gt_img.shape[0]}x{gt_img.shape[1]})", fontsize=10)
                ax_gt.axis('off')

            plt.tight_layout()
            plt.show() # 🌟 ここで画面に4組（計8枚）の最高のアライメント画像が飛び出します！
    
            print("\n🛑 [セーフティストップ] 最初の画像ペアの目視確認が正常に完了したため、ここで処理を安全に一時停止しました。")
            print("   ➔ 色味（RGB）や、後追い幾何学拡張による回転の完全シンクロの手応えを鑑賞できたら、")
            print("   ➔ このデバッグブロックを『丸ごとコメントアウト（または消去）』して、いよいよ4倍超超解像の10万回戦を爆走させてください！\n")
    
            sys.exit(0)
            # =====================================================================



            img_lq, img_gt = img_lq.to(device), img_gt.to(device)

            # 🌟 総更新回数をベースに直交化フェーズ（ウォームアップ明け 〜 95%未満）を判定
            #is_orth_phase = (warmup_iters < global_update_count < orth_stop_updates)
            is_orth_phase = False
            # 1. 順伝播 ＆ 勾配累積のスケール補正
            output = model(img_lq)
            base_loss = criterion(output, img_gt)

            if is_orth_phase:
                orth_penalty = calculate_orthogonal_loss(model, beta=orth_lambda)
            else:
                orth_penalty = torch.tensor(0.0, device=device, dtype=torch.float32)

            total_loss = base_loss + orth_penalty

            (total_loss / accumulation_steps).backward()

            running_loss += base_loss.item()
            running_orth_sum += orth_penalty.item()
            running_orth_last = orth_penalty.item()  # 直近の値を保持

            accum_count += 1

            # 2. 🌟 4回データが溜まったら、1回の重み更新（アップデート）を行う
            if accum_count == accumulation_steps:
                # 勾配クリッピングをしてから、実際に重みを更新
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)  # 🌟 次の4回のためにクリア

                # 重み更新が成功した「この瞬間」にステップ駆動スケジューラーを進める
                scheduler.step()

                update_step += 1
                global_update_count += 1
                accum_count = 0  # 蓄積リセット
                
                # TensorBoardに1更新ごとの生の値を記録
                curr_lr = optimizer.param_groups[0]['lr']
                writer.add_scalar('Train/Learning_Rate', curr_lr, global_update_count)
                #writer.add_scalar('Train/Loss_L1_Step', loss.item(), global_update_count)

                # tqdmプログレスバーを1進め、右端の生ログを更新
                pbar.update(1)
                pbar.set_postfix({
                    "loss": f"{base_loss.item():.4f}",
                    "orth": f"{running_orth_last:.5f}"
                })

        # barを閉じる
        pbar.close()

        # ==========================================
        # 📢 3. 1エポック（100回更新＝データ400回ロード）終了ごとの定期処理
        # ==========================================
        # 100回更新に要した全データロード回数（400回分）で割って完璧な平均値を出す
        actual_data_steps = updates_per_epoch * accumulation_steps  # 400
        avg_loss = running_loss / actual_data_steps
        avg_orth = running_orth_sum / updates_per_epoch

        # TensorBoardへエポック平均をプロット
        writer.add_scalar('Loss/Train_L1_Epoch', avg_loss, epoch)
        writer.add_scalar('Loss/Train_Orth_Epoch', avg_orth, epoch)

        current_total_updates = epoch * updates_per_epoch

        # 🌟 4000の倍数、または最終エポック（epoch=999）の終了時にカチッと100%完全同期発動！
        if current_total_updates % 1000 == 0 or epoch == epochs:
            print(f"\n🔮 [定期精密検査] 総 {current_total_updates:,} アップデート到達。Kodak24検証を開始します...")
            
            # シードロック安全ガード付きの検証関数を呼び出し [INDEX]
            val_psnr, val_lpips = validate_model(model, val_img_paths, upscale_factor, device, criterion_perceptual)
            writer.add_scalar('Val/PSNR_Kodak24_Iter', val_psnr, current_total_updates)
            writer.add_scalar('Val/LPIPS_Kodak24_Iter', val_lpips, current_total_updates)
            print(f"Validation - PSNR: {val_psnr:.2f} dB, LPIPS: {val_lpips:.4f}")
            # print(f"📊 [検証結果] Val PSNR: {val_psnr:.3f}dB (ベスト記録: {best_psnr:.3f}dB)")

            # ベストスコアの更新・最高重みの保存判定（LPIPS基準）
            if val_lpips < best_lpips:
                best_lpips = val_lpips
                torch.save(model.state_dict(), best_model_path)
                print(f"🌟 最高知覚画質更新！ベストモデルをドライブへ保存しました (Best LPIPS: {best_lpips:.4f})")
        else:
            # 4000の倍数以外の中間エポック（39周分）は重い処理を完全にスキップ！
            val_lpips = best_lpips

        # 毎エポック終了時の美しいコンソール進捗ログ（表示は人間直感の「1〜1000」で表示）
        curr_lr = optimizer.param_groups[0]['lr']
        print(f"✅ Epoch [{epoch}/{epochs}] (総更新: {current_total_updates:,}歩) | LR: {curr_lr:.7f} | Loss: {avg_loss:.6f} | Orth: {avg_orth:.6f}")

        # 中断・再開用のチェックポイントを毎エポック確実に上書き保存（熱暴走・切断対策）
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'best_lpips': best_lpips
        }, checkpoint_path)

    # 最終モデルの保存
    final_path = os.path.join(checkpoint_dir, f"naflk_sr_{suffix}_final.pth")
    torch.save(model.state_dict(), final_path)
    print(f"✨ フェーズ完了！ 最終モデル保存先: {final_path}")

if __name__ == '__main__':
    main()