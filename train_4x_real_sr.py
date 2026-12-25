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
    # 🌟 features のデフォルト値を2倍タスクでも完璧に「64」へ換装！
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

        # 🌟 テールの PixelShuffle の倍率を「4倍」にロック！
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
        res_detail = self.shuffle(out) # [B, 3, 128, 128] ➔ 正解画像(GT)の 128x96 と完全シンクロ！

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

class PyTorchSSIMLoss(nn.Module):
    def __init__(self, window_size=11, sigma=1.5, channels=3):
        super().__init__()
        self.window_size = window_size
        self.channels = channels
        
        # 提示コードの cv2.getGaussianKernel(11, 1.5) をPyTorchで再現
        kernel = self._gaussian_kernel(window_size, sigma)
        # 外積（np.outer）を計算して2Dガウシアンウィンドウを作成
        window = kernel.unsqueeze(1) @ kernel.unsqueeze(0)
        # PyTorchのconv2d用に形状を [channels, 1, H, W] に整形して登録
        self.register_buffer('window', window.expand(channels, 1, window_size, window_size).contiguous())

    def _gaussian_kernel(self, size, sigma):
        coords = torch.arange(size, dtype=torch.float32) - (size - 1) / 2
        kernel = torch.exp(-coords**2 / (2 * sigma**2))
        return kernel / kernel.sum()

    def forward(self, img1, img2):
        """
        img1, img2: [B, C, H, W] の PyTorch Tensor (データ範囲: 0.0 ~ 1.0)
        """        
        C1 = 0.01 ** 2
        C2 = 0.03 ** 2
        
        # 提示コードの cv2.filter2D の挙動をグループ畳み込みで再現（パディングなし）
        # ※ 提示コードの [5:-5, 5:-5] と全く同じサイズ縮小（valid）になります
        mu1 = F.conv2d(img1, self.window, groups=self.channels)
        mu2 = F.conv2d(img2, self.window, groups=self.channels)
        
        mu1_sq = mu1 ** 2
        mu2_sq = mu2 ** 2
        mu1_mu2 = mu1 * mu2
        
        sigma1_sq = F.conv2d(img1 ** 2, self.window, groups=self.channels) - mu1_sq
        sigma2_sq = F.conv2d(img2 ** 2, self.window, groups=self.channels) - mu2_sq
        #sigma12 = F.conv2d(img1 * img2, self.window, groups=self.channels) - mu12 = F.conv2d(img1 * img2, self.window, groups=self.channels) - mu1_mu2
        sigma12 = F.conv2d(img1 * img2, self.window, groups=self.channels) - mu1_mu2


        ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
        
        # ロスとして扱うため、1から引いて最小化できるようにする
        return 1.0 - ssim_map.mean()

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

        img_lq_np, img_gt_np = blindsr.degradation_bsrgan_plus_32(
            img_gt_input, 
            sf=self.sf,
            use_sharp=False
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
            shuffle_order = random.sample(range(13), 13)
            poisson_prob, speckle_prob = 0.1, 0.1

            for i in shuffle_order:
                # ぼかし処理（i=0, 1, 7, 8）
                if i in (0, 1, 7, 8):
                    img = blindsr.add_blur_32(img, upscale_factor)

                # ガウスノイズ処理（i=2, 9）
                elif i in (2, 9):
                    img = blindsr.add_Gaussian_noise_32(img)

                # ポアソンノイズ（i=3, 10）
                elif i in (3, 10):
                    if random.random() < poisson_prob:
                        img = blindsr.add_Poisson_noise(img)

                # スペックルノイズ（i=4, 11）
                elif i in (4, 11):
                    if random.random() < speckle_prob:
                        img = blindsr.add_speckle_noise(img)

                # JPEG圧縮ノイズ（i=6）
                elif i == 6:
                    img = blindsr.add_JPEG_noise(img)

                # ※ i=5, 12 のISPモデルは検証では使わないため自動スキップ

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

"""
# ==========================================
# 訓練メインパイプライン
# テップ3での「画質」の注目
#   ポイントステップ3が始まると、モデルは建物（レンガ・コンクリート）、植物（木の葉・芝生）、衣服の繊維といった、自然界や日常にある具体的な「凸凹の
#   ディテール（高周波成分）」を劇的に描き直すようになります。学習が進むにつれて（特に最初のマイルストーンである28,000歩を越えたあたりから）、
#   写真の「ザラッとしたリアルな空気感」が宿り始めます
# ==========================================
"""
def main():
    """
    KAIR方式（完全イテレーション管理）
    """
    is_transfer_learning = True  # 💡TrueにするとFlickr2K用の転移学習モードに自動切替
    upscale_factor = 4

    real_batch_size = 8           # VRAM制限に合わせた物理サイズ
    virtual_batch_size = 32       # BatchNorm2dが最高に安定する理想のバッチサイズ
    accumulation_steps = virtual_batch_size // real_batch_size

    updates_per_epoch = 100    # 1エポックあたりの重み更新回数を「100回」に完全固定
    epochs = 400              # 総アップデート数 40,000回 (100回 × 400エポック)
    total_updates = epochs * updates_per_epoch
    warmup_iters = 0
    base_lr = 3e-6 
    lambda_L1 = 0.85
    lambda_ssim = 0.1
    lambda_lpips = 0.05

    checkpoint_dir = "checkpoints"
    os.makedirs(checkpoint_dir, exist_ok=True)

    suffix = "ost" if is_transfer_learning else "div2k"
    checkpoint_path = os.path.join(checkpoint_dir, f"naflk_unet_realSR_2x_{suffix}_latest.pth")
    best_model_path = os.path.join(checkpoint_dir, f"naflk_unet_realSR_2x_{suffix}_best.pth")

    # 🌟 KAIR方式：再開（Resume）用フラグ
    is_resume = True              # 途中から再開する場合は True にする
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = FFD_NAF_U_Net_SR_X4().to(device)
    criterion_L1 = CharbonnierLoss(eps=1e-6).to(device)
    # 🌟 LPIPS追加：VGGバックボーンのLPIPS評価器を生成（評価モード、GPUへ）
    criterion_perceptual = lpips.LPIPS(net='vgg').to(device).eval()
    criterion_ssim = PyTorchSSIMLoss(window_size=11).to(device)

    milestones_iters = [
        int(total_updates * 0.70),  # 70%（2.8万回）: 3e-6 ➔ 3e-7
        int(total_updates * 0.90)   # 90%（3.6万回）: 3e-7 ➔ 3e-8（完全な収束）
    ]

    # 直交化を完全に停止するアップデート回数（最初のマイルストーンでロック）
    orth_stop_updates = milestones_iters[0]

    # オプティマイザ
    optimizer = optim.AdamW(model.parameters(), lr=base_lr, weight_decay=1e-4)

    # 💡 ウォームアップは不要なので、直接メインの MultiStepLR を適用
    scheduler = CustomMultiStepLR(
        optimizer, 
        milestones=milestones_iters, 
        gamma=0.1
    )

    if is_resume:
        # パターン1: 完全な続きからの再開（モデル、オプティマイザ、スケジューラを最後に全ロード）
        dataset = DIV2KH5Dataset(h5_path="E:/datasets/final_ost_texture_blend_p128.h5", upscale_factor=upscale_factor)
        print(f"🌱 ステップ3専用データセット (x{upscale_factor}超解像) 学習を開始します。")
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
            raise FileNotFoundError(f"❌ 再開用ファイル(checkpoint_path)が見つかりません: {checkpoint_path}")

    elif is_transfer_learning:
        # パターン2: 前フェーズからの引き継ぎ（モデルの重みだけを一番最初にロード）
        dataset = DIV2KH5Dataset(h5_path="E:/datasets/final_ost_texture_blend_p128.h5", upscale_factor=upscale_factor)
        model_load_path = os.path.join(checkpoint_dir, "naflk_unet_realSR_4x_flickr2k_best.pth")
        
        if os.path.exists(model_load_path):
            print(f"ステップ2の重みを確定・コピーロードしました: {model_load_path}")
            
            # 💡【修正】一度チェックポイントとして辞書を読み込む
            checkpoint = torch.load(model_load_path, map_location=device)
            
            # 💡【修正】辞書から 'model_state_dict' を安全に抽出してモデルに流し込む
            if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                model.load_state_dict(checkpoint['model_state_dict'])
            else:
                model.load_state_dict(checkpoint) # 素の重みだった場合の保険
                
        else:
            raise FileNotFoundError(f"❌ 転移学習元の重みファイルが見つかりません: {model_load_path}")
            
        print(f"🔄 ステップ3 OSTと汎用ブレンド (x{upscale_factor}超解像) 転移学習を開始します。")
        start_epoch = 1
        best_lpips = float('inf')
    else:
        # パターン3: まったくの最初から（スクラッチ学習）
        dataset = DIV2KH5Dataset(h5_path="E:/datasets/div2k_train_patches128.h5", upscale_factor=upscale_factor)
        #div2k_dataset = DIV2KH5Dataset(h5_path="E:/datasets/div2k_train_patches128.h5", upscale_factor=upscale_factor)
        #dataset = DIV2KH5Dataset(h5_path="E:/datasets/flickr2k_128px_vgg_high_info.h5", upscale_factor=upscale_factor)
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
        running_lpips_sum = 0.0
        running_lpips_last = 0.0

        optimizer.zero_grad(set_to_none=True)

        # tqdmの進捗バー（100回更新で満タン、終わったら leave=False で消去）
        pbar = tqdm(total=updates_per_epoch, desc=f"Epoch [{epoch}/{epochs}]", leave=False)
        
        update_step = 0      # 実際に重みが更新された数 (0〜100)
        accum_count = 0      # 勾配累積のカウンター (0〜4)

        # 🌟 100回重みが更新されるまで、このエポックのwhileループを回し続ける
        while update_step < updates_per_epoch:
            img_lq, img_gt = next(data_iter)
            img_lq, img_gt = img_lq.to(device), img_gt.to(device)

            # 1. 順伝播 ＆ 勾配累積のスケール補正
            output = model(img_lq)
            base_loss = criterion_L1(output, img_gt)
            running_loss += base_loss.item()

            is_ssim_phase = True
            if is_ssim_phase:
                ssim_loss = criterion_ssim(output, img_gt)
            else:
                ssim_loss = torch.tensor(0.0, device=device)

            is_lpips_phase = True
            if is_lpips_phase:
                out_lpips = output * 2.0 - 1.0
                gt_lpips = img_gt * 2.0 - 1.0

                per_loss = criterion_perceptual(out_lpips, gt_lpips).mean()
                running_lpips_sum += per_loss.item()
                running_lpips_last = per_loss.item()  # 直近の値を保持
            else:
                per_loss = 0.0

            total_loss = (lambda_L1 * base_loss) + (lambda_ssim * ssim_loss) + (lambda_lpips * per_loss)
            (total_loss / accumulation_steps).backward() 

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
                    "L1": f"{base_loss.item():.4f}",
                    "LPIPS": f"{running_lpips_last:.5f}"
                })

        # barを閉じる
        pbar.close()

        # ==========================================
        # 📢 3. 1エポック（100回更新＝データ400回ロード）終了ごとの定期処理
        # ==========================================
        # 100回更新に要した全データロード回数（400回分）で割って完璧な平均値を出す
        actual_data_steps = updates_per_epoch * accumulation_steps  # 400
        avg_loss = running_loss / actual_data_steps
        avg_lpips = running_lpips_sum / actual_data_steps

        # TensorBoardへエポック平均をプロット
        writer.add_scalar('Loss/Train_L1_Epoch', avg_loss, epoch)
        writer.add_scalar('Loss/Train_lpips_Epoch', avg_lpips, epoch)

        current_total_updates = epoch * updates_per_epoch

        # 🌟 4000の倍数、または最終エポック（epoch=999）の終了時にカチッと100%完全同期発動！
        if current_total_updates % 4000 == 0 or epoch == epochs:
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
        print(f"✅ Epoch [{epoch}/{epochs}] (総更新: {current_total_updates:,}歩) | LR: {curr_lr:.7f} | avg_loss: {avg_loss:.6f} | avg_lpips: {avg_lpips:.6f}")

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