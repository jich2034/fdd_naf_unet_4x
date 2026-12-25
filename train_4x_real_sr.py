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
        # 5x5 大局カーネル (padding = kernel_size // 2)
        self.dwconv = nn.Conv2d(channels, channels, kernel_size=5, padding=2, groups=channels, bias=True)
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

        # Conv -> LayerNorm(内部GroupNorm) -> SimpleGate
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

class FFD_NAF_U_Net_SR_X4(nn.Module):
    def __init__(self, in_channels=3, out_channels=3, features=96):
        super().__init__()
        self.sf = 4  # 4倍超解像

        # 1. 4倍Unshuffleにより、入力の3ch画像(32x32)は 3 * 4^2 = 48ch へ超凝縮！
        # 入力 32x32 ➔ 内部空間は圧縮した「8x8 (48ch)」からスタートします。
        self.unshuffle = nn.PixelUnshuffle(downscale_factor=self.sf)
        in_ch = in_channels * (self.sf ** 2) # 3 * 16 = 48ch

        # 2. ヘッドリレー：48ch ➔ 72ch ➔ 96ch(features) へ滑らかに拡張！
        self.head = nn.Sequential(
            nn.Conv2d(in_ch, 72, kernel_size=3, padding=1, bias=True),
            LayerNorm2d(72),
            nn.ReLU(inplace=True), # 72chの生ノイズを完璧にクレンジング
            nn.Conv2d(72, features, kernel_size=3, padding=1, bias=True),
            LayerNorm2d(features)
        )

        # 1階層目 (解像度: 8x8、features=96、2連ブロック)
        self.enc = nn.Sequential(*[LargeKernelBlock(features) for _ in range(6)])
        self.down = Downsample(features) # 96ch ➔ 192ch (8x8 ➔ 4x4 へ縮小)

        # 最深ボトルネック (解像度: 4x4、最大チャンネル数: 192ch、4連ブロックで濃厚に学習)
        self.bottleneck = nn.Sequential(*[LargeKernelBlock(features * 2) for _ in range(4)])

        # デコーダー階層 (解像度: 4 ➔ 8、192ch ➔ 96ch)
        self.up = nn.ConvTranspose2d(features * 2, features, kernel_size=2, stride=2, bias=True)
        self.dec_conv = nn.Conv2d(features * 2, features, kernel_size=1, bias=True)
        self.dec = nn.Sequential(*[LargeKernelBlock(features) for _ in range(6)])

        # 3. 出力層（4倍 PixelShuffle により、一気に 128x128 全面へ復元！）
        # 3ch * (4^2) = 48チャンネル
        #self.tail = nn.Sequential(
        #    nn.Conv2d(features, features, kernel_size=3, padding=1, bias=True),
        #    LayerNorm2d(features),
        #    nn.Conv2d(features, out_channels * (self.sf ** 2), kernel_size=3, padding=1, bias=True)
        #)

        # 3 出力層　グリッドレス・テール構造
        # 拡大された32x32（パッチ時）の特徴マップの境界段差を、3x3の畳み込み層で滑らかに「アイロンがけ」して、ピュアな3ch残差エッジを削り出します。
        self.tail = nn.Sequential(
            nn.Conv2d(features, features, kernel_size=3, padding=1, bias=True),
            LayerNorm2d(features),
            nn.Conv2d(features, out_channels, kernel_size=3, padding=1, bias=True) # 出力は純粋な3ch！
        )
        #self.shuffle = nn.PixelShuffle(upscale_factor=self.sf)

    def forward(self, x):
        b, c, h, w = x.shape  # x: [B, 3, 36, 36]

        # 1. 4倍Unshuffle
        x_unshuffled = self.unshuffle(x)

        # 2. U-Net 内部処理
        s = self.head(x_unshuffled)  # [B, 96, 9, 9]
        s = self.enc(s)

        out = self.down(s)           # [B, 192, 4, 4]
        out = self.bottleneck(out)

        # デコーダー合流
        out = self.up(out)           # [B, 96, 8, 8]
        if out.shape[2:] != s.shape[2:]:
            out = F.interpolate(out, size=s.shape[2:], mode='bilinear', align_corners=False)
            
        out = torch.cat([out, s], dim=1) # [B, 128, 9, 9] ➔ 安全に合流！
        out = self.dec_conv(out)
        out = self.dec(out)

        # 3. 出力層 デコーダーから出た 9x9 特徴マップを 36x36に拡大
        out_upscaled = F.interpolate(out, scale_factor=self.sf, mode='nearest')
        res_detail = self.tail(out_upscaled) # ➔ [B, 3, 36, 36]

        target_h = x.shape[2] * self.sf  # 4倍の縦サイズを計算
        target_w = x.shape[3] * self.sf  # 4倍の横サイズを計算

        res_upscaled = F.interpolate(
            res_detail, 
            size=(target_h, target_w), 
            mode='bilinear', 
            align_corners=False
        )

        # 生の低解像画像 x を4倍のサイズにアジャスト
        base_upscaled = F.interpolate(
            x, 
            size=(target_h, target_w), 
            mode='bilinear', 
            align_corners=False
        )
        # 144x144 同士の完璧な足し算をして返却！
        return base_upscaled + res_upscaled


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
class RealSRCleanPatchDataset(Dataset):
    def __init__(self, clean_patch_dir, sf=2, lq_patchsize=64):
        self.sf = sf
        self.lq_patchsize = lq_patchsize
        self.gt_size = lq_patchsize * sf # 128
        
        self.patch_paths = []
        valid_extensions = ('.png', '.jpg', '.jpeg')
        
        # サブフォルダ内から256パッチのフルパスをすべて自動回収
        for root, _, files in os.walk(clean_patch_dir):
            for file in files:
                if file.lower().endswith(valid_extensions):
                    self.patch_paths.append(os.path.join(root, file))
                    
        self.patch_paths.sort()
        print(f"📦 [Dataset] {len(self.patch_paths)} 枚の綺麗な256パッチを認識しました。学習時にオンザフライでBSRGAN+劣化を適用します。")

    def __len__(self):
        return len(self.patch_paths)

    def __getitem__(self, index):
        # 1. 256x256の超軽量な綺麗なパッチをディスクから一瞬でロード
        img_clean = cv2.imread(self.patch_paths[index], cv2.IMREAD_COLOR)
        img_clean = img_clean.astype(np.float32) / 255.0

        # 2. 256画像に対して、BSRGAN+ の強力な劣化を「リアルタイム」に実行！
        # 2周目、3周目の周回（エポック）時にも、毎回完全に違うノイズ・ボケが施されます
        lq, hq = blindsr.degradation_bsrgan_32(
            img_clean,
            sf=self.sf,
            lq_patchsize=self.lq_patchsize,
            isp_model=None
        )

        # 3. 幾何学的データオーグメンテーション（反転・回転）
        if random.random() > 0.5:
            lq, hq = np.ascontiguousarray(lq[:, ::-1, :]), np.ascontiguousarray(hq[:, ::-1, :])
        if random.random() > 0.5:
            lq, hq = np.ascontiguousarray(lq[::-1, :, :]), np.ascontiguousarray(hq[::-1, :, :])
        rot_k = random.randint(0, 3)
        if rot_k > 0:
            lq, hq = np.ascontiguousarray(np.rot90(lq, rot_k)), np.ascontiguousarray(np.rot90(hq, rot_k))

        # 4. [H, W, C] ➔ [C, H, W] へ軸の順番を入れ替え、かつRGB化して Tensor で出力
        lq = cv2.cvtColor(lq, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)
        hq = cv2.cvtColor(hq, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)
        
        return torch.from_numpy(np.ascontiguousarray(lq)), torch.from_numpy(np.ascontiguousarray(hq))

# =====================================================================
# 🔍 6. 128px版・倍率自動可変型 検証関数 (Kodak24生フォルダ直接読み込み対応)
# =====================================================================
import cv2
import numpy as np
import torch
import torch.nn.functional as F

def validate_model(model, img_paths, upscale_factor=2, device=torch.device('cuda')):
    model.eval()
    psnr_list = []

    with torch.no_grad():
        for path in img_paths:
            img_gt_orig = cv2.imread(path, cv2.IMREAD_COLOR)
            if img_gt_orig is None: 
                continue

            # 1. 📏 オリジナルのサイズ取得（パディング前の純粋な正解サイズ）
            h_orig, w_orig, _ = img_gt_orig.shape
            h_orig = h_orig - (h_orig % upscale_factor)
            w_orig = w_orig - (w_orig % upscale_factor)
            img_gt_orig = img_gt_orig[:h_orig, :w_orig, :]
            
            # BGR ➔ RGB変換 ＆ [0.0 〜 1.0] 化
            img_gt_rgb = cv2.cvtColor(img_gt_orig, cv2.COLOR_BGR2RGB)
            img_gt_input = img_gt_rgb.astype(np.float32) / 255.0

            # 2. 📉 【スマートなRealSR用・固定劣化ロジック】
            # ① 固定の軽いガウシアンぼかし
            img_blurred = cv2.GaussianBlur(img_gt_input, (7, 7), 1.5)
            
            # ② Bicubic縮小（ここで一旦、オリジナルに準じた生のLQ画像を作成）
            img_lq_raw = cv2.resize(
                img_blurred, 
                (w_orig // upscale_factor, h_orig // upscale_factor), 
                interpolation=cv2.INTER_CUBIC
            )

            # ③ 固定JPEG圧縮（品質75で焼き付け）
            encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), 75]
            _, img_encoded = cv2.imencode('.jpg', (img_lq_raw * 255.0).astype(np.uint8), encode_param)
            img_lq_raw = cv2.imdecode(img_encoded, cv2.IMREAD_COLOR).astype(np.float32) / 255.0
            img_lq_raw = cv2.cvtColor(img_lq_raw, cv2.COLOR_BGR2RGB)

            # 3. 🎯 【このモデルの最重要コア：LQ段階での完璧なパディング】
            # あなたのモデルは入力LQが「4の倍数」であれば、内部のUnshuffleとDown/Upが完璧にシンクロします
            h_lq_raw, w_lq_raw, _ = img_lq_raw.shape
            h_pad = (8 - h_lq_raw % 8) % 8
            w_pad = (8 - w_lq_raw % 8) % 8

            if h_pad != 0 or w_pad != 0:
                img_lq_ready = cv2.copyMakeBorder(img_lq_raw, 0, h_pad, 0, w_pad, cv2.BORDER_REFLECT)
            else:
                img_lq_ready = img_lq_raw.copy()

            # 4. 🔀 形状入れ替え（HWC ➔ CHW）を行ってテンソル化
            img_lq_tensor = torch.from_numpy(np.ascontiguousarray(img_lq_ready)).permute(2, 0, 1).float()
            img_lq_tensor = img_lq_tensor.unsqueeze(0).to(device)

            # 🚀 モデル推論（4の倍数化された鉄壁のLQを投入！）
            # これにより、モデルの出力は1ピクセルのバグもなく「img_lq_ready のジャスト2倍」で返ってきます！
            output_tensor = model(img_lq_tensor)
            output_tensor = output_tensor.clamp(0.0, 1.0)
            
            # 5. ✂️ 【数学的に正しい正確なスライスカット（リサイズ排除）】
            # モデルから出た画像（パディング込みの2倍サイズ）から、後ろの余白分を綺麗に削ぎ落とします
            # パディングした分（h_pad）が、超解像によって2倍（upscale_factor）になって出力されているため、その分をカット
            h_cut = h_pad * upscale_factor
            w_cut = w_pad * upscale_factor

            # テンソル側から「余白を削ぎ落とした、純粋な拡大画像」をスライス抽出
            # これにより、サイズは自動的かつ完璧に（h_lq_raw * 2）＝ オリジナル正解画像の解像度と一致します！
            h_sr_pad, w_sr_pad = output_tensor.shape[2], output_tensor.shape[3]
            sr_final_tensor = output_tensor[:, :, 0 : h_sr_pad - h_cut, 0 : w_sr_pad - w_cut]

            # PSNR計算用にNumPy（BGR）へ変換
            output_np = sr_final_tensor.squeeze(0).cpu().permute(1, 2, 0).numpy()
            img_sr_final_bgr = (output_np * 255.0).round().astype(np.uint8)
            img_sr_final_bgr = cv2.cvtColor(img_sr_final_bgr, cv2.COLOR_RGB2BGR)
            
            # 正解画像は、パディング前のピュアなオリジナル画像をそのまま指定
            img_gt_final_bgr = img_gt_orig

            # 厳密なY-PSNR計算 (これでサイズは完全に一致し、リサイズによる画質劣化も一切ありません)
            psnr = util.calculate_y_channel_psnr(img_sr_final_bgr, img_gt_final_bgr, border=4)
            psnr_list.append(psnr)

    model.train()
    mean_psnr = np.mean(psnr_list) if psnr_list else 0.0

    return mean_psnr


"""
# --------------------------------------------
# CustomMultiStepLR
# --------------------------------------------
"""
import bisect
from torch.optim.lr_scheduler import _LRScheduler

class CustomMultiStepLR(_LRScheduler):
    """
    🌟 【PyTorch公式の IndexError バグを消滅させる、カスタムスケジューラー】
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

import matplotlib.pyplot as plt
import torch

# ==========================================
# 🏃 1. 訓練メインパイプライン（関数化）
# ==========================================
def main():
    """
    KAIR方式（イテレーション管理）
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    is_resume = False             # 途中から再開する場合は True にする

    upscale_factor = 4

    real_batch_size = 16           # VRAM制限に合わせた物理サイズ
    virtual_batch_size = 32       # BatchNorm2dが最高に安定する理想のバッチサイズ
    accumulation_steps = virtual_batch_size // real_batch_size

    updates_per_epoch = 100    # 1エポックあたりの重み更新回数を「100回」に固定
    epochs = 1000              # 総アップデート数 100,000回 (100回 × 1000エポック)
    total_updates = epochs * updates_per_epoch
    warmup_iters = 50 * updates_per_epoch       # 5,000回 (50エポック分)

    base_lr = 3e-4

    lambda_L1 = 1.0
    lambda_ssim = .02

    checkpoint_dir = "checkpoints"
    os.makedirs(checkpoint_dir, exist_ok=True)

    checkpoint_path = os.path.join(checkpoint_dir, "naflk_unet_realSR_2x_df2k36_latest.pth")
    best_model_path = os.path.join(checkpoint_dir, "naflk_unet_realSR_2x_df2k36_best.pth")

    # DataLoaderの構築
    dataset = RealSRCleanPatchDataset(clean_patch_dir="C:/DF2K_clean_patches_256_d16_f8", sf=4, lq_patchsize=36)
    sampler = WindowsSafeInfiniteRandomSampler(dataset)
    train_loader = DataLoader(
        dataset=dataset, batch_size=real_batch_size, sampler=sampler,
        num_workers=2, worker_init_fn=worker_init_fn, pin_memory=True, drop_last=True
    )
    data_iter = iter(train_loader)
    val_img_paths = sorted(glob.glob(os.path.join('E:/datasets/Set5', '*.png')))

    model = FFD_NAF_U_Net_SR_X4().to(device)
    #model_load_path = os.path.join(checkpoint_dir, "naflk_sr_div2k_final.pth")
    #if os.path.exists(model_load_path):
    #    print(f"📦 先ほど完走したフェーズ1の最終重みをロードしました: {model_load_path}")
    #    model.load_state_dict(torch.load(model_load_path, map_location=device))
    #else:
    #    raise FileNotFoundError(f"❌ 転移学習元の重みファイルが見つかりません: {model_load_path}")
    #print(f"🔄 【フェーズ2】DF2K (x{upscale_factor}超解像) 転移学習を開始します。")

    criterion_L1 = CharbonnierLoss(eps=1e-6).to(device)
    criterion_ssim = PyTorchSSIMLoss(window_size=7).to(device)
    
    # 🌟 【新設計】MultiStepLR 用のマイルストーン（アップデート回数基準）の作成
    # 80,000アップデートに対して、[6万歩, 8万歩] で落とします。
    milestones_iters = [
        int(total_updates * 0.75),  # 60%  (60,000) ➔ （暗記ピーク）一気に 1/10（3e-5）へ急降下させ、過学習の壁を粉砕！
        int(total_updates * 0.90)   # 80%  (80,000) ➔ さらに 1/10（3e-6）の超精密デバッグモードへ急降下
    ]

    # ベースとなるオプティマイザ（AdamW）
    optimizer = optim.AdamW(model.parameters(), lr=base_lr, weight_decay=1e-4)

    # ウォームアップ（400回更新かけて直線的に 3e-5 から 3e-4 まで優しく立ち上げる）
    scheduler_wu = lr_scheduler.LinearLR(optimizer, start_factor=0.1, total_iters=warmup_iters)
    # 48000 - 400 = 47600歩 / 64000 - 400 = 63600歩 ...
    scheduler_main = CustomMultiStepLR(
        optimizer, 
        milestones=[m_iter - warmup_iters for m_iter in milestones_iters], 
        gamma=0.1
    )
    # 合体（切り替えポイントを、確実に『5000イテレーション目』にロック！）
    scheduler = lr_scheduler.SequentialLR(
        optimizer, 
        schedulers=[scheduler_wu, scheduler_main], 
        milestones=[warmup_iters]
    )

    start_epoch = 1
    best_psnr = 0.0
    is_ssim_phase = False

    if is_resume:
       # パターン1: 続きからの再開（モデル、オプティマイザ、スケジューラを最後に全ロード）
       resume_path = os.path.join(checkpoint_dir, 'naflk_sr_df2k_e200.pth')
       if os.path.exists(resume_path):
           print(f"🔄 中断データ(Resume)を検出しました。復元を開始します: {resume_path}")
           checkpoint = torch.load(resume_path, map_location=device)
           model.load_state_dict(checkpoint['model_state_dict'])
           optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
           scheduler.load_state_dict(checkpoint['scheduler_state_dict'])  # 👈 ここで一度古い state_dict がロードされますが...
           start_epoch = checkpoint['epoch'] + 1
           best_psnr = checkpoint['best_psnr']

           print(f"   ➔ 🛠️ 復元成功: Epoch {checkpoint['epoch']} の状態から学習を再開します。 (Best: {best_psnr:.4f})")
       else:
           raise FileNotFoundError(f"❌ 再開用ファイル(resume_path)が見つかりません: {resume_path}")

    # 視覚化ツールの初期化
    writer = SummaryWriter('runs/df2k36')
    global_update_count = (start_epoch - 1) * updates_per_epoch

    # 訓練ループ本体
    for epoch in range(start_epoch, epochs + 1):  # 🌟 epochsまで回すため +1
        model.train()
        
        # 🌟 このエポック（100回更新分）の平均を出すための積算カウンター
        running_loss = 0.0
        running_ssim_sum = 0.0
        running_ssim_last = 0.0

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

            #if global_update_count >= milestones_iters[0]:
            if global_update_count >= warmup_iters:
                if not is_ssim_phase:
                    print(f"\n🚀 [⚡SSIM有効化] {global_update_count}itに到達。ここからSSIM Lossを投入しまします！")
                is_ssim_phase = True
            else:
                is_ssim_phase = False
            loss_L1 = criterion_L1(output, img_gt)

            if is_ssim_phase:
                loss_SSIM = criterion_ssim(output, img_gt)
            else:
                loss_SSIM = torch.tensor(0.0, device=device)

            total_loss = (lambda_L1 * loss_L1) + (lambda_ssim * loss_SSIM)

            (total_loss / accumulation_steps).backward()

            running_loss += loss_L1.item()
            running_ssim_sum += loss_SSIM.item()
            running_ssim_last = loss_SSIM.item()  # 直近の値を保持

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
                    "Loss": f"{loss_L1.item():.4f}",
                    "SSIM": f"{running_ssim_last:.5f}"
                })

        # barを閉じる
        pbar.close()

        # ==========================================
        # 📢 3. 1エポック（100回更新＝データ400回ロード）終了ごとの定期処理
        # ==========================================
        # 100回更新に要した全データロード回数（400回分）で割って完璧な平均値を出す
        actual_data_steps = updates_per_epoch * accumulation_steps  # 400
        avg_loss = running_loss / actual_data_steps
        avg_ssim = running_ssim_sum / actual_data_steps

        # TensorBoardへエポック平均をプロット
        writer.add_scalar('Loss/Train_L1_Epoch', avg_loss, epoch)
        writer.add_scalar('Loss/Train_SSIM_Epoch', avg_ssim, epoch)

        current_total_updates = epoch * updates_per_epoch

        # 🌟 4000の倍数、または最終エポック（epoch=999）の終了時にカチッと同期！
        if current_total_updates % 1000 == 0 or epoch == epochs:
            print(f"\n🔮 [定期精密検査] 総 {current_total_updates:,} アップデート到達。Set5検証を開始します...")
            
            # シードロック安全ガード付きの検証関数を呼び出し
            val_psnr = validate_model(model, val_img_paths, upscale_factor, device)
            writer.add_scalar('Val/PSNR_Iter', val_psnr, current_total_updates)
            print(f"Validation - PSNR: {val_psnr:.2f} dB")
            # print(f"📊 [検証結果] Val PSNR: {val_psnr:.3f}dB (ベスト記録: {best_psnr:.3f}dB)")

            # ベストスコアの更新・最高重みの保存判定
            if val_psnr > best_psnr and current_total_updates >= 40000:
                best_psnr = val_psnr
                torch.save(model.state_dict(), best_model_path)
                print(f"🌟 最高知覚画質更新！ベストモデルをドライブへ保存しました (Best PSNR: {best_psnr:.4f})")
        else:
            # 4000の倍数以外の中間エポック（39周分）は重い処理をスキップ！
            val_psnr = best_psnr

        # 毎エポック終了時の美しいコンソール進捗ログ（表示は人間直感の「1〜1000」で表示）
        curr_lr = optimizer.param_groups[0]['lr']
        print(f"✅ Epoch [{epoch}/{epochs}] (総更新: {current_total_updates:,}歩) | LR: {curr_lr:.7f} | Loss: {avg_loss:.6f} | SSIM: {avg_ssim:.6f}")

        # 中断・再開用のチェックポイントを50エポック毎に保存（熱暴走・切断対策）
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'best_psnr': best_psnr
        }, checkpoint_path)

    # 最終モデルの保存
    final_path = os.path.join(checkpoint_dir, f"naflk_sr_df2k36_final.pth")
    torch.save(model.state_dict(), final_path)
    print(f"✨ フェーズ完了！ 最終モデル保存先: {final_path}")

if __name__ == '__main__':
    main()