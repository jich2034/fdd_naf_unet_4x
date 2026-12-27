# Degradation pipeline utilities in this file are adapted from KAIR
# (https://github.com/cszn/KAIR), Copyright (c) 2019 Kai Zhang,
# licensed under the MIT License. See THIRD_PARTY_NOTICES.md for details.
# Modifications: customized LQ degradation settings for 2x/4x super-resolution.

import numpy as np
import cv2
import torch

from utils import utils_image as util

import random
import scipy
import scipy.stats as ss
from scipy import ndimage
from scipy.interpolate import RegularGridInterpolator

# NumPyの新しい乱数ジェネレータ（前述の定義を引き継ぎ）
rng = np.random.default_rng()
# 既存の外部依存ライブラリ（環境に合わせてインポートしてください）
from scipy.linalg import orth 
# import util 

# NumPyの新しい乱数ジェネレータを初期化
rng = np.random.default_rng()


"""
# --------------------------------------------
# Super-Resolution
# --------------------------------------------
#
# Kai Zhang (cskaizhang@gmail.com)
# https://github.com/cszn
# From 2019/03--2021/08
# --------------------------------------------
"""

def modcrop_np(img, sf):
    '''
    引数:
        img: NumPy配列の画像、サイズは WxH または WxHxC
        sf : スケール因子（リサイズ倍率）

    戻り値:
        sfで割り切れるサイズにトリミング（クロップ）された画像
    '''
    w, h = img.shape[:2]
    im = np.copy(img)
    return im[:w - w % sf, :h - h % sf, ...]


def analytic_kernel(k):
    # X2（2倍リサイズ用）カーネルから、X4（4倍リサイズ用）カーネルを計算する（証明は論文の付録を参照）
    k_size = k.shape[0]
    
    # 拡大後の大きなカーネルサイズを計算
    big_k = np.zeros((3 * k_size - 2, 3 * k_size - 2))
    
    # 小さなカーネルをループで回し、大きなカーネルを埋めていく
    for r in range(k_size):
        for c in range(k_size):
            big_k[2 * r:2 * r + k_size, 2 * c:2 * c + k_size] += k[r, c] * k
            
    # 超解像（SR）の実行時間を短縮し、非常に小さな値を無視するために、大きなカーネルの端をクロップ（切り抜き）する
    crop = k_size // 2
    cropped_big_k = big_k[crop:-crop, crop:-crop]
    
    # 合計が1になるように正規化
    return cropped_big_k / cropped_big_k.sum()


def anisotropic_Gaussian(ksize=15, theta=np.pi, l1=6, l2=6):
    """ 異方性（非対称）ガウシアンカーネルを生成する
    引数:
        ksize : 例: 15, カーネルのサイズ
        theta : [0, pi], 回転角の範囲
        l1    : [0.1, 50], 固有値のスケール（長軸方向の広がり）
        l2    : [0.1, l1], 固有値のスケール（短軸方向の広がり）
        ※もし l1 = l2 の場合は、等方性（真円の対称な）ガウシアンカーネルになります。

    戻り値:
        k     : 生成されたガウシアンカーネル
    """

    # 回転行列を用いて方向ベクトルを計算
    v = np.dot(np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]]), np.array([1., 0.]))
    V = np.array([[v[0], v[1]], [v[1], -v[0]]])
    D = np.array([[l1, 0], [0, l2]])
    
    # 共分散行列（Sigma）を固有値分解の逆演算で計算
    Sigma = np.dot(np.dot(V, D), np.linalg.inv(V))
    k = gm_blur_kernel(mean=[0, 0], cov=Sigma, size=ksize)

    return k

def gm_blur_kernel(mean, cov, size=15):
    # カーネルの中心座標を計算
    center = size / 2.0 + 0.5
    k = np.zeros([size, size])
    
    # カーネルの各ピクセルにおける多変量正規分布の確率密度（pdf）を計算
    for y in range(size):
        for x in range(size):
            cy = y - center + 1
            cx = x - center + 1
            k[y, x] = ss.multivariate_normal.pdf([cx, cy], mean=mean, cov=cov)

    # 合計が1になるように正規化
    k = k / np.sum(k)
    return k


def shift_pixel(x, sf, upper_left=True):
    """ 異なるスケール因子（倍率）を持つ超解像向けにピクセルをシフト（移動）する
    引数:
        x: WxHxC または WxH 形式の画像
        sf: スケール因子（倍率）
        upper_left: シフト（移動）する方向
    """
    h, w = x.shape[:2]
    shift = (sf - 1) * 0.5
    xv, yv = np.arange(0, w, 1.0), np.arange(0, h, 1.0)
    
    if upper_left:
        x1 = np.clip(xv + shift, 0, w - 1)
        y1 = np.clip(yv + shift, 0, h - 1)
    else:
        x1 = np.clip(xv - shift, 0, w - 1)
        y1 = np.clip(yv - shift, 0, h - 1)

    # 修正: interp2dの代わりとして、新しいSciPyでも動くRegularGridInterpolatorを使用
    X1, Y1 = np.meshgrid(x1, y1)
    pts = np.vstack([Y1.ravel(), X1.ravel()]).T

    if x.ndim == 2:
        interp = RegularGridInterpolator((yv, xv), x, bounds_error=False, fill_value=None)
        x = interp(pts).reshape(h, w)
    elif x.ndim == 3:
        for i in range(x.shape[-1]):
            interp = RegularGridInterpolator((yv, xv), x[:, :, i], bounds_error=False, fill_value=None)
            x[:, :, i] = interp(pts).reshape(h, w)

    return x


def blur(x, k):
    '''
    画像に畳み込み（ぼかし処理）を適用する
    引数:
        x: 入力画像、サイズは [バッチ数(N), チャンネル数(C), 高さ(H), 幅(W)]
        k: ぼかしカーネル、サイズは [バッチ数(N), 1, カーネル高(h), カーネル幅(w)]
    '''
    n, c = x.shape[:2]
    p1, p2 = (k.shape[-2] - 1) // 2, (k.shape[-1] - 1) // 2
    
    # 画像の端のピクセルを複製してパディング（境界のアーティファクト防止）
    x = torch.nn.functional.pad(x, pad=(p1, p2, p1, p2), mode='replicate')
    
    # チャンネル数に合わせてカーネルを複製し、2次元畳み込み（conv2d）ができる形状に変形
    k = k.repeat(1, c, 1, 1)
    k = k.view(-1, 1, k.shape[2], k.shape[3])
    x = x.view(1, -1, x.shape[2], x.shape[3])
    
    # グループ畳み込みを用いて、各画像・各チャンネルごとに独立してカーネルを適用
    x = torch.nn.functional.conv2d(x, k, bias=None, stride=1, padding=0, groups=n * c)
    x = x.view(n, c, x.shape[2], x.shape[3])

    return x


def gen_kernel(k_size=np.array([15, 15]), scale_factor=np.array([4, 4]), min_var=0.6, max_var=10., noise_level=0):
    """"
    ランダムなガウシアンぼかしカーネルを生成する関数
    # 補足: https://github.com/assafshocher/BlindSR_dataset_generator の修正版
    # 作者: Kai Zhang
    # min_var = 0.175 * sf  # ガウシアンカーネルの分散（ボケの強さ）はmin_varとmax_varの間からサンプリングされます
    # max_var = 2.5 * sf
    """
    # 共分散（COV）マトリクス用のランダムな固有値（lambda_1, lambda_2）と回転角（theta）を設定
    lambda_1 = min_var + np.random.rand() * (max_var - min_var)
    lambda_2 = min_var + np.random.rand() * (max_var - min_var)
    theta = np.random.rand() * np.pi  # ランダムな回転角
    noise = -noise_level + np.random.rand(*k_size) * noise_level * 2

    # 固有値と回転角を使用して共分散マトリクス（SIGMA）を構築
    LAMBDA = np.diag([lambda_1, lambda_2])
    Q = np.array([[np.cos(theta), -np.sin(theta)],
                  [np.sin(theta), np.cos(theta)]])
    SIGMA = Q @ LAMBDA @ Q.T
    INV_SIGMA = np.linalg.inv(SIGMA)[None, None, :, :]

    # 中心位置（期待値）を設定（縮小画像と揃うようにカーネルの重心をシフトさせる）
    MU = k_size // 2 - 0.5 * (scale_factor - 1)
    MU = MU[None, None, :, None]

    # ガウシアン計算用のメッシュグリッド（座標の網の目）を作成
    [X, Y] = np.meshgrid(range(k_size[0]), range(k_size[1]))
    Z = np.stack([X, Y], 2)[:, :, :, None]

    # カーネルの全ピクセルに対してガウス分布の値を計算し、ノイズを乗せる
    ZZ = Z - MU
    ZZ_t = ZZ.transpose(0, 1, 3, 2)
    raw_kernel = np.exp(-0.5 * np.squeeze(ZZ_t @ INV_SIGMA @ ZZ)) * (1 + noise)

    # カーネルを中央に配置するためにシフト（※元のコードでコメントアウトされているため不使用）
    # raw_kernel_centered = kernel_shift(raw_kernel, scale_factor)

    # カーネル全体の合計値が1になるように正規化して返す
    kernel = raw_kernel / np.sum(raw_kernel)
    return kernel


def fspecial_gaussian(hsize, sigma):
    # ガウシアン（ガウスぼかし）フィルタ用の2次元カーネルを生成する
    hsize = [hsize, hsize]
    siz = [(hsize[0] - 1.0) / 2.0, (hsize[1] - 1.0) / 2.0]
    std = sigma
    
    # カーネルの各ピクセルに対応する座標のグリッド（網の目）を作成
    [x, y] = np.meshgrid(np.arange(-siz[1], siz[1] + 1), np.arange(-siz[0], siz[0] + 1))
    
    # ガウス関数の指数部分（中心からの距離に基づく減衰）を計算
    arg = -(x * x + y * y) / (2 * std * std)
    h = np.exp(arg)
    
    # 浮動小数点の最小限界（マシンの精度限界値）に最高値を掛けた基準未満の、極めて小さな値を0に丸める
    h[h < np.finfo(float).eps * h.max()] = 0
    
    # カーネル全体の合計値を計算
    sumh = h.sum()
    
    # カーネルの要素の合計が1になるように正規化（画像の明るさが変わるのを防ぐため）
    if sumh != 0:
        h = h / sumh
    return h


def fspecial_laplacian(alpha):
    # 輪郭抽出（エッジ検出）に用いられるラプラシアンフィルタのカーネルを生成する
    # アルファ（形状パラメータ）を 0.0 〜 1.0 の範囲にクリップ（制限）する
    alpha = max([0, min([alpha, 1])])
    
    # ラプラシアンマトリクスを構成する各要素の重みを計算
    h1 = alpha / (alpha + 1)
    h2 = (1 - alpha) / (alpha + 1)
    
    # 3x3のラプラシアンフィルタのカーネル形状を設定
    h = [[h1, h2, h1], [h2, -4 / (alpha + 1), h2], [h1, h2, h1]]
    h = np.array(h)
    return h


def fspecial(filter_type, *args, **kwargs):
    '''
    MATLABの「fspecial」関数を模倣したPythonコード。
    '''
    # 指定されたフィルタの種類（文字列）に応じて、対応する生成子関数に引数を振り分ける
    if filter_type == 'gaussian':
        return fspecial_gaussian(*args, **kwargs)
    if filter_type == 'laplacian':
        return fspecial_laplacian(*args, **kwargs)

"""
# --------------------------------------------
# degradation models 劣化モデル
# --------------------------------------------
"""


def bicubic_degradation(x, sf=3):
    '''
    引数:
        x : [高さ x 幅 x チャンネル数] 形式の画像、画素値の範囲は [0, 1]
        sf: 縮小倍率（スケール因子）

    戻り値:
        バイキュービック（Bicubic）補間により縮小された低画質（LR）画像
    '''
    x = util.imresize_np(x, scale=1/sf)
    return x


def srmd_degradation(x, k, sf=3):
    ''' 【ボケ（ブラー）付加 ➔ バイキュービック縮小】を順に適用する劣化処理

    引数:
        x : [高さ x 幅 x チャンネル数] 形式の画像、画素値の範囲は [0, 1]
        k : [カーネル高 x カーネル幅] のボケカーネル、データ型は double (float64)
        sf: 縮小倍率（スケール因子）

    戻り値:
        縮小された低画質（LR）画像
    '''
    x = ndimage.filters.convolve(x, np.expand_dims(k, axis=2), mode='wrap')  # 'nearest' | 'mirror'
    x = bicubic_degradation(x, sf=sf)
    return x


def dpsr_degradation(x, k, sf=3):

    ''' 【バイキュービック縮小 ➔ ボケ（ブラー）付加】を順に適用する劣化処理

    引数:
        x : [高さ x 幅 x チャンネル数] 形式の画像、画素値の範囲は [0, 1]
        k : [カーネル高 x カーネル幅] のボケカーネル、データ型は double (float64)
        sf: 縮小倍率（スケール因子）

    戻り値:
        縮小された低画質（LR）画像
    '''
    x = bicubic_degradation(x, sf=sf)
    x = ndimage.filters.convolve(x, np.expand_dims(k, axis=2), mode='wrap')
    return x


def classical_degradation(x, k, sf=3):
    ''' 【ボケ（ブラー）付加 ➔ 縮小（※一般的には等間隔の間引きダウンサンプリング）】を行う古典的な劣化処理

    引数:
        x : [高さ x 幅 x チャンネル数] 形式の画像、画素値の範囲は [0, 1] または [0, 255]
        k : [カーネル高 x カーネル幅] のボケカーネル、データ型は double (float64)
        sf: 縮小倍率（スケール因子）

    戻り値:
        縮小された低画質（LR）画像
    '''
    x = ndimage.filters.convolve(x, np.expand_dims(k, axis=2), mode='wrap')
    #x = filters.correlate(x, np.expand_dims(np.flip(k), axis=2))
    st = 0
    return x[st::sf, st::sf, ...]


def add_sharpening(img, weight=0.5, radius=50, threshold=10):
    """USM（アンシャープマスク）による鮮鋭化処理。Real-ESRGANのコードを基にしています。
    入力画像: I、 ぼかした画像: B とします。
    
    【アルゴリズムの流れ】
    1. K = I + weight * (I - B)  <- 輪郭を強調した画像を計算
    2. Mask = もし abs(I - B) > threshold なら 1、 それ以外なら 0
       （変化の激しい「輪郭部分」だけを抽出するマスクを作成）
    3. マスク自体をガウスぼかしで滑らかにする（境界線を自然に馴染ませるため）
    4. 出力画像 = マスク * K + (1 - マスク) * I
       （輪郭部分には強調画像を、平坦な部分には元の画像を合成する）

    引数:
        img (NumPy配列): 入力画像。サイズは [高さx幅xチャンネル数(HWC)]、
                        色空間は BGR、データ型は float32、画素値の範囲は。
        weight (float) : 鮮鋭化の強さ。デフォルト値: 1。 （※引数のデフォルト値は0.5になっています）
        radius (float) : ガウスぼかしのカーネルサイズ。デフォルト値: 50。
        threshold (int): 輪郭として認識するための閾値（しきい値）。
    """
    if radius % 2 == 0:
        radius += 1
    blur = cv2.GaussianBlur(img, (radius, radius), 0)
    residual = img - blur
    mask = np.abs(residual) * 255 > threshold
    mask = mask.astype('float32')
    soft_mask = cv2.GaussianBlur(mask, (radius, radius), 0)

    K = img + weight * residual
    K = np.clip(K, 0, 1)
    return soft_mask * K + (1 - soft_mask) * img


def add_blur(img, sf=4):
    wd2 = 4.0 + sf
    wd = 2.0 + 0.2 * sf
    if random.random() < 0.5:
        l1 = wd2 * random.random()
        l2 = wd2 * random.random()
        k = anisotropic_Gaussian(ksize=2 * random.randint(2, 11) + 3, theta=random.random() * np.pi, l1=l1, l2=l2)
    else:
        k = fspecial('gaussian', 2 * random.randint(2, 11) + 3, wd * random.random())
    
    # 修正: ndimage.filters.convolve から ndimage.convolve へ変更
    img = ndimage.convolve(img, np.expand_dims(k, axis=2), mode='mirror')
    return img


def add_resize(img, sf=4):
    rnum = rng.random()  # 推奨: 新しい乱数生成器を使用
    if rnum > 0.8:  # up
        sf1 = random.uniform(1, 2)
    elif rnum < 0.7:  # down
        sf1 = random.uniform(0.5 / sf, 1)
    else:
        sf1 = 1.0
    img = cv2.resize(img, (int(sf1 * img.shape[1]), int(sf1 * img.shape[0])), interpolation=random.choice([1, 2, 3]))
    img = np.clip(img, 0.0, 1.0)
    return img


def add_Gaussian_noise(img, noise_level1=2, noise_level2=25):
    noise_level = random.randint(noise_level1, noise_level2)
    rnum = rng.random()
    if rnum > 0.6:   # add color Gaussian noise
        img += rng.normal(0, noise_level / 255.0, img.shape).astype(np.float32)
    elif rnum < 0.4: # add grayscale Gaussian noise
        img += rng.normal(0, noise_level / 255.0, (*img.shape[:2], 1)).astype(np.float32)
    else:            # add  noise
        L = noise_level2 / 255.
        D = np.diag(rng.random(3))
        U = orth(rng.random((3, 3)))
        conv = np.dot(np.dot(np.transpose(U), D), U)
        img += rng.multivariate_normal([0, 0, 0], np.abs(L**2 * conv), img.shape[:2]).astype(np.float32)
    img = np.clip(img, 0.0, 1.0)
    return img


def add_speckle_noise(img, noise_level1=2, noise_level2=25):
    noise_level = random.randint(noise_level1, noise_level2)
    img = np.clip(img, 0.0, 1.0)
    rnum = random.random()
    if rnum > 0.6:
        img += img * rng.normal(0, noise_level / 255.0, img.shape).astype(np.float32)
    elif rnum < 0.4:
        img += img * rng.normal(0, noise_level / 255.0, (*img.shape[:2], 1)).astype(np.float32)
    else:
        L = noise_level2 / 255.
        D = np.diag(rng.random(3))
        U = orth(rng.random((3, 3)))
        conv = np.dot(np.dot(np.transpose(U), D), U)
        img += img * rng.multivariate_normal([0, 0, 0], np.abs(L**2 * conv), img.shape[:2]).astype(np.float32)
    img = np.clip(img, 0.0, 1.0)
    return img


def add_Poisson_noise(img):
    img = np.clip((img * 255.0).round(), 0, 255) / 255.
    vals = 10**(2 * random.random() + 2.0)  # [2, 4]
    if random.random() < 0.5:
        img = rng.poisson(img * vals).astype(np.float32) / vals
    else:
        img_gray = np.dot(img[..., :3], [0.299, 0.587, 0.114])
        img_gray = np.clip((img_gray * 255.0).round(), 0, 255) / 255.
        noise_gray = rng.poisson(img_gray * vals).astype(np.float32) / vals - img_gray
        img += noise_gray[:, :, np.newaxis]
    img = np.clip(img, 0.0, 1.0)
    return img


def add_JPEG_noise(img):
    quality_factor = random.randint(50, 95)
    img = cv2.cvtColor(util.single2uint(img), cv2.COLOR_RGB2BGR)
    result, encimg = cv2.imencode('.jpg', img, [int(cv2.IMWRITE_JPEG_QUALITY), quality_factor])
    img = cv2.imdecode(encimg, 1)
    img = cv2.cvtColor(util.uint2single(img), cv2.COLOR_BGR2RGB)
    return img


def random_crop(lq, hq, sf=4, lq_patchsize=64):
    h, w = lq.shape[:2]
    rnd_h = random.randint(0, h - lq_patchsize)
    rnd_w = random.randint(0, w - lq_patchsize)
    lq = lq[rnd_h:rnd_h + lq_patchsize, rnd_w:rnd_w + lq_patchsize, :]

    rnd_h_H, rnd_w_H = int(rnd_h * sf), int(rnd_w * sf)
    hq = hq[rnd_h_H:rnd_h_H + lq_patchsize * sf, rnd_w_H:rnd_w_H + lq_patchsize * sf, :]
    return lq, hq


def degradation_bsrgan(img, sf=4, lq_patchsize=72, isp_model=None):
    """
    論文「Designing a Practical Degradation Model for Deep Blind Image Super-Resolution」
    （ディープブラインド画像超解像のための実践的な劣化モデルの設計）に基づく、BSRGANの劣化モデルです。
    ----------
    引数:
        img: 入力画像。サイズは [高さ(H) x 幅(W) x チャンネル数(C)]、画素値の範囲は。
             画像のサイズは (lq_patchsize * sf) x (lq_patchsize * sf) よりも大きい必要があります。
        sf: スケール因子（リサイズ倍率、例: 4倍など）
        isp_model: カメラのISP（画像信号処理）モデル

    戻り値
    -------
    img: 低画質（LQ）パッチ画像
         サイズ: [lq_patchsize x lq_patchsize x チャンネル数(C)]
         画素値の範囲: [0, 1]
         
    hq : 対応する高画質（HQ）パッチ画像
         サイズ: [(lq_patchsize * sf) x (lq_patchsize * sf) x チャンネル数(C)]
         画素値の範囲: [0, 1]
    """
    isp_prob, jpeg_prob, scale2_prob = 0.25, 0.9, 0.25
    sf_ori = sf

    h1, w1 = img.shape[:2]
    img = img.copy()[:h1 - h1 % sf, :w1 - w1 % sf, ...]  # mod crop
    h, w = img.shape[:2]

    if h < lq_patchsize * sf or w < lq_patchsize * sf:
        raise ValueError(f'img size ({h1}X{w1}) is too small!')

    hq = img.copy()

    if sf == 4 and random.random() < scale2_prob:   # downsample1
        if rng.random() < 0.5:  # 推奨: rng.random() へ変更
            img = cv2.resize(img, (int(1/2 * img.shape[1]), int(1/2 * img.shape[0])), interpolation=random.choice([1, 2, 3]))
        else:
            img = util.imresize_np(img, 1/2, True)
        img = np.clip(img, 0.0, 1.0)
        sf = 2

    # 修正: 変数 a, b の未定義エラー（NameError）を防ぐため、ループの前に現在のサイズを記録
    target_w, target_h = img.shape[1], img.shape[0]

    shuffle_order = random.sample(range(7), 7)
    idx1, idx2 = shuffle_order.index(2), shuffle_order.index(3)
    if idx1 > idx2:  # keep downsample3 last
        shuffle_order[idx1], shuffle_order[idx2] = shuffle_order[idx2], shuffle_order[idx1]

    for i in shuffle_order:

        if i == 0:
            img = add_blur(img, sf=sf)

        elif i == 1:
            img = add_blur(img, sf=sf)

        elif i == 2:
            # downsample2
            if random.random() < 0.75:
                sf1 = random.uniform(1, 2 * sf)
                img = cv2.resize(img, (int(1/sf1 * img.shape[1]), int(1/sf1 * img.shape[0])), interpolation=random.choice([1, 2, 3]))
            else:
                k = fspecial('gaussian', 25, random.uniform(0.1, 0.6 * sf))
                k_shifted = shift_pixel(k, sf)
                k_shifted = k_shifted / k_shifted.sum()  # blur with shifted kernel
                
                # 修正: ndimage.filters.convolve から ndimage.convolve へ変更
                img = ndimage.convolve(img, np.expand_dims(k_shifted, axis=2), mode='mirror')
                img = img[0::sf, 0::sf, ...]  # nearest downsampling
            img = np.clip(img, 0.0, 1.0)

        elif i == 3:
            # downsample3
            # 修正: ループ前に取得した target_w, target_h を使用してリサイズ
            img = cv2.resize(img, (int(1/sf * target_w), int(1/sf * target_h)), interpolation=random.choice([1, 2, 3]))
            img = np.clip(img, 0.0, 1.0)

        elif i == 4:
            # add Gaussian noise
            img = add_Gaussian_noise(img, noise_level1=2, noise_level2=25)

        elif i == 5:
            # add JPEG noise
            if random.random() < jpeg_prob:
                img = add_JPEG_noise(img)

        elif i == 6:
            # add processed camera sensor noise
            if random.random() < isp_prob and isp_model is not None:
                with torch.no_grad():
                    img, hq = isp_model.forward(img.copy(), hq)

    # add final JPEG compression noise
    img = add_JPEG_noise(img)

    # random crop
    img, hq = random_crop(img, hq, sf_ori, lq_patchsize)

    return img, hq


def degradation_bsrgan_plus(img, sf=4, shuffle_prob=0.5, use_sharp=False, lq_patchsize=64, isp_model=None):
    """
    BSRGANとReal-ESRGANの劣化モデルを組み合わせることで拡張された、ハイブリッドな劣化モデル（データ拡張）です。
    ----------
    引数:
        img: 入力画像。サイズは [高さ(H) x 幅(W) x チャンネル数(C)]、画素値の範囲は。
             画像のサイズは (lq_patchsize * sf) x (lq_patchsize * sf) よりも大きい必要があります。
        sf: スケール因子（リサイズ倍率、例: 4倍など）
        shuffle_prob: 劣化処理の適用順序をランダムにシャッフルする確率
        use_sharp: 画像に対して鮮鋭化（シャープネス処理）を適用するかどうか

    戻り値
    -------
    img: 低画質（LQ）パッチ画像
         サイズ: [lq_patchsize x lq_patchsize x チャンネル数(C)]
         画素値の範囲: [0, 1]
         
    hq : 対応する高画質（HQ）パッチ画像
         サイズ: [(lq_patchsize * sf) x (lq_patchsize * sf) x チャンネル数(C)]
         画素値の範囲: [0, 1]
    """

    # 1. 画像の事前処理（倍率で割り切れるサイズへのトリミング）
    h1, w1 = img.shape[:2]
    img = img.copy()[:h1 - h1 % sf, :w1 - w1 % sf, ...]
    if img.shape[0] < lq_patchsize*sf or img.shape[1] < lq_patchsize*sf:
        raise ValueError(f'img size ({h1}X{w1}) is too small!')
    
    if use_sharp:
        img = add_sharpening(img)
    hq = img.copy()

    # 2. 劣化処理の適用順序（シャッフル）の決定
    if random.random() < shuffle_prob:
        shuffle_order = random.sample(range(13), 13)
    else:
        shuffle_order = list(range(13))
        # ノイズとJPEG処理部分をローカルシャッフル
        shuffle_order[2:6] = random.sample(shuffle_order[2:6], len(range(2, 6)))
        shuffle_order[9:13] = random.sample(shuffle_order[9:13], len(range(9, 13)))

    # 3. 劣化処理のループ実行（ブラー、ノイズ、ISP、JPEG、リサイズなど）
    poisson_prob, speckle_prob, isp_prob = 0.1, 0.1, 0.1
    for i in shuffle_order:
        if i == 0:
            img = add_blur(img, sf=sf)
        elif i == 1:
            img = add_resize(img, sf=sf)
        elif i == 2:
            img = add_Gaussian_noise(img, noise_level1=2, noise_level2=25)
        elif i == 3:
            if random.random() < poisson_prob:
                img = add_Poisson_noise(img)
        elif i == 4:
            if random.random() < speckle_prob:
                img = add_speckle_noise(img)
        elif i == 5:
            if random.random() < isp_prob and isp_model is not None:
                with torch.no_grad():
                    img, hq = isp_model.forward(img.copy(), hq)
        elif i == 6:
            img = add_JPEG_noise(img)
        elif i == 7:
            img = add_blur(img, sf=sf)
        elif i == 8:
            img = add_resize(img, sf=sf)
        elif i == 9:
            img = add_Gaussian_noise(img, noise_level1=2, noise_level2=25)
        elif i == 10:
            if random.random() < poisson_prob:
                img = add_Poisson_noise(img)
        elif i == 11:
            if random.random() < speckle_prob:
                img = add_speckle_noise(img)
        elif i == 12:
            if random.random() < isp_prob and isp_model is not None:
                with torch.no_grad():
                    img, hq = isp_model.forward(img.copy(), hq)
        else:
            print('check the shuffle!')

    # 4. 最終的なリサイズとJPEGノイズ付加
    img = cv2.resize(img, (int(1/sf*hq.shape[1]), int(1/sf*hq.shape[0])), interpolation=random.choice([1, 2, 3]))
    img = add_JPEG_noise(img)

    # 5. ランダムクロップ
    img, hq = random_crop(img, hq, sf, lq_patchsize)

    return img, hq


def add_blur_32(img, sf=4):
    """
    32x32や64x64など、入力された低画質（LQ）画像のサイズに合わせて
    ボケのカーネルサイズと分散（wd）を自動調整する関数
    """
    # 現在の画像サイズ（高さ）を取得（32 または 64 など）
    current_size = img.shape[0]
    
    # スケールダウン比率の自動計算
    # 32pxの時は0.25倍、64pxの時は0.5倍のように、解像度に合わせてマイルドにする倍率を動的に変えます
    shrink_ratio = current_size / 128.0 
    
    wd2 = (4.0 + sf) * shrink_ratio
    wd = (2.0 + 0.2 * sf) * shrink_ratio
    
    if random.random() < 0.5:
        l1 = wd2 * random.random()
        l2 = wd2 * random.random()
        # 画像が64pxなら最大13(2*5+3)、32pxなら最大9(2*3+3)マスのカーネルに自動制限
        max_randint = 5 if current_size >= 64 else 3
        ksize = 2 * random.randint(1, max_randint) + 3 
        k = anisotropic_Gaussian(ksize=ksize, theta=random.random() * np.pi, l1=l1, l2=l2)
    else:
        max_randint = 5 if current_size >= 64 else 3
        ksize = 2 * random.randint(1, max_randint) + 3
        k = fspecial('gaussian', ksize, wd * random.random())
        
    img = ndimage.convolve(img, np.expand_dims(k, axis=2), mode='mirror')
    return img


def add_Gaussian_noise_32(img):
    """
    32x32や64x64など、低画質（LQ）画像の解像度に合わせて
    画像が崩壊しない適切な最大ノイズ量を自動調整して付加する関数
    """
    current_size = img.shape[0]
    
    # 🌟 解像度に応じて最大ノイズレベル（noise_level2）を動的に切り替える
    # 64pxなら15、32pxなら12
    max_noise = 15 if current_size >= 64 else 12
    noise_level = random.randint(2, max_noise)
    
    rnum = np.random.rand()
    if rnum > 0.6:   # カラーガウスノイズ
        img += np.random.normal(0, noise_level / 255.0, img.shape).astype(np.float32)
    elif rnum < 0.4: # グレースケールガウスノイズ
        img += np.random.normal(0, noise_level / 255.0, (*img.shape[:2], 1)).astype(np.float32)
    else:            # 相関ノイズ
        L = noise_level / 255.0
        D = np.diag(np.random.rand(3))
        U = scipy.linalg.orth(np.random.rand(3, 3))
        conv = np.dot(np.dot(np.transpose(U), D), U)
        img += np.random.multivariate_normal([0, 0, 0], np.abs(L**2 * conv), img.shape[:2]).astype(np.float32)
        
    img = np.clip(img, 0.0, 1.0)
    return img


def degradation_bsrgan_32(img, sf=4, lq_patchsize=72, isp_model=None):
    """
    論文「Designing a Practical Degradation Model for Deep Blind Image Super-Resolution」
    （ディープブラインド画像超解像のための実践的な劣化モデルの設計）に基づく、BSRGANの劣化モデルです。
    ----------
    引数:
        img: 入力画像。サイズは [高さ(H) x 幅(W) x チャンネル数(C)]、画素値の範囲は。
             画像のサイズは (lq_patchsize * sf) x (lq_patchsize * sf) よりも大きい必要があります。
        sf: スケール因子（リサイズ倍率、例: 4倍など）
        isp_model: カメラのISP（画像信号処理）モデル

    戻り値
    -------
    img: 低画質（LQ）パッチ画像
         サイズ: [lq_patchsize x lq_patchsize x チャンネル数(C)]
         画素値の範囲: [0, 1]
         
    hq : 対応する高画質（HQ）パッチ画像
         サイズ: [(lq_patchsize * sf) x (lq_patchsize * sf) x チャンネル数(C)]
         画素値の範囲: [0, 1]
    """
    isp_prob, jpeg_prob, scale2_prob = 0.25, 0.9, 0.25
    sf_ori = sf

    h1, w1 = img.shape[:2]
    img = img.copy()[:h1 - h1 % sf, :w1 - w1 % sf, ...]  # mod crop
    h, w = img.shape[:2]

    if h < lq_patchsize * sf or w < lq_patchsize * sf:
        raise ValueError(f'img size ({h1}X{w1}) is too small!')

    hq = img.copy()

    if sf == 4 and random.random() < scale2_prob:   # downsample1
        if rng.random() < 0.5:  # 推奨: rng.random() へ変更
            img = cv2.resize(img, (int(1/2 * img.shape[1]), int(1/2 * img.shape[0])), interpolation=random.choice([1, 2, 3]))
        else:
            img = util.imresize_np(img, 1/2, True)
        img = np.clip(img, 0.0, 1.0)
        sf = 2

    # 修正: 変数 a, b の未定義エラー（NameError）を防ぐため、ループの前に現在のサイズを記録
    target_w, target_h = img.shape[1], img.shape[0]

    shuffle_order = random.sample(range(7), 7)
    idx1, idx2 = shuffle_order.index(2), shuffle_order.index(3)
    if idx1 > idx2:  # keep downsample3 last
        shuffle_order[idx1], shuffle_order[idx2] = shuffle_order[idx2], shuffle_order[idx1]

    for i in shuffle_order:

        if i == 0:
            img = add_blur_32(img, sf=sf)

        elif i == 1:
            img = add_blur_32(img, sf=sf)

        elif i == 2:
            # downsample2
            if random.random() < 0.75:
                sf1 = random.uniform(1, 2 * sf)
                img = cv2.resize(img, (int(1/sf1 * img.shape[1]), int(1/sf1 * img.shape[0])), interpolation=random.choice([1, 2, 3]))
            else:
                k = fspecial('gaussian', 25, random.uniform(0.1, 0.6 * sf))
                k_shifted = shift_pixel(k, sf)
                k_shifted = k_shifted / k_shifted.sum()  # blur with shifted kernel
                
                # 修正: ndimage.filters.convolve から ndimage.convolve へ変更
                img = ndimage.convolve(img, np.expand_dims(k_shifted, axis=2), mode='mirror')
                img = img[0::sf, 0::sf, ...]  # nearest downsampling
            img = np.clip(img, 0.0, 1.0)

        elif i == 3:
            # downsample3
            # 修正: ループ前に取得した target_w, target_h を使用してリサイズ
            img = cv2.resize(img, (int(1/sf * target_w), int(1/sf * target_h)), interpolation=random.choice([1, 2, 3]))
            img = np.clip(img, 0.0, 1.0)

        elif i == 4:
            # add Gaussian noise
            img = add_Gaussian_noise_32(img)

        elif i == 5:
            # add JPEG noise
            if random.random() < jpeg_prob:
                img = add_JPEG_noise(img)

        elif i == 6:
            # add processed camera sensor noise
            if random.random() < isp_prob and isp_model is not None:
                with torch.no_grad():
                    img, hq = isp_model.forward(img.copy(), hq)

    # add final JPEG compression noise
    img = add_JPEG_noise(img)

    # random crop
    img, hq = random_crop(img, hq, sf_ori, lq_patchsize)

    return img, hq


def degradation_bsrgan_32b(img_hq, sf=4):
    """
    【プランB（事前パッチ用）】BSRGANシンプルな拡張劣化モデル。
    すでに128x128等に分割されたHQ画像から、安全に32x32等のLQ画像を生成します。
    ----------
    引数:
        img_hq: 入力となる高画質パッチ画像（例: 128x128x3 のNumPy配列、0.0~1.0）
        sf: スケール因子（リサイズ倍率、例: 4倍）

    戻り値:
        img: 劣化された低画質（LQ）パッチ画像（32x32x3）
        hq : 元の高画質（HQ）パッチ画像（128x128x3）
    """
    # HQ画像の縦横サイズから、ターゲットとなるLQ寸法を自動計算
    hq_h, hq_w = img_hq.shape[:2]
    lq_patchsize_h = hq_h // sf
    lq_patchsize_w = hq_w // sf

    # 万が一、縦横が違う場合に備えて最小の寸法をターゲットにする
    lq_patchsize = min(lq_patchsize_h, lq_patchsize_w)

    # ぴったり割り切れるサイズにHQ画像をトリミング (128px固定ならそのまま)
    target_hq_h = lq_patchsize * sf
    target_hq_w = lq_patchsize * sf
    hq = img_hq.copy()[:target_hq_h, :target_hq_w, ...]

    # 自動計算されたサイズ（32 または 64）にリサイズ
    img = cv2.resize(hq, (lq_patchsize, lq_patchsize), interpolation=cv2.INTER_CUBIC)
    
    # 2. 劣化処理の適用順序をシャッフル (リサイズ系を除いた4パターン)
    shuffle_order = random.sample(range(4), 4)
    jpeg_prob = 0.9

    for i in shuffle_order:
        if i == 0:
            img = add_blur_32(img, sf)
        elif i == 1:
            img = add_blur_32(img, sf)
        elif i == 2:
            img = add_Gaussian_noise_32(img)
        elif i == 3:
            if random.random() < jpeg_prob:
                img = add_JPEG_noise(img)

    # 最終JPEG圧縮ノイズ
    img = add_JPEG_noise(img)
    
    # 低画質（LQ）画像と、高画質（HQ）画像をペアで返す（BSRGAN_plusと仕様を統一）
    return img, hq


def degradation_bsrgan_plus_32(img_hq, sf=4, shuffle_prob=0.5, use_sharp=False, isp_model=None):
    """
    【プランB（事前パッチ用）】BSRGANとReal-ESRGANを組み合わせた拡張劣化モデル。
    すでに128x128等に分割されたHQ画像から、安全に32x32等のLQ画像を生成します。
    ----------
    引数:
        img_hq: 入力となる高画質パッチ画像。サイズは [高さ(H) x 幅(W) x チャンネル数(C)]、画素値の範囲は [0, 1]
               （例: 128x128x3 のNumPy配列）
        sf: スケール因子（リサイズ倍率、例: 4倍など）
        shuffle_prob: 劣化処理の適用順序をランダムにシャッフルする確率
        use_sharp: 画像に対して鮮鋭化（シャープネス処理）を適用するかどうか
        isp_model: カメラのISP（画像信号処理）モデル

    戻り値
    -------
    img_lq: 適切に劣化され、サイズ調整された低画質（LQ）パッチ画像。サイズ: [lq_patchsize x lq_patchsize x C]
    hq: 元の画像からトリミングされた高画質（HQ）パッチ画像。サイズ: [(lq_patchsize * sf) x (lq_patchsize * sf) x C]
    """

    # HQ画像の縦横サイズから、ターゲットとなるLQ寸法を自動計算
    hq_h, hq_w = img_hq.shape[:2]
    lq_patchsize_h = hq_h // sf
    lq_patchsize_w = hq_w // sf

    # 万が一、縦横が違う場合に備えて最小の寸法をターゲットにする
    lq_patchsize = min(lq_patchsize_h, lq_patchsize_w)

    # ぴったり割り切れるサイズ（例: 128x128）にHQ画像をトリミングしてキープ
    target_hq_h = lq_patchsize * sf
    target_hq_w = lq_patchsize * sf
    hq = img_hq.copy()[:target_hq_h, :target_hq_w, ...]

    if use_sharp:
        hq = add_sharpening(hq)

    # 自動逆算されたサイズ（32 または 64 など）にリサイズしてベースを作成
    img = cv2.resize(hq, (lq_patchsize, lq_patchsize), interpolation=cv2.INTER_CUBIC)

    # 2. 劣化処理の適用順序（シャッフル）の決定
    # リサイズ処理（元のi=1, i=8）は最初に済ませているため、ループ内ではスキップするかブラーに置き換えます
    if random.random() < shuffle_prob:
        shuffle_order = random.sample(range(13), 13)
    else:
        shuffle_order = list(range(13))
        shuffle_order[2:6] = random.sample(shuffle_order[2:6], len(range(2, 6)))
        shuffle_order[9:13] = random.sample(shuffle_order[9:13], len(range(9, 13)))

    poisson_prob, speckle_prob, isp_prob = 0.1, 0.1, 0.1

    # 3. 劣化処理のループ実行（32x32の解像度を維持しながらノイズやボケを付加）
    for i in shuffle_order:
        
        # ぼかし処理（i=0, i=7）および元のリサイズ処理（i=1, i=8）
        # 32x32に対して元のadd_blurをかけると潰れるため、この関数内で安全なミニブラーを適用します
        if i in (0, 1, 7, 8):
            img = add_blur_32(img, sf)

        # ガウスノイズ処理（i=2, i=9）
        elif i in (2, 9):
            img = add_Gaussian_noise_32(img)

        # ポアソンノイズ処理（i=3, i=10）
        elif i in (3, 10):
            if random.random() < poisson_prob:
                img = add_Poisson_noise(img)

        # スペックルノイズ処理（i=4, i=11）
        elif i in (4, 11):
            if random.random() < speckle_prob:
                img = add_speckle_noise(img)

        # カメラセンサーISPノイズ処理（i=5, i=12）
        elif i in (5, 12):
            if random.random() < isp_prob and isp_model is not None:
                with torch.no_grad():
                    img, hq = isp_model.forward(img.copy(), hq)

        # JPEG圧縮ノイズ処理（i=6）
        elif i == 6:
            img = add_JPEG_noise(img)

    # 4. 最終JPEG圧縮ノイズの付加（JPEG関数はそのまま流用可能）
    img = add_JPEG_noise(img)

    # 🌟 すでにサイズは lq_patchsize (例: 32) に調整済みのため、random_cropは通さずそのまま返します
    return img, hq

if __name__ == '__main__':

    img = util.imread_uint('utils/test.png', 3)
    img = util.uint2single(img)
    sf = 4
    
    for i in range(20):
        img_lq, img_hq = degradation_bsrgan(img, sf=sf, lq_patchsize=24)
        print(i)
        lq_nearest =  cv2.resize(util.single2uint(img_lq), (int(sf*img_lq.shape[1]), int(sf*img_lq.shape[0])), interpolation=0)
        img_concat = np.concatenate([lq_nearest, util.single2uint(img_hq)], axis=1)
        util.imsave(img_concat, str(i)+'.png')