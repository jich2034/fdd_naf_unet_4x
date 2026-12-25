import os
import torch
import torch.nn as nn
import torch.nn.functional as F

from train_4x_real_sr import FFD_NAF_U_Net_SR_X4

class OnnxSafeWrapper(nn.Module):
    def __init__(self, base_model):
        super().__init__()
        self.model = base_model

    def forward(self, x):
        out = self.model(x)
        # ONNXの標準パラメーター「clip」として末尾に組み込まれます
        return torch.clamp(out, 0.0, 1.0)

def export_unet_x4_to_onnx(pth_path, onnx_output_path):
    # 外部からの入力は純粋な画像3chのみを指定
    base_model = FFD_NAF_U_Net_SR_X4(in_channels=3, out_channels=3, features=96)
    
    if os.path.exists(pth_path):
        print(f"📦 [4倍特化U-Net] 完走重み {pth_path} をロード中...")
        checkpoint = torch.load(pth_path, map_location='cpu', weights_only=False)
        
        # セキュリティガード（add_safe_globals）対策を含めた安全パッキング解除
        if 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
        else:
            state_dict = checkpoint
            
        # strict=True で最高の知能と完璧にシンクロロード
        base_model.load_state_dict(state_dict, strict=True)
    else:
        print("⚠️ 重みファイルが見つかりません。スクラッチのまま出力します。")
        
    base_model.eval() # 推論モードに固定

    # ロード済みのモデルに値域制限ラッパーをか被せる
    export_model = OnnxSafeWrapper(base_model)
    export_model.eval()

    # 2. 🌟 ダミー入力は画像 [バッチ1, RGB 3ch, 仮サイズ 256x256] の【1つだけ】！
    dummy_input = torch.randn(1, 3, 32, 32, dtype=torch.float32)
    
    print("NAFUNET を一本道ONNX形式にエクスポート中...")
    
    # 3. 🌟 ONNXエクスポート実行
    torch.onnx.export(
        export_model,
        dummy_input,
        onnx_output_path,
        export_params=True,        # 重みとバッファ(0.3)を一緒に保存
        opset_version=14,          
        do_constant_folding=True,  # 定数ノードの計算を事前に1つに畳み込む
        input_names=['input_img'],  
        output_names=['output_img'],
        dynamic_axes={             # 後から任意の画像サイズ（スマホ写真等）を自由に変えられる魔法の設定
            'input_img':  {0: 'batch_size', 2: 'height', 3: 'width'},
            'output_img': {0: 'batch_size', 2: 'height', 3: 'width'}
        }
    )
    print(f"✨ [大勝利] 4倍超解像U-NetのONNX化が完了しました！ 保存先: {onnx_output_path}")

# --- エクスポート実行コマンド ---
export_unet_x4_to_onnx('checkpoints/naflk_sr_df2k36_final.pth', 'realSR_df2k_s36k5_naf_unet_4x.onnx')
