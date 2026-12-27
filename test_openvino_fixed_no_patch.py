# Test full-image OpenVINO CPU inference with multiple-of-16 padding (4x).
import os
import cv2
import numpy as np
import openvino as ov
import time

def test_fixed_full_inference(image_path, onnx_path="checkpoints/realSR_df2k_s36k5_naf_unet_4x.onnx"):
    if not os.path.exists(onnx_path):
        print(f"❌ ONNXファイルが見つかりません: {onnx_path}")
        return

    # 🌟 モデルの超解像倍率 (x4専用モデルなので4)
    SCALE_FACTOR = 4

    # 1. OpenVINOの初期化
    core = ov.Core()
    model = core.read_model(onnx_path)
    
    # 2. 実画像の読み込み（オリジナル解像度を完全に維持）
    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        print(f"❌ 画像が見つかりません: {image_path}")
        return
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    h_orig, w_orig, _ = img_rgb.shape
    
    # 🌟 U-Netマルチスケールのための「8の倍数」安全丸めガード
    h_pad = (8 - h_orig % 8) % 8
    w_pad = (8 - w_orig % 8) % 8
    border_mode = (
        cv2.BORDER_REFLECT_101
        if (h_pad < h_orig and w_pad < w_orig)
        else cv2.BORDER_REPLICATE
    )
    if h_pad != 0 or w_pad != 0:
        img_padded = cv2.copyMakeBorder(img_rgb, 0, h_pad, 0, w_pad, border_mode)
    else:
        img_padded = img_rgb.copy()
    h, w, _ = img_padded.shape

    # 🌟 入力サイズ [1, 3, H, W] でモデル形状を一発固定
    print(f"🔧 OpenVINOモデルの形状を入力サイズ（{w}x{h}）に最適化中...")
    model.reshape({0: ov.PartialShape([1, 3, h, w])})
    
    # GPU高精度（FP32）モードでコンパイル
    compiled_model = core.compile_model(model, "CPU", config={"INFERENCE_PRECISION_HINT": "f32"})
    infer_request = compiled_model.create_infer_request()

    # [1, 3, H, W] へのTensor変換
    input_img = img_padded.transpose(2, 0, 1).astype(np.float32) / 255.0
    input_img = np.expand_dims(input_img, axis=0)

    print(f"🖼️ 特化型モデルで画像丸ごと一発推論中... (CPUフルパワーモード)")
    start_time = time.time()
    
    # 一括推論（分割ループなし）
    outputs = infer_request.infer({0: input_img})
    
    end_time = time.time()
    print(f"⚡ 推論完了！ 処理時間: {(end_time - start_time) * 1000:.2f} ms")

    # 3. 後処理とバグガード
    output_tensor = list(outputs.values())[0]
    if len(output_tensor.shape) == 4:
        output_tensor = np.squeeze(output_tensor, axis=0)
        
    # GPUの数値暴れ対策
    if np.isnan(output_tensor).any() or np.isinf(output_tensor).any():
        output_tensor = np.nan_to_num(output_tensor, nan=0.0, posinf=1.0, neginf=0.0)
        
    output_img = output_tensor.transpose(1, 2, 0)

    # 🌟 4倍超解像に連動した正しい切り落としターゲットサイズ
    h_target = h_orig * SCALE_FACTOR
    w_target = w_orig * SCALE_FACTOR
    output_img_trimmed = output_img[0:h_target, 0:w_target, :]
    
    output_img_clipped = np.clip(output_img_trimmed, 0.0, 1.0) * 255.0
    output_img_uint8 = output_img_clipped.astype(np.uint8)
    output_img_uint8 = np.round(
        np.clip(output_img_trimmed, 0.0, 1.0) * 255.0
    ).astype(np.uint8)
    output_bgr = cv2.cvtColor(output_img_uint8, cv2.COLOR_RGB2BGR)

    print("✨ 出力の格子状アーティファクトをクレンジング中...")
    output_bgr_final = cv2.bilateralFilter(
        output_bgr, 
        d=5,            # フィルターの直径（3マス以内の超近傍で処理してキレ味を守る）
        sigmaColor=12,   # 色の滑らかさ（格子の薄い段差だけを感知して丸める絶妙な強さ）
        sigmaSpace=12    # 空間の滑らかさ
    )

    # 結果の保存
    output_path = "DSC00140_DxO-3-636.png"
    cv2.imwrite(output_path, output_bgr_final)
    print(f"🎉 継ぎ目なしの4倍超解像画像 '{output_path}' を保存しました！ (サイズ: {w_target}x{h_target})")
    print(f"💡 出力解像度: {w_target} x {h_target} (元のサイズ: {w_orig} x {h_orig})")

if __name__ == '__main__':
    # 🌟 テストしたい画像のパスを指定してください
    TEST_IMAGE_PATH = "DSC00140_DxO-3.jpg" 
    
    if os.path.exists(TEST_IMAGE_PATH):
        test_fixed_full_inference(TEST_IMAGE_PATH, onnx_path="checkpoints/realSR_df2k_s36k5_naf_unet_4x.onnx")
    else:
        print(f"⚠️ {TEST_IMAGE_PATH} を配置するか、実際の画像パスに書き換えてください。")