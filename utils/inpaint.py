# utils/app_inpainting.py

import cv2
import numpy as np
import torch
from PIL import Image

# ⚠️ Lama Cleaner 라이브러리가 설치되어 있어야 합니다. (app_test.py에 설치 명령 포함됨)
from lama_cleaner.model.lama import LaMa
from lama_cleaner.schema import Config, HDStrategy

print("📦 Loading LaMa Inpainting Model...")
# 💡 모델 로딩은 파일 로드 시 단 한 번만 실행되도록 전역에 위치
_device = "cuda" if torch.cuda.is_available() else "cpu"
try:
    inpainting_model = LaMa(device=_device)
    print(f"✅ LaMa Inpainting Model loaded successfully on '{_device}'.")
except Exception as e:
    print(f"⚠️ Failed to load LaMa on '{_device}', falling back to 'cpu': {e}")
    inpainting_model = LaMa(device='cpu')


# --------------------------------------------------------------------------------
# 🎨 Gradio 연결용 메인 함수
# --------------------------------------------------------------------------------

# ❇️ [수정] 입력으로 image_np와 Grayscale mask_np를 각각 받도록 변경
def run_inpainting(image_np, mask_grayscale_np, model_name):
    """
    배경 이미지(image_np)와 자동 생성된 Grayscale 마스크(mask_grayscale_np)를 사용하여 
    Lama Inpainting을 실행합니다.
    """
    import gradio as gr
    gr.Info("인페인팅 처리 중... (무료 CPU: 약 40~80초 소요)")
    
    if image_np is None or mask_grayscale_np.size == 0:
        return None, "❌ Error: Image or Auto-Mask is empty."
    
    # 1. Lama Cleaner에 전달할 이진 마스크(Grayscale) 준비
    # mask_grayscale_np는 이미 (W, H) 형태의 uint8 Grayscale 배열입니다.
    status_msg = "⏳ Running Inpainting..."
    print(status_msg)
    
    try:
        # Lama Cleaner는 0(마스킹 안 함)과 255(마스킹 함)의 이진 마스크를 기대합니다.
        # mask_grayscale_np는 이미 app_test.py에서 그렇게 생성되었습니다.
        mask_final = mask_grayscale_np

        # 2. Lama Cleaner 설정 (Config)
        config = Config(
            # 고화질 이미지 처리를 위한 전략 설정
            ldm_steps=20, # Inpainting 반복 횟수 (낮을수록 빠름)
            hd_strategy='crop',
            hd_strategy_crop_margin=128,
            hd_strategy_crop_trigger_size=512, # 이 크기보다 크면 크롭 처리 시작
            hd_strategy_resize_limit=2048
        )

        # 3. Inpainting 실행
        # image_np는 numpy.ndarray (RGB)
        # mask_final은 numpy.ndarray (Grayscale)
        result_np = inpainting_model(image_np, mask_final, config=config)

        # 4. 결과 후처리
        # Lama model은 결과로 float32 (0~1.0)를 반환하므로, uint8 (0~255)로 변환
        result_np = cv2.cvtColor(result_np.astype(np.uint8), cv2.COLOR_RGB2BGR)

        return result_np, "✅ Inpainting completed successfully!"

    except Exception as e:
        print(f"Lama Inpainting Error: {e}")
        return image_np, f"❌ Inpainting failed (Lama): {e}"