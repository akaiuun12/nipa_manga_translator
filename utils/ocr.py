import os
import pandas as pd
import torch

from manga_ocr import MangaOcr
from PIL import Image

# ✅ 지연 초기화를 위한 전역 변수
_ocr_instance = None

def get_ocr_instance():
    """
    MangaOCR 인스턴스를 지연 초기화하고 CPU로 강제 실행
    MPS 디바이스 호환성 문제를 해결하기 위해 CPU 사용
    """
    global _ocr_instance
    if _ocr_instance is None:
        # ✅ MPS 디바이스 문제 해결: 초기화 전에 환경 변수 및 torch 설정
        # 환경 변수를 먼저 설정 (MangaOCR이 torch를 import하기 전에)
        os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
        
        # torch의 기본 device를 CPU로 강제 설정
        # MangaOCR이 내부적으로 torch.cuda.is_available() 등을 체크하기 전에 설정
        original_mps_available = None
        if hasattr(torch.backends, 'mps'):
            original_mps_available = torch.backends.mps.is_available
            # MPS를 비활성화하는 monkey patch
            torch.backends.mps.is_available = lambda: False
        
        print("🔧 Initializing MangaOCR (CPU mode for MPS compatibility)...")
        
        try:
            _ocr_instance = MangaOcr()
            
            # 모델을 CPU로 명시적으로 이동
            if hasattr(_ocr_instance, 'model'):
                if hasattr(_ocr_instance.model, 'to'):
                    _ocr_instance.model = _ocr_instance.model.to('cpu')
            
            print("✅ MangaOCR initialized successfully on CPU")
        finally:
            # 원래 상태 복원 (다른 모듈에 영향 주지 않기 위해)
            if original_mps_available is not None:
                torch.backends.mps.is_available = original_mps_available
        
    return _ocr_instance

def run_ocr(ocr_data):
    """
    ❇️ 2번 탭용 함수 (원본과 동일)
    """
    import gradio as gr
    gr.Info("OCR 처리 중... (무료 CPU: 약 30~60초 소요)")
    img_np, boxes = ocr_data
    
    if img_np is None or boxes is None or len(boxes) == 0:
        # 빈 Dataframe 반환
        return pd.DataFrame(columns=["BOX ID", "COORDINATES", "DETECTED TEXT"])
    
    print(f"Running OCR on {len(boxes)} boxes...")
    
    # ✅ 지연 초기화된 OCR 인스턴스 가져오기
    ocr = get_ocr_instance()
    
    ocr_results_list = []

    for idx, box in enumerate(boxes):
        box_id = f'{idx+1:03d}'
        x1, y1, x2, y2 = map(int, box)

        # 좌표를 문자열로 포맷팅 (Dataframe에 넣기 위해)
        coordinates_str = f"({x1}, {y1}, {x2}, {y2})"
        
        cropped_img_np = img_np[y1:y2, x1:x2]
        cropped_pil_img = Image.fromarray(cropped_img_np).convert('RGB')
        
        text_result = ocr(cropped_pil_img).strip()
        
        # ❇️ 결과 리스트에 튜플 형태로 추가
        ocr_results_list.append((box_id, coordinates_str, text_result))

    print("OCR complete.")
    
    # ❇️ Dataframe으로 변환하여 반환
    return pd.DataFrame(ocr_results_list, 
                        columns=["BOX ID", "COORDINATES", "DETECTED TEXT"])


# ❇️ Dataframe의 내용을 State에 저장하는 더미 함수 (수정된 내용을 다음 단계에 전달하기 위함)
def update_ocr_state(df):
    """Dataframe이 수정될 때마다 State에 저장"""
    # 실제로는 ocr_data_state에 (원본 이미지, 박스) 외에 Dataframe을 별도로 저장할 필요가 있을 수 있습니다.
    # 현재는 Dataframe 자체를 임시 State에 저장합니다.
    return df