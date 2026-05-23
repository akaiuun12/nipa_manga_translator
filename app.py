# app.py
# Main Gradio web application for Auto Manga Translator

# System Requirements:
# - Mac Mini M1 (or compatible)
# - Python 3.10.19+
# - pip install torch==2.9.0 torchvision==0.24.0 numpy==2.2.6
# - pip install google-genai==1.46.0
# - pip install dotenv-0.9.9 python-dotenv-1.2.1
# - pip install gradio==5.49.1 ultralytics==8.3.221 manga-ocr==0.1.14
# - pip install lama-cleaner==1.2.5
# - pip install onnxruntime==1.23.2

# ✅ MPS 디바이스 호환성 문제 해결: MangaOCR을 CPU로 강제 실행
# 이 환경 변수는 torch가 import되기 전에 설정되어야 함
import os
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
import cv2 # 마스크 생성을 위해 추가
import numpy as np
import pandas as pd
import gradio as gr

from importlib.resources import path
from ultralytics import YOLO

from PIL import Image

from utils.bbox import detect_text_only
from utils.ocr import run_ocr, update_ocr_state
from utils.translator import run_translation
from utils.inpaint import run_inpainting # 새로 정의한 함수 import
from utils.compositor import run_compositor # ❇️ [추가] 합성 함수 import

print("📦 Loading YOLO...")

# 🔧 여러 모델 경로 지정
MODEL_PATHS = [
    "models/comic-text-segmenter.pt",
    "models/yolo_manga109_v2023.12.07_l_yv11.pt",
    "models/yolo_manga109_v2023.12.07_m_yv11.pt",
    "models/yolo_manga109_v2023.12.07_s_yv11.pt",
    "models/yolo_manga109_v2023.12.07_n_yv11.pt",
    "models/yolo_manga109_v2023.12.07_x.pt"
]

# 🔁 캐시 딕셔너리: 이미 로드한 모델은 다시 불러오지 않음
_loaded_models = {}


def get_model(model_path):
    """선택한 모델을 캐시에서 가져오거나 새로 로드"""
    if model_path not in _loaded_models:
        # device='mps'는 M1/M2/M3 칩셋을 사용하는 경우에만 유효합니다.
        try:
             model = YOLO(model_path).to("mps")
        except:
             model = YOLO(model_path) # mps가 없으면 기본값(CPU) 사용
        _loaded_models[model_path] = model
    
    return _loaded_models[model_path]

def run_detection(img_np, model_path):
    """YOLO로 텍스트를 감지하고, 시각화된 이미지와 OCR에 필요한 데이터를 반환합니다."""
    gr.Info("YOLO 텍스트 감지 중... (무료 CPU: 약 20~40초 소요)")
    if img_np is None:
        return None, (None, None), None, None
    
    model = get_model(model_path)
    vis_image, ocr_data = detect_text_only(model, img_np)

    # 3. 2단계용 빈 Dataframe (초기화)
    empty_df = pd.DataFrame(columns=["BOX ID", "COORDINATES", "DETECTED TEXT"])
    
    return vis_image, ocr_data, vis_image, empty_df

# ❇️ [새 함수] 인페인팅에 사용할 원본 이미지와 마스크를 준비하는 함수
# 원본 이미지 (img_np)는 OCR State (ocr_data)에서 가져옴
def prepare_inpainting(ocr_data, dilation_size):
    """
    OCR 데이터의 바운딩 박스(bboxes)를 기반으로 Grayscale 마스크를 생성하고
    Dilation을 적용하여 반환합니다.
    """
    # ocr_data는 (원본 이미지, 바운딩 박스 리스트) 튜플
    if ocr_data is None or ocr_data[0] is None:
        return None, np.array([]), "❌ Error: Please upload and detect an image first."
    
    q = ocr_data[0]
    bboxes = ocr_data[1]

    # 1. 원본 이미지와 동일한 크기의 Grayscale 마스크 생성 (W, H)
    mask_grayscale = np.zeros((q.shape[0], q.shape[1]), dtype=np.uint8)
    
    if bboxes is not None:
        # 2. 바운딩 박스 영역을 흰색(255)으로 채우기
        for box in bboxes:
            try:
                # box 좌표가 float일 수 있으므로 int로 변환
                x1, y1, x2, y2 = map(int, box)
                # Grayscale 마스크에 흰색(255)으로 채움
                cv2.rectangle(mask_grayscale, (x1, y1), (x2, y2), 255, thickness=cv2.FILLED)
            except Exception as e:
                print(f"Error drawing box {box}: {e}")
                
    # 3. Dilation 적용 (마스크 확장)
    if dilation_size > 0 and np.any(mask_grayscale):
        # 팽창 커널 생성 (cv2.MORPH_ELLIPSE는 원형 커널)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilation_size, dilation_size))
        # 마스크 팽창 적용 (반복 횟수 1회)
        mask_grayscale = cv2.dilate(mask_grayscale, kernel, iterations=1)
        
    # 4. 원본 이미지, Grayscale 마스크, Status를 반환
    return q, mask_grayscale, f"✅ Auto-mask created (Dilation: {dilation_size}). (White areas are masked)"

# ================================================================================================================
# 🎨 Gradio UI
# ================================================================================================================
with gr.Blocks(theme=gr.themes.Soft(), title="AI Image Translator Studio") as demo:
    gr.Markdown(
        """
        # 📚 Manga Text Detector
        Upload a manga image and select a YOLO model to detect text regions.
        """
    )

    # ❇️ 탭 간 데이터 공유를 위한 상태 변수
    ocr_data_state = gr.State(value=(None, None))
    ocr_df_state = gr.State(value=pd.DataFrame(columns=["BOX ID", "COORDINATES", "DETECTED TEXT"]))
    image_copy_state = gr.State(value=None)
    auto_mask_state = gr.State(value=np.array([])) 
    # ❇️ [추가] 인페인팅 결과 이미지를 저장할 State
    inpainting_result_state = gr.State(value=None)

    with gr.Tabs(elem_id="main_tabs") as tabs:
        # --- 탭 1: 텍스트 감지 ---
        with gr.TabItem("1. Detect Text", elem_id="tab_detect", id="tab_detect"):
            with gr.Row():
                with gr.Column(scale=1):
                    # ❇️ 원본 이미지 업로드 컴포넌트
                    img_input = gr.Image(type="numpy", label="📤 Upload Manga Image")

                    model_dropdown = gr.Dropdown(
                        MODEL_PATHS,
                        value=MODEL_PATHS[0],
                        label="Select YOLO Model"
                    )
                    detect_button = gr.Button("Detect Text", variant="primary")
                
                with gr.Column(scale=1):
                    detect_output = gr.Image(label="Detected Text Regions")
                    go_to_ocr_button = gr.Button("Go to OCR →", variant="secondary")

        # --- ❇️ 탭 2: OCR ---
        with gr.TabItem("2. OCR", elem_id="tab_ocr", id="tab_ocr"):
            gr.Markdown("## OCR")
            ocr_button = gr.Button("Run OCR on Detected Boxes", variant="primary")

            with gr.Column():
                with gr.Row(scale=1):
                    ocr_input_image = gr.Image(label="Original Image with Boxes", 
                                               interactive=False,
                                               scale=1)
                    
                    with gr.Column(scale=1):
                        gr.Markdown("## OCR Results")
                        ocr_output_df = gr.Dataframe(
                            label="Extracted Text Table",
                            headers=["BOX ID", "COORDINATES", "DETECTED TEXT"],
                            col_count=(3, "fixed"),
                            row_count="dynamic",
                            value=pd.DataFrame(columns=["BOX ID", "COORDINATES", "DETECTED TEXT"]),
                            datatype=["str", "str", "str"],
                            interactive=True,
                        )
                        
                        go_to_translation_button = gr.Button("Go to Translation →", variant="secondary", elem_id="btn_translate")
                    
        # --- 탭 3: Translate ---
        with gr.TabItem("3. Translate", elem_id="tab_translate", id="tab_translate"):
            with gr.Row():
                with gr.Column(scale=1):
                    gr.Markdown("### Image Preview (with Boxes)")
                    # ❇️ 텍스트 박스가 그려진 이미지 미리보기 (번역용)
                    translation_image_preview = gr.Image(
                        label="Image Preview",
                        interactive=False
                    )
                    api_selector = gr.Radio(
                        ["Gemini API (Google)", "ChatGPT API (OpenAI)"],
                        value="Gemini API (Google)",
                        label="Select Translation API"
                    )
                    api_key_input = gr.Textbox(
                        label="API Key",
                        type="password",
                        interactive=True,
                        placeholder="API 키 붙여넣기 (비워두면 서버 기본 키 사용)"
                    )
                    run_translation_button = gr.Button("Run Translation", variant="primary")
                    
                with gr.Column(scale=1):
                    gr.Markdown("### Translation Results")
                    translation_output_df = gr.Dataframe(
                        headers=["ORIGINAL TEXT", "TRANSLATED TEXT"],
                        col_count=(2, "fixed"),
                        row_count="dynamic",
                        value=pd.DataFrame(columns=["ORIGINAL TEXT", "TRANSLATED TEXT"]),
                        datatype=["str", "str"],
                        interactive=True,
                    )
                    
                    go_to_inpaint_button = gr.Button("Go to Inpainting →", variant="secondary", elem_id="btn_inpaint")
        
        # --- 탭 4: Inpainting ---
        with gr.TabItem("4. Inpainting", elem_id="tab_inpaint", id="tab_inpaint"):
            gr.Markdown("## 🖌️ Auto Inpainting: Remove Original Text")
            with gr.Row():
                # --- 컬럼 1: 설정 및 입력 이미지 (좌측) ---
                with gr.Column(scale=1):
                    gr.Markdown("### Source Image & Settings")
                    
                    # ❇️ 인페인팅에 사용할 원본 이미지 (업로드된 이미지)
                    inpainting_input_image = gr.Image(
                        label="Inpainting Source Image (Uploaded Original)",
                        interactive=False,
                        height=400 
                    )
                    
                    inpainting_model_dropdown = gr.Dropdown(
                        ["Lama (Default)", "Other Model (Future)"], 
                        value="Lama (Default)",
                        label="Select Inpainting Model"
                    )

                    # ❇️ [추가] Dilation 슬라이더
                    dilation_slider = gr.Slider(
                        minimum=0,
                        maximum=20,
                        step=1,
                        value=5, 
                        label="Mask Dilation (Pixel Size for Expansion)"
                    )
                    
                    run_inpainting_button = gr.Button("Run Inpainting", variant="primary")
                
                # --- 컬럼 2: 자동 마스크 표시 (중앙) ---
                with gr.Column(scale=2): 
                    gr.Markdown("### Auto-Mask Preview")
                    
                    # ❇️ 자동 마스크 미리보기 (Grayscale)
                    inpainting_editor = gr.Image(
                        label="Auto-Generated Mask (White areas will be erased)",
                        type="numpy",
                        image_mode="L", # Grayscale로 표시
                        height=600 
                    )

                # --- 컬럼 3: 결과 이미지 (우측) ---
                with gr.Column(scale=1):
                    gr.Markdown("### Inpainting Result")
                    
                    inpainting_output_image = gr.Image(
                        label="Cleaned Image",
                        interactive=False,
                        height=600
                    )
                    
                    inpainting_status_output = gr.Textbox(
                        label="Status",
                        value="Ready.",
                        interactive=False
                    )

                    # ❇️ 다음 단계로 이동하는 버튼 추가
                    go_to_compositing_button = gr.Button("Go to Compositing →", variant="secondary", elem_id="btn_compositing")


        # --- ❇️ [새 탭] 탭 5: Final Compositing ---
        with gr.TabItem("5. Final Compositing", elem_id="tab_compositing", id="tab_compositing"):
            gr.Markdown("## ✨ Final Output: Composited Image")
            with gr.Row():
                with gr.Column(scale=1):
                    gr.Markdown("### Compositing Input")
                    compositing_preview_image = gr.Image(
                        label="Cleaned Image from Step 4",
                        interactive=False,
                        height=400
                    )
                    compositing_run_button = gr.Button("Run Final Compositing", variant="primary")
                    
                with gr.Column(scale=2):
                    gr.Markdown("### Final Result")
                    final_composited_image = gr.Image(
                        label="Translated Image",
                        interactive=False,
                        height=600
                    )
                    final_compositing_status = gr.Textbox(
                        label="Status",
                        value="Ready.",
                        interactive=False
                    )
    
    # ❇️ 버튼 클릭 이벤트 핸들러 연결
    
    # 1. 'Detect Text' 버튼 클릭 시
    detect_button.click(
        fn=run_detection,
        inputs=[img_input, model_dropdown],
        outputs=[
            detect_output,     
            ocr_data_state,    
            ocr_input_image,   
            ocr_output_df      
        ]
    )

    # 1-1. 'Go to OCR' 버튼 클릭 이벤트 (탭 전환)
    go_to_ocr_button.click(
        fn=lambda: gr.update(selected="tab_ocr"),
        inputs=[],
        outputs=[tabs]
    )
    
    # 2. 'Run OCR' 버튼 클릭 시
    ocr_button.click(
        fn=run_ocr,
        inputs=[ocr_data_state], 
        outputs=[ocr_output_df]
    ).success(                    
        fn=lambda x: x, 
        inputs=[detect_output], 
        outputs=[image_copy_state] 
    )

    # 3. Dataframe 내용이 수정될 때마다 State에 저장
    ocr_output_df.change(
        fn=update_ocr_state,
        inputs=[ocr_output_df],
        outputs=[ocr_df_state]
    )

    # 4. 'Go to Translation' 버튼 클릭 이벤트
    go_to_translation_button.click(
        fn=lambda img, df: (img, df, gr.update(selected="tab_translate")),
        inputs=[image_copy_state, ocr_df_state],
        outputs=[translation_image_preview, translation_output_df, tabs]
    )
    
    # 5. 'Run Translation' 버튼 클릭 이벤트
    run_translation_button.click(
        fn=run_translation,
        inputs=[translation_output_df, api_selector, api_key_input], 
        outputs=[translation_output_df] 
    )

    # 6. 'Go to Inpainting' 버튼 클릭 이벤트 (원본 이미지와 자동 마스크 준비)
    go_to_inpaint_button.click(
        fn=prepare_inpainting, 
        inputs=[ocr_data_state, dilation_slider], # ❇️ [수정] dilation_slider 값 전달
        outputs=[inpainting_input_image, inpainting_editor, inpainting_status_output]
    ).success(
        fn=lambda img, mask, status: (mask, gr.update(selected="tab_inpaint")),
        inputs=[inpainting_input_image, inpainting_editor, inpainting_status_output],
        outputs=[auto_mask_state, tabs]
    )

    # 7. 'Run Inpainting' 버튼 클릭 이벤트 연결
    run_inpainting_button.click(
        fn=run_inpainting,
        inputs=[inpainting_input_image, auto_mask_state, inpainting_model_dropdown], 
        outputs=[inpainting_output_image, inpainting_status_output]
    ).success(
        # ❇️ [추가] 인페인팅 성공 시, 결과 이미지를 State와 다음 탭으로 전달
        fn=lambda img_out, status: (img_out, img_out),
        inputs=[inpainting_output_image, inpainting_status_output],
        outputs=[inpainting_result_state, compositing_preview_image]
    )
    
    # 8. 'Go to Compositing' 버튼 클릭 이벤트 (인페인팅 결과 이미지를 다음 탭으로 전달)
    go_to_compositing_button.click(
        fn=lambda img: (img, gr.update(selected="tab_compositing")),
        inputs=[inpainting_result_state],
        outputs=[compositing_preview_image, tabs]
    )

    # 9. 'Run Final Compositing' 버튼 클릭 이벤트 (최종 합성)
    compositing_run_button.click(
        fn=run_compositor,
        inputs=[inpainting_result_state, ocr_data_state, translation_output_df],
        outputs=[final_composited_image, final_compositing_status]
    )

if __name__ == "__main__":
    demo.queue().launch(share=True)

