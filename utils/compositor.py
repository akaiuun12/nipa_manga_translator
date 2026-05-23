# utils/app_compositor.py

import platform
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
import textwrap

if platform.system() == "Windows":
    FONT_PATH = "C:/Windows/Fonts/malgun.ttf"
elif platform.system() == "Darwin":
    FONT_PATH = "/System/Library/Fonts/Supplemental/AppleSDGothicNeo.ttc"
else:
    FONT_PATH = "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc"

TEXT_COLOR = (0, 0, 0)      # 검은색 텍스트
BG_COLOR = (255, 255, 255)  # 말풍선 배경 (흰색으로 덮어씌움)

def _get_best_fit_font_params(draw, text, box_w, box_h, font_path, max_font_size=60, min_font_size=10):
    """
    텍스트가 주어진 박스에 맞도록 최적의 폰트 크기와 줄바꿈을 계산하여 반환합니다.
    """
    
    best_text_content = text
    best_font_size = min_font_size
    
    # 폰트 크기를 최대에서 최소까지 역순으로 순회하며 찾습니다.
    # 박스 높이의 2배를 최대 크기로 설정하여 유연성을 높였습니다.
    
    # 초기 최대 폰트 크기를 박스 높이의 80%로 설정하고, 60을 상한선으로 둡니다.
    initial_max_size = min(max_font_size, int(box_h * 0.8))
    
    # 루프 시작: 가장 큰 크기부터 시도
    for font_size in range(initial_max_size, min_font_size - 1, -1):
        try:
            current_font = ImageFont.truetype(font_path, font_size)
        except IOError:
            # 폰트 로드 실패 시, 기본 폰트를 사용하고 크기 조절을 중단
            print(f"⚠️ Warning: Font not found at {font_path}. Using default font.")
            current_font = ImageFont.load_default()
            font_size = 12
            best_font_size = 12
            break 
        except Exception:
            # 기타 폰트 로드 오류 처리
            continue

        # 1. 글자 너비 추정 및 줄바꿈 계산
        try:
            # 현재 폰트 크기를 기반으로 한 글자당 너비 추정 (한글 폰트의 보수적 추정치 0.65)
            char_width_approx = font_size * 0.65 
        except:
            char_width_approx = font_size * 0.65
            
        # 박스 너비를 기반으로 한 줄에 들어갈 최대 글자 수 계산
        max_chars_per_line = max(1, int(box_w / char_width_approx))
        
        # 줄바꿈 적용
        wrapped_text = "\n".join(textwrap.wrap(text, width=max_chars_per_line))

        # 2. 텍스트 크기 측정
        # PIL draw.textbbox를 사용하여 정확한 멀티라인 텍스트 크기 측정
        try:
             bbox = draw.textbbox((0, 0), wrapped_text, font=current_font, anchor="la")
             tw = bbox[2] - bbox[0]
             th = bbox[3] - bbox[1]
        except AttributeError:
             # 하위 PIL 버전 호환을 위한 Fallback
             tw, th = draw.multiline_textsize(wrapped_text, font=current_font)

        # 3. 박스에 맞는지 확인 (여유 공간 +5픽셀)
        if tw <= box_w + 5 and th <= box_h + 5:
            best_text_content = wrapped_text
            best_font_size = font_size
            # 최적 크기를 찾았으므로 루프 종료
            return ImageFont.truetype(font_path, best_font_size), best_text_content, tw, th

    # 최적 크기를 찾지 못했거나 최소 크기만 찾았을 경우, 최소 크기로 폰트 로드
    try:
        final_font = ImageFont.truetype(font_path, best_font_size)
    except:
        final_font = ImageFont.load_default()
        
    # 마지막으로 계산된 크기(tw, th)와 폰트 객체를 반환
    return final_font, best_text_content, tw, th 


def run_compositor(cleaned_image_np, ocr_data, translation_df):
    """
    인페인팅된 이미지 위에 번역된 텍스트를 바운딩 박스 위치에 합성합니다.
    """
    if cleaned_image_np is None:
        return None, "❌ Error: Cleaned image is missing."
    if ocr_data is None or ocr_data[1] is None:
        return cleaned_image_np, "⚠️ Warning: No bounding box data to place text."
    if translation_df is None or translation_df.empty:
        return cleaned_image_np, "⚠️ Warning: No translated text to place."

    status_msg = "⏳ Compositing translated text..."
    print(status_msg)

    try:
        # 1. 원본 이미지와 텍스트 데이터 준비
        cleaned_image_pil = Image.fromarray(cleaned_image_np)
        draw = ImageDraw.Draw(cleaned_image_pil)
        
        bboxes = ocr_data[1] # 바운딩 박스 리스트
        translated_texts = translation_df["TRANSLATED TEXT"].tolist()
        
        # 2. 바운딩 박스와 번역 텍스트를 순회하며 이미지에 그리기
        for i, box in enumerate(bboxes):
            if i >= len(translated_texts):
                break
                
            translated_text = translated_texts[i]
            x1, y1, x2, y2 = map(int, box)
            box_w, box_h = x2 - x1, y2 - y1
            
            # 텍스트가 없는 경우 스킵
            if not translated_text.strip():
                continue

            # 3. 폰트 크기 자동 조정 및 줄바꿈 계산
            font, wrapped_text, text_w, text_h = _get_best_fit_font_params(
                draw, 
                translated_text, 
                box_w, 
                box_h, 
                FONT_PATH
            )
            
            # 4. 기존 인페인팅 영역을 흰색 배경으로 덮어씌움

            # 5. 중앙 정렬 위치 계산
            tx = x1 + (box_w - text_w) / 2
            ty = y1 + (box_h - text_h) / 2
            
            # 6. 텍스트 렌더링
            # draw.multiline_text를 사용하여 중앙 정렬
            draw.multiline_text((tx, ty), 
                                wrapped_text, 
                                fill=TEXT_COLOR, 
                                font=font, 
                                stroke_fill=BG_COLOR, 
                                stroke_width=2,
                                align="center")

        # 7. 결과 이미지 반환
        result_np = np.array(cleaned_image_pil)
        return result_np, "✅ Compositing completed successfully!"
        
    except Exception as e:
        error_msg = f"❌ Compositing failed: {e}"
        print(error_msg)
        return cleaned_image_np, error_msg