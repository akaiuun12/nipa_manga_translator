import os
import time
import pandas as pd

from google import genai
import openai
import os

from dotenv import load_dotenv

load_dotenv()

# ❇️ 배치 번역을 위한 고유 구분자 설정
TRANSLATION_SEPARATOR = " |||SEP||| "

# ❇️ 무료 공개 키 사용 시 사용량 제한을 위한 전역 변수
_DEFAULT_KEY_USAGE_COUNT = 0
MAX_DEFAULT_KEY_USAGE = 100 # 기본 키로는 총 100회까지만 번역 허용

def get_translation_prompt(texts_combined):
    """LLM에게 전달할 프롬프트 구성"""
    sep = TRANSLATION_SEPARATOR
    system_prompt = (
        "너는 전문 일본어→한국어 만화 번역가다. "
        "주어진 입력을 자연스럽게 번역하여 출력해라."
        f"입력은 {sep} 로 구분된 여러 항목이며, 출력도 같은 구분자 순서로 맞춰야 한다. "
        "대사체로 자연스럽게 번역하고, 과도한 의역이나 설명은 피한다. "
        f"입력 항목의 수가 {sep}로 구분된 출력 항목의 수와 일치해야 한다. "
        "번역할 내용이 없는 항목(' ' 또는 ' (OCR Error)')은 빈 문자열로 출력한다. "
        "출력은 번역 결과만 포함해야 하며, 어떤 추가적인 설명이나 문장도 포함하면 안된다."
    )
    user_content = texts_combined
    return system_prompt, user_content

def actual_batch_translate(texts_combined, api_name, api_key):
    """
    ❇️ 실제 Gemini API 및 OpenAI API를 호출하여 배치 번역을 수행하는 함수
    """
    global _DEFAULT_KEY_USAGE_COUNT
    
    # ❇️ 사용자가 키를 입력하지 않은 경우 환경변수(기본 키)를 사용
    if not api_key or not api_key.strip():
        if "Gemini" in api_name:
            api_key = os.getenv("GEMINI_API_KEY")
        else:
            api_key = os.getenv("OPENAI_API_KEY")
            
        if not api_key:
            raise ValueError("API 키가 입력되지 않았고, 서버의 기본 키도 설정되어 있지 않습니다.")
            
        # 기본 키 사용량 제한 체크
        _DEFAULT_KEY_USAGE_COUNT += 1
        if _DEFAULT_KEY_USAGE_COUNT > MAX_DEFAULT_KEY_USAGE:
            raise ValueError("서버 기본 API 키의 일일 사용량이 초과되었습니다. 본인의 API 키를 입력해 주세요.")
        
        print(f"⚠️ Using Default API Key. Usage count: {_DEFAULT_KEY_USAGE_COUNT}/{MAX_DEFAULT_KEY_USAGE}")
    
    if "Gemini" in api_name:
        # Gemini API 호출 로직
        system_prompt, user_content = get_translation_prompt(texts_combined)
        client = genai.Client(api_key=api_key)
        
        try:
            response = client.models.generate_content(
                model='gemini-2.5-flash', # 속도와 가격을 고려하여 flash 모델 선택
                contents=user_content,
                config=genai.types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    temperature=0.0 # 번역이므로 창의성보다는 정확도 우선
                )
            )
            # ❇️ API 응답에서 텍스트만 추출하여 반환
            return response.text.strip()
            
        except Exception as e:
            print(f"Gemini API Error: {e}")
            original_texts = texts_combined.split(TRANSLATION_SEPARATOR)
            error_message = f"(Gemini API 호출 오류: {e.__class__.__name__})"
            return TRANSLATION_SEPARATOR.join([error_message] * len(original_texts))

    elif "ChatGPT" in api_name:
        # 실제 OpenAI API 연동
        system_prompt, user_content = get_translation_prompt(texts_combined)
        client = openai.OpenAI(api_key=api_key)
        
        try:
            response = client.chat.completions.create(
                model="gpt-4o-mini", # 비용 및 속도 측면에서 유리한 모델
                temperature=0.0,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_content}
                ]
            )
            return response.choices[0].message.content.strip()
            
        except Exception as e:
            print(f"OpenAI API Error: {e}")
            original_texts = texts_combined.split(TRANSLATION_SEPARATOR)
            error_message = f"(OpenAI API 호출 오류: {e.__class__.__name__})"
            return TRANSLATION_SEPARATOR.join([error_message] * len(original_texts))

    else:
        raise ValueError("지원하지 않는 API입니다.")

def run_translation(ocr_df, api_name, api_key):
    """
    ❇️ OCR Dataframe을 입력받아 배치 번역을 수행하고 Dataframe을 yield로 반환
    """
    if ocr_df.empty:
        yield pd.DataFrame(columns=["ORIGINAL TEXT", "TRANSLATED TEXT"])
        return

    # 1. 원본 텍스트 추출 및 결합
    texts_to_translate = ocr_df['DETECTED TEXT'].fillna('').apply(lambda x: x if x.strip() else ' ')
    texts_combined = TRANSLATION_SEPARATOR.join(texts_to_translate.tolist())
    
    if not texts_combined.strip():
        print("No detectable text to translate.")
        yield pd.DataFrame(columns=["ORIGINAL TEXT", "TRANSLATED TEXT"])
        return

    # 2. 진행 상태 표시
    yield pd.DataFrame({'ORIGINAL TEXT': ocr_df['DETECTED TEXT'], 'TRANSLATED TEXT': "번역 요청 중... (ETA: 약 5~10초)"})
    
    try:
        translated_combined = actual_batch_translate(texts_combined, api_name, api_key)
    except Exception as e:
        print(f"Critical Translation Error: {e}")
        error_df = pd.DataFrame({'ORIGINAL TEXT': ocr_df['DETECTED TEXT'], 'TRANSLATED TEXT': f"(오류: {str(e)})"})
        yield error_df[['ORIGINAL TEXT', 'TRANSLATED TEXT']]
        return

    # 3. 결과 분리 및 매핑
    translated_texts = translated_combined.split(TRANSLATION_SEPARATOR)
    
    if len(translated_texts) != len(ocr_df):
        print(f"Warning: Batch output count ({len(translated_texts)}) does not match input count ({len(ocr_df)}). Raw Output: {translated_combined[:100]}...")
        
        translated_texts = [f"(결과 개수 불일치) {t.strip()[:30]}" for t in translated_texts]
        
        if len(translated_texts) > len(ocr_df):
            translated_texts = translated_texts[:len(ocr_df)]
        elif len(translated_texts) < len(ocr_df):
            translated_texts += [f"(누락 항목)"] * (len(ocr_df) - len(translated_texts))

    # 4. Dataframe 구성 및 반환
    translate_df = pd.DataFrame({
        'ORIGINAL TEXT': ocr_df['DETECTED TEXT'],
        'TRANSLATED TEXT': translated_texts
    })
    
    yield translate_df
