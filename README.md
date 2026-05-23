# 📘 Auto Manga Translator

> **AI 기반 만화 자동 번역 시스템** - YOLO 텍스트 감지, OCR, AI 번역, 인페인팅을 통합한 종합 만화 번역 솔루션

[![Python](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.8%2B-orange.svg)](https://pytorch.org/)
[![Gradio](https://img.shields.io/badge/Gradio-5.49.1-green.svg)](https://gradio.app/)
[![License](https://img.shields.io/badge/License-AGPL--3.0-red.svg)](LICENSE)

---

## 📑 목차 (Table of Contents)

- [데모/결과 시각화](#-데모결과-시각화)
- [프로젝트 개요](#-프로젝트-개요)
- [주요 기능](#-주요-기능)
- [기술 스택](#-기술-스택)
- [시스템 아키텍처](#-시스템-아키텍처)
- [설치 및 실행](#-설치-및-실행)
- [사용 방법](#-사용-방법)
- [프로젝트 구조](#-프로젝트-구조)
- [주요 성능 지표](#-주요-성능-지표)
- [라이선스 및 출처](#-라이선스-및-출처)
- [트러블슈팅](#-트러블슈팅)

---

## 🎬 데모/결과 시각화

> **💡 시각 자료 추가 예정**: 번역 결과 GIF, 스크린샷, 또는 비디오 링크를 여기에 추가하세요.

### 번역 파이프라인 예시

```
원본 만화 이미지 → 텍스트 감지 → OCR → 번역 → 인페인팅 → 최종 합성
```

**처리 단계별 결과:**
1. **텍스트 감지**: YOLO 모델을 통한 텍스트 영역 자동 검출
2. **OCR**: 일본어 텍스트 추출 (MangaOCR)
3. **번역**: AI 기반 일본어→한국어 번역 (GPT/Gemini)
4. **인페인팅**: 원본 텍스트 제거 및 배경 복원
5. **합성**: 번역된 텍스트를 자연스럽게 삽입

---

## 🎯 프로젝트 개요

### Motivation

일본 만화를 한국어로 번역하는 과정은 수작업이 많고 시간이 오래 걸립니다. 본 프로젝트는 **AI 기술을 활용하여 만화 번역 과정을 자동화**하고, 다음과 같은 문제를 해결하고자 합니다:

- **수작업 번역의 비효율성**: 텍스트 추출, 번역, 편집 과정의 자동화
- **일관성 있는 번역 품질**: AI 모델을 통한 일관된 번역 스타일 유지
- **배경 복원의 어려움**: 인페인팅 기술을 통한 자연스러운 텍스트 제거 및 배경 복원
- **대량 처리 지원**: 배치 처리를 통한 만화 권 전체 자동 번역

### 해결하고자 하는 문제

1. **텍스트 감지 정확도**: 만화 특유의 다양한 텍스트 스타일(말풍선, 효과음 등) 정확히 감지
2. **OCR 정확도**: 일본어 만화 텍스트의 정확한 인식
3. **번역 품질**: 맥락을 고려한 자연스러운 한국어 번역
4. **시각적 품질**: 원본 만화의 시각적 품질을 유지하면서 텍스트 교체

---

## ✨ 주요 기능

### 1. **텍스트 감지 (Text Detection)**
- YOLO 기반 만화 텍스트 영역 자동 검출
- Manga109 데이터셋으로 파인튜닝된 커스텀 YOLO 모델 지원
- 다양한 모델 크기 선택 (nano, small, medium, large)

### 2. **OCR (Optical Character Recognition)**
- **MangaOCR**: 만화 특화 OCR 엔진 (권장)
- PaddleOCR, EasyOCR 지원
- 일본어 텍스트 정확한 추출

### 3. **AI 번역 (Translation)**
- **OpenAI GPT**: GPT-4, GPT-3.5 기반 번역
- **Google Gemini**: Gemini 2.5 Flash/Pro 기반 번역
- 배치 처리 및 병렬 번역 지원
- 이어하기(Resume) 기능으로 중단된 작업 재개 가능

### 4. **인페인팅 (Inpainting)**
- Lama 모델 기반 텍스트 제거 및 배경 복원
- 자동 마스크 생성 및 확장(Dilation) 조정
- 자연스러운 배경 복원

### 5. **웹 인터페이스**
- Gradio 기반 사용자 친화적 웹 UI
- 실시간 진행 상황 표시
- 단계별 처리 결과 확인
- 인터랙티브한 설정 조정

### 6. **배치 처리**
- 만화 권 전체 자동 처리
- XML 기반 메타데이터 저장
- 중간 결과 저장 및 재개 기능

---

## 🛠️ 기술 스택

### Core Technologies

| 카테고리 | 기술 | 버전 |
|---------|------|------|
| **Language** | Python | 3.11 |
| **Deep Learning** | PyTorch | 2.9.0 |
| **Computer Vision** | OpenCV, PIL | - |
| **Object Detection** | YOLOv8/YOLOv11 (Ultralytics) | 8.3.221 |
| **OCR** | MangaOCR | 0.1.14 |
| **Inpainting** | Lama Cleaner | 1.2.4 |
| **Web Framework** | Gradio | 5.49.1 |
| **AI Translation** | OpenAI API, Google Gemini API | - |
| **Image Processing** | NumPy, scikit-image | - |

### 주요 라이브러리

- **ultralytics**: YOLO 모델 추론
- **manga-ocr**: 만화 특화 OCR
- **lama-cleaner**: 텍스트 제거 및 인페인팅
- **google-genai**: Google Gemini API 클라이언트
- **openai**: OpenAI API 클라이언트
- **gradio**: 웹 인터페이스 구축

---

## 🏗️ 시스템 아키텍처

### 처리 파이프라인

```
┌─────────────────┐
│  만화 이미지 입력  │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  텍스트 감지 (YOLO) │
│  - 바운딩 박스 검출  │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  OCR (MangaOCR)  │
│  - 일본어 텍스트 추출 │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  AI 번역         │
│  - GPT/Gemini    │
│  - 일본어→한국어   │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  마스크 생성      │
│  - 텍스트 영역 마킹 │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  인페인팅        │
│  - 텍스트 제거    │
│  - 배경 복원      │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  텍스트 합성      │
│  - 번역 텍스트 삽입 │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  최종 번역 이미지  │
└─────────────────┘
```

### 모듈 구조

- **텍스트 감지 모듈**: YOLO 모델을 통한 텍스트 영역 검출
- **OCR 모듈**: 일본어 텍스트 추출 및 정제
- **번역 모듈**: AI 기반 번역 및 배치 처리
- **인페인팅 모듈**: 텍스트 제거 및 배경 복원
- **합성 모듈**: 번역된 텍스트를 이미지에 자연스럽게 삽입

---

## 📦 설치 및 실행

### 필수 요구사항

- [Miniconda](https://docs.conda.io/en/latest/miniconda.html) 또는 Anaconda
- Python 3.11
- CUDA 지원 GPU (선택사항, CPU도 가능)
- 최소 8GB RAM (권장: 16GB+)

### 1. 저장소 클론

```bash
git clone https://github.com/your-username/auto_manga_translator.git
cd auto_manga_translator
```

### 2. conda 환경 생성 및 활성화

```bash
# conda 환경 생성 (Python 3.11)
conda create -n manga python=3.11

# 환경 활성화 (Windows/macOS/Linux 동일)
conda activate manga
```

### 3. 의존성 설치

```bash
pip install -r requirements.txt
```

### 4. API 키 준비 (선택 사항)

보안을 위해 이제 **기본적으로 웹 UI 화면에서 API 키를 직접 입력**하여 사용합니다. (브라우저 상에서만 임시로 저장되며, 서버에 기록되지 않습니다.)

만약 매번 입력하기 번거롭거나 서버에 기본 키를 세팅하고 싶다면, 프로젝트 루트에 `.env` 파일을 생성하여 다음과 같이 작성할 수 있습니다. (사용자가 UI에서 빈칸으로 두면 이 환경 변수 키를 사용하며, 과금을 방지하기 위해 1일 100회로 자동 제한됩니다.)

```bash
# .env 파일 생성 (macOS/Linux)
touch .env

# .env 파일 생성 (Windows PowerShell)
New-Item .env
```

`.env` 파일 내용:
```env
OPENAI_API_KEY=your_openai_api_key_here
GEMINI_API_KEY=your_gemini_api_key_here
```

### 5. 모델 다운로드

YOLO 모델은 `models/` 디렉토리에 배치합니다. 기본적으로 허깅페이스의 `comic-text-segmenter` 모델을 사용하도록 구성되어 있습니다. 모델 파일은 다음 경로에 있어야 합니다:

```
models/
├── comic-text-segmenter.pt
├── yolo_manga109_v2023.12.07_n_yv11.pt
├── yolo_manga109_v2023.12.07_s_yv11.pt
├── yolo_manga109_v2023.12.07_m_yv11.pt
└── yolo_manga109_v2023.12.07_l_yv11.pt
```

> **참고**: 기본으로 제공되는 `comic-text-segmenter.pt`는 Hugging Face의 [ogkalu/comic-text-segmenter-yolov8m](https://huggingface.co/ogkalu/comic-text-segmenter-yolov8m)에서 가져온 모델입니다. 다른 모델 크기나 학습된 모델을 추가로 사용하려면 `.pt` 형식의 모델을 `models` 디렉토리에 추가하고 `app.py`의 `MODEL_PATHS`에 등록하세요. 모델 파일 크기가 크기 때문에 GitHub에 업로드되지 않을 수 있으니 Hugging Face Space 등에 배포할 때는 별도로 업로드 하거나 모델 다운로드 스크립트를 포함해야 합니다.

---

## 🚀 사용 방법 및 배포

### 로컬 테스트 실행

```bash
conda activate manga
python app.py
```

명령어를 실행하면 터미널에 로컬 주소(예: `http://127.0.0.1:7860` 또는 `http://localhost:7860`)가 나타납니다. 해당 주소를 브라우저에 입력하여 접속합니다.

### 🌐 Hugging Face Space 배포 (포트폴리오용)

Hugging Face Spaces를 이용해 누구나 접근 가능한 포트폴리오 데모를 쉽게 만들 수 있습니다.

1. Hugging Face에서 새 Space를 생성하고 SDK를 **Gradio**로 선택합니다.
2. 로컬 리포지토리의 파일들을 Space의 리포지토리로 Push합니다:
```bash
git remote add huggingface https://huggingface.co/spaces/your-username/your-space-name
git push huggingface main
```
3. `requirements.txt`에 명시된 라이브러리들이 자동으로 설치되고 `app.py`가 구동됩니다.
4. **(권장)** Hugging Face Space 설정(Settings) 탭에서 `GEMINI_API_KEY` 등을 Secrets에 추가하면 데모용 기본 키로 활성화됩니다.
5. CPU 인스턴스 환경에서도 작동하도록 설계되어 있으며 처리 시 예상 소요 시간(ETA) 알림이 표시됩니다.

### 웹 UI 사용 단계

1. **텍스트 감지**: 만화 이미지를 업로드하고 "Detect Text" 클릭
2. **OCR**: "Go to OCR →" 후 "Run OCR on Detected Boxes" 버튼으로 텍스트 추출
3. **번역**: 번역 API를 선택하고, 본인의 **API Key**를 붙여넣은 뒤 "Run Translation" 실행
4. **인페인팅**: "Go to Inpainting →" 이동 후 자동 마스크를 기반으로 "Run Inpainting" 실행
5. **합성**: "Go to Compositing →" 이동 후 "Run Final Compositing"으로 최종 결과물 확인

### 배치 처리 (CLI)

현재 포트폴리오용 배포 버전에서는 보안 및 경량화를 위해 로컬 CLI 일괄 처리 기능(`local/main.py`)이 제외되었습니다. 모든 기능은 브라우저 웹 UI를 통해 제공됩니다.

---

## 📁 프로젝트 구조

```
auto_manga_translator/
├── app.py                      # 메인 Gradio 웹 애플리케이션
├── requirements.txt            # Python 의존성 목록
├── README.md                   # 프로젝트 문서
│
├── models/                     # YOLO 모델 파일
│   ├── yolo_manga109_v2023.12.07_n_yv11.pt
│   ├── yolo_manga109_v2023.12.07_s_yv11.pt
│   ├── yolo_manga109_v2023.12.07_m_yv11.pt
│   └── yolo_manga109_v2023.12.07_l_yv11.pt
│
├── utils/                      # 코어 유틸리티 모듈
│   ├── bbox.py                # 웹앱용 텍스트 감지
│   ├── ocr.py                 # 웹앱용 OCR 처리
│   ├── translator.py          # 웹앱용 번역
│   ├── inpaint.py             # 웹앱용 인페인팅
│   └── compositor.py          # 웹앱용 텍스트 합성
│
└── dataset/                    # 테스트 이미지
    ├── test/                   # 테스트 이미지
    └── Yu-Gi-Oh Full Color/    # 예제 만화 데이터
```

### 주요 모듈 설명

- **`app.py`**: Gradio 기반 웹 인터페이스 메인 파일
- **`utils/`**: 웹 애플리케이션에서 사용하는 코어 모듈들
- **`models/`**: 학습된 YOLO 모델 파일
- **`dataset/`**: 테스트 데이터 및 예제 이미지

---

## 📊 주요 성능 지표

### 처리 속도 (예상)

| 단계 | 처리 시간 (이미지당) | 비고 |
|------|-------------------|------|
| 텍스트 감지 | ~0.5-2초 | 모델 크기에 따라 다름 |
| OCR | ~1-3초 | 텍스트 영역 수에 따라 다름 |
| 번역 | ~2-5초 | API 응답 시간 포함 |
| 인페인팅 | ~3-10초 | 이미지 크기 및 복잡도에 따라 다름 |
| 합성 | ~0.5-1초 | 텍스트 렌더링 시간 |

**전체 파이프라인**: 약 7-21초/이미지 (GPU 사용 시)

### 정확도

- **텍스트 감지**: Manga109 데이터셋 기반 파인튜닝으로 높은 정확도
- **OCR**: MangaOCR의 만화 특화 모델로 일본어 인식률 우수
- **번역**: GPT-4/Gemini 2.5 Pro 사용 시 자연스러운 번역 품질

### 지원 형식

- **입력**: PNG, JPG, JPEG
- **출력**: PNG (투명도 지원)

---

## 📜 라이선스 및 출처

### 프로젝트 라이선스

이 프로젝트는 **AGPL-3.0** 라이선스를 따릅니다. 자세한 내용은 [LICENSE](LICENSE) 파일을 참조하세요.

### 사용된 데이터셋 및 모델

#### Manga109s Dataset

- **출처**: [Manga109s Dataset](http://www.manga109.org/)
- **라이선스**: 연구 및 교육 목적으로 사용 가능
- **용도**: YOLO 모델 파인튜닝에 사용

#### 오픈소스 라이브러리

- **YOLO (Ultralytics)**: AGPL-3.0
- **MangaOCR**: MIT License
- **Lama Cleaner**: AGPL-3.0
- **Gradio**: Apache 2.0

### 인용

이 프로젝트에서 사용된 데이터셋이나 모델을 인용할 경우:

```bibtex
@inproceedings{manga109,
  title={Manga109 dataset and creation of metadata},
  author={Aizawa, Kiyoharu and others},
  booktitle={Proceedings of the 1st International Workshop on coMics ANalysis, Processing and Understanding},
  year={2020}
}
```

---

## 🛠️ 트러블슈팅

### 일반적인 문제

#### 1. 모델 로드 실패

**문제**: YOLO 모델을 찾을 수 없음

**해결책**:
- `models/` 디렉토리에 모델 파일이 있는지 확인
- 모델 파일 경로가 올바른지 확인

#### 2. API 키 오류

**문제**: OpenAI 또는 Gemini API 호출 실패

**해결책**:
- `.env` 파일에 API 키가 올바르게 설정되었는지 확인
- API 키의 유효성 확인
- API 사용량 한도 확인

#### 3. 메모리 부족

**문제**: 처리 중 메모리 부족 오류

**해결책**:
- 더 작은 YOLO 모델 사용 (nano 또는 small)
- 이미지 크기 축소
- 배치 크기 감소

#### 4. 인페인팅 품질 저하

**문제**: 인페인팅 결과가 자연스럽지 않음

**해결책**:
- 마스크 확장(Dilation) 크기 조정
- Threshold 값 조정
- 더 큰 이미지 해상도 사용

### 지원

문제가 지속되면 [Issues](https://github.com/your-username/auto_manga_translator/issues)에 문의해주세요.

---

## 📝 참고 사항

- 첫 실행 시 모델 다운로드로 인해 시간이 오래 걸릴 수 있습니다.
- 처리 시간은 이미지 크기와 복잡도에 따라 달라집니다.
- GPU 사용 시 처리 속도가 크게 향상됩니다.
- 대량 처리 시 API 사용량 한도를 고려하세요.

---

## 🤝 기여

프로젝트 개선을 위한 기여를 환영합니다! Pull Request를 보내주시면 검토하겠습니다.

---

**Made with ❤️ for manga translation automation**
