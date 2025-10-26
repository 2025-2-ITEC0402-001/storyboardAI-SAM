# StoryboardAI-SAM

## 설치 및 설정 (MacOS 기준)

### 1. Python 가상환경 생성 및 활성화

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. 의존성 설치

```bash
# pip 업그레이드
pip install --upgrade pip

# 기본 의존성 설치
pip install flask pillow numpy

# PyTorch 설치 (CUDA 지원하는 경우)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# PyTorch 설치 (CPU만 사용하는 경우)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# Segment Anything 설치
pip install git+https://github.com/facebookresearch/segment-anything.git
```

### 3. 환경변수 설정

```env
# SAM 모델 설정
SAM_CHECKPOINT=./script/sam_vit_h_4b8939.pth
SAM_MODEL_TYPE=vit_h
# SAM_DEVICE를 비워두면 자동으로 CUDA/CPU를 선택합니다
# SAM_DEVICE=cuda  # GPU 강제 사용
# SAM_DEVICE=cpu   # CPU 강제 사용

# 기타 설정
# FLASK_ENV=development
# FLASK_DEBUG=True
```

### 4. SAM 모델 파일 다운로드

SAM 모델 체크포인트 파일을 다운로드해야 합니다:

```bash
mkdir -p script

cd script

curl -L -o sam_vit_h_4b8939.pth https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth
```

**대안 모델 (더 작은 크기):**

-   ViT-L: `sam_vit_l_0b3195.pth` (약 1.2GB)
-   ViT-B: `sam_vit_b_01ec64.pth` (약 375MB)

다른 모델을 사용하려면 `app.py`의 `SAM_MODEL_TYPE` 환경변수를 수정하세요.

### 5. 프로젝트 구조 확인

설치 후 프로젝트 구조는 다음과 같아야 합니다:

```
storyboardAI-SAM/
├── .venv/                    # Python 가상환경
├── script/
│   └── sam_vit_h_4b8939.pth # SAM 모델 파일
├── app.py                    # Flask 애플리케이션
├── sam_segmenter.py         # SAM 세그멘터 클래스
├── requirements.txt         # 의존성 목록
└── README.md               # 이 파일
```

## 실행 방법

### 1. 애플리케이션 시작

```bash
# 가상환경 활성화 (이미 활성화되어 있지 않다면)
source .venv/bin/activate  # macOS/Linux
# 또는
.venv\Scripts\activate     # Windows

# 애플리케이션 실행
python app.py
```

애플리케이션이 성공적으로 시작되면 다음과 같은 메시지가 표시됩니다:

```
 * Running on all addresses (0.0.0.0)
 * Running on http://127.0.0.1:8000
 * Running on http://[YOUR_IP]:8000
```

### 2. 서비스 상태 확인

브라우저에서 `http://localhost:8000/healthz`로 접속하거나 다음 명령어를 실행하세요:

```bash
curl http://localhost:8000/healthz
```

응답: `{"ok": true}`

## API 사용법

### POST /mask

이미지에서 지정된 좌표를 기반으로 세그멘테이션 마스크를 생성합니다.

**요청 형식:** `multipart/form-data`

**필수 매개변수:**

-   `image`: 이미지 파일
-   `x`, `y`: 세그멘테이션할 좌표 (정수)
    또는
-   `points`: JSON 문자열 형식의 좌표 배열 `[{"x":100,"y":120}, ...]`

**선택 매개변수:**

-   `labels`: 좌표의 레이블 (1=positive, 0=negative)
-   `multimask`: 다중 마스크 출력 여부 (`true`/`false`, 기본값: `true`)
-   `mask_index`: 특정 마스크 인덱스 선택
-   `return`: 응답 형식 (`json`/`png`, 기본값: `json`)
-   `mode`: PNG 모드 (`L`/`RGBA`, 기본값: `L`)

### 사용 예시

**curl을 사용한 예시:**

```bash
# JSON 응답
curl -X POST \
  -F "image=@your_image.jpg" \
  -F "x=100" \
  -F "y=150" \
  http://localhost:8000/mask

# PNG 이미지 응답
curl -X POST \
  -F "image=@your_image.jpg" \
  -F "x=100" \
  -F "y=150" \
  -F "return=png" \
  http://localhost:8000/mask \
  --output mask.png
```

**Python을 사용한 예시:**

```python
import requests

# 이미지 파일과 좌표로 마스크 생성
with open('your_image.jpg', 'rb') as f:
    response = requests.post(
        'http://localhost:8000/mask',
        files={'image': f},
        data={'x': 100, 'y': 150}
    )

result = response.json()
print(f"Score: {result['score']}")
print(f"Bbox: {result['bbox']}")
```

## 환경 변수

다음 환경 변수를 통해 설정을 변경할 수 있습니다:

-   `SAM_CHECKPOINT`: 모델 파일 경로 (기본값: `./script/sam_vit_h_4b8939.pth`)
-   `SAM_MODEL_TYPE`: 모델 타입 (`vit_h`/`vit_l`/`vit_b`, 기본값: `vit_h`)
-   `SAM_DEVICE`: 디바이스 (`cuda`/`cpu`, 기본값: 자동 감지)

**예시:**

```bash
export SAM_MODEL_TYPE=vit_l
export SAM_DEVICE=cpu
python app.py
```

## 문제 해결

### 일반적인 오류

1. **ModuleNotFoundError: No module named 'segment_anything'**

    ```bash
    # 가상환경이 활성화되었는지 확인
    which python
    # segment_anything 재설치
    pip install git+https://github.com/facebookresearch/segment-anything.git
    ```

2. **FileNotFoundError: SAM checkpoint not found**

    ```bash
    # 모델 파일이 올바른 위치에 있는지 확인
    ls -la script/sam_vit_h_4b8939.pth
    # 없다면 4번 단계에서 다시 다운로드
    ```

3. **CUDA 관련 오류**
    ```bash
    # CPU 버전으로 PyTorch 재설치
    pip uninstall torch torchvision
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
    ```

## 참고

-   **GPU 사용**: CUDA가 설치된 시스템에서는 자동으로 GPU를 사용합니다.
-   **더 작은 모델**: 메모리가 제한적인 경우 ViT-B 모델을 사용하세요.
-   **배치 처리**: 여러 요청을 처리할 때는 프로덕션 WSGI 서버 (예: Gunicorn)를 사용하세요.
