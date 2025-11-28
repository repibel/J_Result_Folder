# 🩻 X-Ray Spine Analysis API: Project.md

이 문서는 척추 X-Ray 이미지 분석 API 프로젝트의 전체 구조, 코드 작동 방식, 그리고 각 파일의 역할을 기술합니다.

---

## 1. 프로젝트 개요 (Project Overview)

이 프로젝트는 FastAPI를 기반으로 구축된 딥러닝 기반의 척추 X-Ray 분석 API입니다. 사용자가 척추 X-Ray 이미지를 업로드하면, API는 다음의 분석 결과를 제공합니다.

- **척추 분절 (Spine Segmentation)**: 이미지에서 각 척추뼈의 위치와 모양을 식별합니다.
- **콥 각도 (Cobb Angle) 자동 계산**: 척추 측만증의 정도를 나타내는 콥 각도를 자동으로 측정합니다.
- **촬영 뷰 자동 분류 (View Classification)**: 이미지가 정면(Frontal)인지 측면(Lateral)인지 자동으로 판별하여, 각 뷰에 최적화된 분석 파라미터를 적용합니다.
- **전후 비교 (Before & After Comparison)**: 두 개의 다른 시점 이미지를 비교하여 척추 상태의 변화를 시각적으로 제공합니다.

### 1.1. 기술 스택

- **Backend**: FastAPI
- **Deep Learning**: PyTorch
- **AI Models**:
    - **Segmentation**: Custom U-Net 기반 모델 (`Modified2DUNet`)
    - **Classification**: ResNet-18 기반 전이 학습 모델
- **Image Processing**: OpenCV, Pillow
- **Configuration**: Pydantic

### 1.2. 핵심 작동 흐름

1.  **API 요청**: 클라이언트가 이미지 파일을 포함하여 특정 엔드포인트(예: `/api/segmentation/spine/image`)로 POST 요청을 보냅니다.
2.  **이미지 수신 및 처리**: FastAPI는 업로드된 파일을 수신하고 `read_image_from_upload_file` 함수를 통해 이미지 유효성을 검사하고 NumPy 배열로 변환합니다.
3.  **뷰 타입 분류**: `ViewClassifierModel` (ResNet-18)이 이미지를 분석하여 'frontal' 또는 'lateral'로 분류합니다.
4.  **동적 파라미터 선택**: 분류된 뷰 타입에 따라 `config.py`에 정의된 후처리 파라미터(노이즈 제거 민감도 등) 세트를 선택합니다.
5.  **척추 분절 추론**: `VertebraSegmentationModel` (`Modified2DUNet`)이 다음 단계를 수행합니다.
    a.  **전처리 (`preprocess_spine_image`)**: 이미지 대비(CLAHE) 및 선명도(Unsharp Masking)를 향상시키고, 모델 입력 크기에 맞게 리사이즈 및 패딩합니다.
    b.  **추론 (`inference`)**: U-Net 모델을 통해 픽셀 단위의 분할 마스크를 생성합니다.
    c.  **후처리 (`postprocess_spine_mask_output`)**: 모델 출력에서 노이즈를 제거하고, 연결 요소 분석 및 형태/면적 기반 필터링을 통해 유의미한 척추뼈만 식별합니다.
6.  **콥 각도 계산**: `calculate_cobb_angle` 함수가 식별된 척추뼈들의 각도를 모두 계산하여 가장 큰 각도를 콥 각도로 결정합니다.
7.  **결과 반환**:
    -   `/image` 엔드포인트: 분석 결과(분할 마스크, 콥 각도 선)가 오버레이된 이미지를 반환합니다.
    -   `/json` 엔드포인트: 분석 데이터(콥 각도, 척추뼈 개수 등)를 JSON 형식으로 반환합니다.

---

## 2. 파일별 상세 설명 (File-by-File Description)

### 2.1. 애플리케이션 진입점 및 설정

-   **`src/main.py`**
    -   **역할**: FastAPI 애플리케이션의 메인 진입점.
    -   **작동 방식**: `app.core.settings.create_app()` 함수를 호출하여 FastAPI 앱 인스턴스를 생성하고 실행합니다.

-   **`src/app/core/settings.py`**
    -   **역할**: 애플리케이션 초기화 및 상태 관리.
    -   **작동 방식**: `create_app` 함수가 FastAPI 앱을 생성합니다. 앱 시작 시(`lifespan` 컨텍스트 관리자), `config.py`의 `Settings`를 로드하고, 이 설정을 기반으로 `VertebraSegmentationModel`과 `ViewClassifierModel`을 초기화하여 `app.state`에 저장합니다. 이를 통해 API 라우터에서 모델과 설정을 공유할 수 있습니다.

-   **`src/app/core/config.py`**
    -   **역할**: 모든 설정을 중앙에서 관리.
    -   **작동 방식**: `pydantic-settings`를 사용하여 `.env` 파일과 클래스 변수로부터 설정을 로드합니다. 모델 가중치 경로, 허용 파일 확장자, 그리고 가장 중요하게는 **정면(frontal)과 측면(lateral) 뷰에 대한 각기 다른 후처리 파라미터**(`MIN_AREA_THRESHOLD_RATIO`, `MIN_ABSOLUTE_AREA`, `SOLDIER_THRESHOLD`)를 정의합니다. `get_model_analysis_parameters` 메서드를 통해 뷰 타입에 맞는 파라미터 딕셔너리를 동적으로 반환합니다.

### 2.2. API 라우트 (Routes)

-   **`src/app/routes/segmentation.py`**
    -   **역할**: 핵심 분석 API 엔드포인트를 정의.
    -   **엔드포인트**:
        -   `POST /spine/image`: 이미지 업로드 시, 뷰 분류 -> 분절 -> 콥 각도 계산을 수행하고, 결과가 오버레이된 이미지를 반환합니다.
        -   `POST /spine/json`: 위와 동일한 분석 후, 결과 데이터를 JSON으로 반환합니다.
        -   `POST /spine/comparison`: 두 개의 이미지(전/후)를 받아 각각 분석하고, `vertebra_comparison.py`의 `run_comparison`을 호출하여 정렬된 비교 이미지를 생성하여 반환합니다.

-   **`src/app/routes/admin.py`**
    -   **역할**: 관리자용 유틸리티 엔드포인트.
    -   **엔드포인트**:
        -   `POST /reload-config`: 서버 재시작 없이 `.env` 파일로부터 설정을 다시 로드하여 `app.state.settings`를 갱신합니다.

### 2.3. 서비스 계층 (Services)

-   **`src/app/services/vertebra_comparison.py`**
    -   **역할**: 두 척추 이미지의 비교 로직을 담당.
    -   **작동 방식**: `run_comparison` 함수가 주 로직을 수행합니다. 두 이미지에 대해 각각 분절 모델 추론을 실행하고, `get_spine_center`로 각 이미지의 척추 중심을 계산합니다. 그 후 `overlay_images` 함수를 통해 'after' 이미지를 'before' 이미지의 척추 중심에 맞춰 정렬하고, 반투명하게 오버레이하여 시각적인 비교 이미지를 생성합니다.

### 2.4. AI 모델 및 네트워크

-   **`src/app/ai/models/view_classifier.py`**
    -   **역할**: X-Ray 이미지의 촬영 뷰(정면/측면)를 분류하는 모델.
    -   **작동 방식**: `ResNet18` 아키텍처를 기반으로 전이 학습된 모델입니다. `__init__`에서 모델 구조를 로드하고, 최종 레이어를 2개의 클래스(frontal, lateral) 분류에 맞게 수정한 뒤, 학습된 가중치(`weights/view_classifier.pth`)를 로드합니다. `predict_view_type_from_numpy` 메서드가 이미지를 받아 클래스 이름을 문자열로 반환합니다.

-   **`src/app/ai/models/segmentation/model.py`**
    -   **역할**: 척추 분절을 수행하는 핵심 모델 클래스.
    -   **작동 방식**: `VertebraSegmentationModel` 클래스가 전체 분절 파이프라인을 캡슐화합니다.
        -   `__init__`: `Modified2DUNet` 모델을 초기화하고 가중치(`weights/best_segmentation_model.pth`)를 로드합니다.
        -   `inference`: 이미지 전처리, 모델 추론, 결과 후처리를 순차적으로 실행하고, 최종적으로 이미지, 개별 마스크 리스트, 콥 각도 등을 반환합니다.
        -   `overlay_mask_image`: 추론 결과를 원본 이미지 위에 시각화하여(마스크, 경계 상자, 콥 각도 선), 분석된 이미지를 생성합니다.

-   **`src/app/ai/models/segmentation/network/modified_unet.py`**
    -   **역할**: 척추 분절을 위한 U-Net 기반의 딥러닝 네트워크 아키텍처.
    -   **작동 방식**: 일반적인 U-Net 구조(인코더-디코더와 스킵 연결)를 따릅니다. 첫 레이어로 `CoordConv2d`를 사용하여 모델이 픽셀의 공간적 좌표를 명시적으로 학습하도록 하여 분할 정확도를 높입니다.

-   **`src/app/ai/models/segmentation/network/coord_net.py`**
    -   **역할**: `CoordConv` 레이어를 구현.
    -   **작동 방식**: 기존 컨볼루션 레이어에 입력 텐서의 x, y 좌표 정보를 채널로 추가하여, 모델이 위치에 대한 정보를 더 잘 활용할 수 있도록 돕습니다.

### 2.5. 유틸리티 (Utils)

-   **`src/app/ai/utils/image_process.py`**
    -   **역할**: 이미지 전처리와 후처리의 핵심 로직을 담당.
    -   **주요 함수**:
        -   `enhance_spine_image`: CLAHE와 Unsharp Masking을 적용하여 이미지의 대비와 선명도를 향상시킵니다.
        -   `preprocess_spine_image`: 이미지를 모델 입력 크기(1024x512)로 변환하고 정규화합니다.
        -   `postprocess_spine_mask_output`: 모델의 원시 출력을 받아, **동적 임계값 필터링**(면적 비율, 절대 면적 기준)과 **형태 기반 필터링**(견고성, solidity)을 적용하여 노이즈를 정교하게 제거하고 최종 척추뼈 마스크를 추출합니다. 이 함수의 파라미터들이 `config.py`에서 뷰 타입별로 관리됩니다.

-   **`src/app/ai/utils/math_utils.py`**
    -   **역할**: 콥 각도 계산과 관련된 모든 수학적 연산을 담당.
    -   **주요 함수**:
        -   `calculate_cobb_angle`: 정렬된 척추 마스크 목록을 받아, 모든 가능한 척추 쌍의 기울기를 비교하여 가장 큰 각도를 형성하는 쌍(콥 각도)을 찾습니다.
        -   `get_endplate_angles`: 척추의 회전된 경계 상자로부터 상/하단 끝판(endplate)의 각도를 계산합니다.
        -   `get_line_intersection`: 두 선의 교차점을 계산합니다.

-   **`src/app/ai/utils/cv_utils.py`**
    -   **역할**: OpenCV를 사용한 시각화 유틸리티.
    -   **주요 함수**:
        -   `draw_angle`: 콥 각도를 나타내는 두 선과 각도 값, 그리고 이해를 돕기 위한 확대된 미니맵을 이미지에 그립니다.

-   **`src/app/ai/utils/io_utils.py`**
    -   **역할**: 파일 입출력, 특히 DICOM 파일 처리를 담당.
    -   **주요 함수**:
        -   `read_dicom_image`: DICOM 이미지 바이트를 NumPy 배열로 변환합니다.

### 2.6. 데이터 스키마 (Schemas)

-   **`src/app/schemas/vertebra.py`**
    -   **역할**: 분석된 척추뼈 하나의 정보를 담는 데이터 구조를 정의.
    -   **작동 방식**: `pydantic.BaseModel`을 사용하여 `VertebraMask` 클래스를 정의합니다. 이 클래스는 분할된 마스크(NumPy 배열), 면적, 다양한 종류의 경계 상자, 중심점 등 척추뼈에 대한 모든 속성을 체계적으로 관리합니다.

### 2.7. 테스트 및 학습 스크립트

-   **`test_segmentation.py`**
    -   **역할**: 분절 API 엔드포인트에 대한 통합 테스트.
    -   **작동 방식**: `httpx`를 사용하여 비동기적으로 로컬 서버의 API에 이미지 파일을 전송하고, 반환된 결과 이미지를 저장하여 API가 정상 작동하는지 확인합니다.

-   **`test_view_classifier.py`**
    -   **역할**: 뷰 분류 모델의 성능을 테스트하는 스크립트.
    -   **작동 방식**: 테스트 이미지들을 모델에 직접 입력하여 예측된 뷰와 실제 뷰(파일 이름 기반)를 비교하고 정확도를 계산합니다.

-   **`train_view_classifier.py`**
    -   **역할**: 뷰 분류 모델(`view_classifier.pth`)을 학습시키는 스크립트.
    -   **작동 방식**: `data` 폴더의 이미지들을 `train`/`val`로 나누고, 데이터 증강을 적용하여 `ResNet-18` 모델을 학습시킵니다. 검증 세트에서 가장 높은 정확도를 보인 모델을 저장합니다.

---

## 3. 예상 결과 (Expected Results)

-   **API 호출**: `/api/segmentation/spine/image`에 정면 척추 X-Ray 이미지를 전송하면, 정면 뷰에 맞는 `config`의 파라미터(`FRONTAL_*`)가 적용되어 후처리가 수행되고, 분절된 척추뼈들과 콥 각도가 그려진 JPEG 이미지가 반환됩니다.
-   **분석 정확도**: 전/후처리 및 뷰 타입별 동적 파라미터 적용을 통해, 다양한 품질의 이미지에서도 노이즈를 최소화하고 안정적으로 척추를 분절하며, 높은 정확도의 콥 각도를 제공할 것으로 기대됩니다.
-   **비교 기능**: `/api/segmentation/spine/comparison`에 두 이미지를 전송하면, 두 이미지의 척추 분절 결과가 척추 중심을 기준으로 정렬되어 오버레이된 이미지가 반환되어, 치료 전후의 변화를 직관적으로 파악할 수 있습니다.
