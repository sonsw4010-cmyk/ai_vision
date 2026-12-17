# AI Vision — Machine Vision & Pose Action Recognition

컴퓨터 비전 기반 **머신비전 검사(`subject9_machinevision`)**와 **YOLO Pose + RandomForest 기반 실시간 멀티퍼슨 행동 분류(`subject10_pose_action`)** 실습 및 모델 실험을 정리한 리포지토리입니다.

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?logo=opencv&logoColor=white)
![YOLO](https://img.shields.io/badge/Ultralytics_YOLO-00FFFF?logo=yolo&logoColor=black)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)

---

## 1. 구성 프로젝트

### ① `subject9_machinevision` — 머신비전 이미지 분석
- OpenCV 기반 영상 전처리, 객체 검출 및 품질 검사 파이프라인 실습

### ② `subject10_pose_action` — 실시간 자세 추정 및 행동 분류
- **Pose Estimation:** YOLO Pose 모델로 인물별 스켈레톤 키포인트 추출
- **Feature Engineering & 분류:** 추출한 관절 좌표를 특징 벡터로 변환 후 **RandomForest** 분류기로 행동(Action) 예측 (`rf_action_baseline.joblib`, `rf_action_motion_capture.joblib`)
- **실시간 & 다중 인원 확장:** Subject Split 검증(`day05`), 베이스라인 학습(`day06`), 실시간 추론(`day07`), 멀티퍼슨 추적(`day08`), 모션 캡처 데이터셋 평가까지 단계별 구성

---

## 2. 디렉토리 구조

```text
ai_vision/
├── subject9_machinevision/     # 머신비전 검사 실습
└── subject10_pose_action/      # 자세 추정 + 행동 분류 파이프라인
    ├── configs/                # 클래스 정의 및 단계별 실험 설정 JSON/CSV
    ├── artifacts/              # 학습된 RandomForest 모델(.joblib) 및 평가 결과
    ├── data/                   # COCO8-Pose 등 학습·검증 데이터
    └── README.md               # 세부 실험 가이드
```

---

## 3. 핵심 포인트

- **설정 기반 실험 관리:** 단계별 파라미터(`day05` ~ `day08`, `motion_capture`)를 JSON/CSV 설정 파일로 분리해 재현성을 확보했습니다.
- **산출물 관리:** 학습된 모델(`.joblib`), 피처 컬럼 목록(`rf_feature_columns.json`), 평가 요약(`evaluation_summary.json`)을 체계적으로 아카이빙했습니다.
