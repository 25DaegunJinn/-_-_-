

# GAME CLASSIFIER

**Rust로 직접 구현한 CNN을 활용한 게임 이미지 분류 웹 애플리케이션**

게임 스크린샷을 업로드하면 직접 구현한 합성곱 신경망(CNN)이 이미지를 분석하여 10가지 게임 중 하나로 분류합니다.

- **웹사이트:** https://game-cnn.onrender.com
- **개발 언어:** Rust
- **딥러닝 모델:** CNN (Convolutional Neural Network)
- **웹 프레임워크:** Axum

## 1. 프로젝트 소개

GAME CLASSIFIER는 Rust를 사용하여 CNN의 주요 구성 요소를 직접 구현하고, 이를 웹 애플리케이션으로 연결한 이미지 분류 프로젝트입니다.

기존 딥러닝 프레임워크의 사전 구현 모델을 사용하는 대신, 합성곱 계층부터 역전파, 가중치 갱신, 최적화 알고리즘까지 직접 구현한 신경망을 활용합니다.

사용자는 웹사이트에서 게임 이미지를 업로드할 수 있으며, 모델은 이미지의 특징을 추출하고 각 게임에 대한 예측 확률을 계산합니다.

## 2. 주요 기능

- 게임 이미지 업로드 및 미리보기
- 업로드한 이미지 삭제
- CNN을 활용한 이미지 분류
- 예측된 게임 클래스 표시
- 예측 결과의 신뢰도 시각화
- 10개 클래스별 예측 확률 막대그래프

## 3. 분류 대상

총 10가지 게임을 분류합니다.

| 번호 | 게임 |
|---:|---|
| 0 | Among Us |
| 1 | Apex Legends |
| 2 | Fortnite |
| 3 | Forza Horizon |
| 4 | Free Fire |
| 5 | Genshin Impact |
| 6 | God of War |
| 7 | Minecraft |
| 8 | Roblox |
| 9 | Terraria |

## 4. 데이터셋

**Bingsu/Gameplay_Images**

Hugging Face에 공개된 Gameplay Images 데이터셋을 사용했습니다.

- 전체 이미지: 10,000장
- 클래스 수: 10개
- 클래스별 이미지: 1,000장
- 원본 이미지 크기: 640 × 360
- 원본 이미지 형식: PNG
- 데이터 형식: Parquet
- 데이터 분할: Train 10,000장

이번 프로젝트에서는 데이터셋의 전체 데이터를 사용했습니다.

### 데이터셋 다운로드

Python의 `huggingface_hub` 라이브러리를 이용하여 데이터 파일을 다운로드했습니다.

```python
snapshot_download(
    repo_id="Bingsu/Gameplay_Images",
    repo_type="dataset",
    allow_patterns=["data/*.parquet"],
    max_workers=4,
)
```

### 데이터 출처 및 라이선스

- 데이터셋: [Bingsu/Gameplay_Images](https://huggingface.co/datasets/Bingsu/Gameplay_Images)
- 원본 출처: [Kaggle - Gameplay Images](https://www.kaggle.com/datasets/aditmagotra/gameplay-images)
- 라이선스: CC BY 4.0

데이터셋은 2022년 1월에 업로드되었으므로 이후 게임 업데이트 내용은 포함하지 않을 수 있습니다.

## 5. CNN 모델 구조

직접 구현한 CNN을 사용하며, 전체 모델은 크게 특징 추출부와 분류부로 구성됩니다.

### 전체 구조

```text
Input Image (RGB)
       |
       v
Convolution (3×3, 16 filters)
       |
      ReLU
       |
   MaxPooling
       |
       v
Convolution (3×3, 32 filters)
       |
      ReLU
       |
   MaxPooling
       |
       v
     Flatten
       |
       v
Fully Connected (128)
       |
      ReLU
       |
     Dropout
       |
       v
Fully Connected (10)
       |
       v
Softmax
       |
       v
  Classification
```

### 특징 추출부

두 개의 합성곱 계층을 사용하여 이미지의 특징을 추출합니다.

- 1번째 합성곱 계층: 16개의 필터
- 2번째 합성곱 계층: 32개의 필터
- 필터 크기: 3 × 3
- 활성화 함수: ReLU
- 다운샘플링: 2 × 2 MaxPooling

### 분류부

추출한 특징을 바탕으로 최종 클래스를 예측합니다.

- Flatten: 다차원 특징 맵을 1차원 형태로 변환
- Fully Connected: 128개 뉴런
- ReLU: 비선형성 추가
- Dropout: 과적합 완화
- Fully Connected: 10개 클래스에 대한 출력
- Softmax: 클래스별 예측 확률 계산

## 6. 직접 구현한 기능

외부 딥러닝 프레임워크에 의존하지 않고 신경망의 핵심 구성 요소를 Rust로 구현했습니다.

### 신경망 계층

- Convolution
- MaxPooling
- Flatten
- Affine (Fully Connected)
- ReLU
- Sigmoid
- Softmax
- Batch Normalization
- Dropout

### 학습 및 역전파

- Forward Propagation
- Backpropagation
- Cross Entropy Loss
- 가중치 및 편향 갱신

### 최적화 알고리즘

다음 네 가지 최적화 알고리즘을 구현했습니다.

- SGD
- Momentum
- Adagrad
- Adam

### 추가 구현

- He Initialization
- im2col / col2im
- 학습률 스케줄링
- 모델 가중치 저장 및 불러오기

## 7. 기술 스택

| 구분 | 기술 |
|---|---|
| 프로그래밍 언어 | Rust |
| 신경망 연산 | ndarray |
| 난수 생성 | rand |
| 웹 서버 | Axum |
| 비동기 처리 | Tokio |
| 데이터 직렬화 | Serde |
| 배포 | Render |

## 8. 배포

Render를 통해 웹 애플리케이션을 배포했습니다.

**서비스 주소:** https://game-cnn.onrender.com

## 9. 참고 자료

- [Hugging Face - Gameplay Images Dataset](https://huggingface.co/datasets/Bingsu/Gameplay_Images)
- [Kaggle - Gameplay Images](https://www.kaggle.com/datasets/aditmagotra/gameplay-images)
- [Rust 공식 문서](https://doc.rust-lang.org/)
- [ndarray 문서](https://docs.rs/ndarray/)
- [Axum 문서](https://docs.rs/axum/)

