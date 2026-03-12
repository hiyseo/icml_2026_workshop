# ICML Workshop Experiments

딥러닝 실험을 위한 프로젝트 템플릿입니다. Hydra, Weights & Biases, tmux를 활용합니다.

## 프로젝트 구조

```
icml_workshop/
├── configs/              # Hydra 설정 파일들
│   ├── config.yaml      # 메인 설정 파일
│   ├── model/           # 모델 설정
│   ├── data/            # 데이터 설정
│   └── experiment/      # 실험 설정
├── data/                # 데이터 디렉토리
├── models/              # 모델 정의
├── utils/               # 유틸리티 함수들
├── scripts/             # 실험 스크립트들
├── train.py             # 메인 학습 스크립트
├── requirements.txt     # 의존성 패키지
└── run_experiments.sh   # tmux 기반 실험 실행 스크립트
```

## 설치

```bash
# 가상환경 생성 (선택사항)
python -m venv venv
source venv/bin/activate

# 패키지 설치
pip install -r requirements.txt
```

## 사용법

### 1. 단일 실험 실행

```bash
python train.py
```

### 2. Hydra로 설정 변경

```bash
python train.py model.learning_rate=0.001 data.batch_size=64
```

### 3. tmux로 여러 실험 병렬 실행

```bash
bash scripts/run_experiments.sh
```

### 4. GPU 확인

```bash
nvidia-smi
```

## Weights & Biases

실험 결과는 자동으로 wandb에 로깅됩니다. 첫 실행 시 wandb 계정 연동이 필요합니다:

```bash
wandb login
```

## Hydra 설정

설정 파일은 `configs/` 폴더에 있습니다. 실험별 설정은 `configs/experiment/`에 추가하세요.

## tmux 사용법

```bash
# 세션 시작
tmux new -s experiments

# 세션 나가기 (백그라운드 실행)
Ctrl+b, d

# 세션 재접속
tmux attach -t experiments

# 세션 목록
tmux ls

# 세션 종료
tmux kill-session -t experiments
```
