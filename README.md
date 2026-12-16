# 🧠 Reinforcement Learning Lab (PyTorch + Pygame)

PyTorch와 Pygame 60FPS 그래픽 엔진으로 직접 구현하고 학습한 **딥 강화학습(Deep RL) 프로젝트 4종**과 **Engineering Week 발표 자료·보상 엔지니어링 기록**을 담은 저장소입니다.

---

## 📦 프로젝트 구성

| 프로젝트 | 알고리즘 / 모델 | 상태 입력 (State) | 행동 공간 (Action) | 핵심 특징 |
| :--- | :--- | :--- | :--- | :--- |
| **[AutoRacer-DQN](./AutoRacer-DQN/README.md)** | Double DQN (`10→64→64→5`) | 10D (7-Lidar + 속도 + 전방 2-CP 각도) | 5개 이산 행동 | 7개 서킷(좁은 90° 직각 코너 포함) × 정/역주행 14코스 + 랜덤 서킷 **18/18 100% 완주**, 실시간 신경망 HUD, 내장 MP4 녹화 |
| **[SuperMario-PPO](./SuperMario-PPO/README.md)** | PPO + Nature CNN | `8×84×84` 흑백 8-Frame Stack | 8개 NES 조이패드 | 단일 대형 레트로 CRT 화면 + 8-Frame Vision HUD & 행동 확률 바 |
| **[SuperMario-MultiPPO](./SuperMario-MultiPPO/README.md)** | Vectorized PPO + Shared CNN | 8개 병렬 환경 배치 텐서 | 8개 NES 조이패드 | 2×4 8분할 4-스테이지(`1-1`, `1-2`, `1-3 하늘다리`, `1-4 쿠파 성`) 동시 병렬 학습, Frame Skip 4, 내장 MP4 녹화 |
| **[Survivor-PPO](./Survivor-PPO/README.md)** | PPO + 3단 LayerNorm MLP | 64D (360° 몬스터/보석 레이더 + 내부상태) | 9개 이동 방향 | 3종 자동 무기, 몬스터 군집, PBRS 경험치 보석 유도 보상 |

---

## 🛠️ 사전 요구사항 & 설치 방법

### 1. 권장 환경
- **Python**: `3.10` ~ `3.12` (PyTorch + Pygame 호환)
- **OS**: macOS (Apple Silicon / Intel), Linux, Windows
- **선택 사항 (`ffmpeg`)**: 시뮬레이터 내장 MP4 원클릭 녹화(`C` 키 / `● REC` 버튼) 사용 시 필요

### 2. 저장소 클론 및 가상환경 생성
```bash
git clone https://github.com/ad-jeonghun88/reinforcement-learning-lab.git
cd reinforcement-learning-lab

# 가상환경 생성
python3 -m venv .venv

# 가상환경 활성화 (macOS / Linux)
source .venv/bin/activate

# 가상환경 활성화 (Windows PowerShell)
# .venv\Scripts\Activate.ps1
```

### 3. Python 패키지 설치
루트 통합 `requirements.txt` 한 번으로 4개 프로젝트와 발표 자료 스크립트 의존성을 모두 설치할 수 있습니다:
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

> 개별 프로젝트만 따로 설치하고 싶다면 각 폴더 내부의 `requirements.txt`를 사용해도 됩니다.
> (예: `pip install -r AutoRacer-DQN/requirements.txt`)

### 4. 내장 MP4 영상 녹화용 `ffmpeg` 설치 (선택)
- **macOS (Homebrew)**:
  ```bash
  brew install ffmpeg
  ```
- **Ubuntu / Debian**:
  ```bash
  sudo apt update && sudo apt install -y ffmpeg
  ```
- **Windows (winget)**:
  ```powershell
  winget install Gyan.FFmpeg
  ```

---

## 🚀 프로젝트별 빠른 실행

### 1) AutoRacer-DQN (18/18 챔피언 자율주행)
```bash
cd AutoRacer-DQN

# 18/18 챔피언 모델 전 코스 원테이크 60FPS 쇼케이스 (--record 추가 시 MP4 자동 저장)
python3 play.py --showcase --tracks all --reverse --laps-per-track 1 --random-count 2

# 좁은 90° 직각 코너(narrow90) 단독 시연 (H 키로 수동 운전 가능)
python3 play.py --track narrow90

# 멀티트랙(14개 정/역주행 + 랜덤 서킷) 실시간 GUI 학습
python3 train.py --tracks narrow90,monaco,grand_prix,oval,mountain,hairpin,chicane --reverse --random-tracks --epochs 600 --max-laps 3 --speed 1

# 통합 인터랙티브 메뉴
python3 main.py
```

### 2) SuperMario-MultiPPO (8분할 4-스테이지 병렬 PPO)
```bash
cd SuperMario-MultiPPO

# 8분할 4-스테이지(1-1, 1-2, 1-3 하늘다리, 1-4 쿠파 성) 실시간 병렬 학습
python3 train.py --stage all --num_envs 8 --frame-skip 4 --updates 400 --speed 1

# 단일 대형 화면 시연 (우측 8-Frame Stack Vision HUD + 조이패드 행동 확률 바)
python3 play.py --stage 1-1 --model models/champion_multi_mario.pth

# 8분할 멀티 화면 시연
python3 play.py --multi --stage all --model models/champion_multi_mario.pth
```

### 3) SuperMario-PPO (단일 화면 PPO)
```bash
cd SuperMario-PPO
python3 play.py --stage 1-1
```

### 4) Survivor-PPO (360° 탄막 뱀파이어 서바이벌)
```bash
cd Survivor-PPO
python3 play.py
```

---

## ⌨️ GUI 조작 단축키 & 내장 MP4 녹화 (한/영 입력기 무관)

| 단축키 | 기능 |
| :--- | :--- |
| **`C`** 또는 우측 상단 **`● REC` 클릭** | 60FPS H.264 MP4 녹화 시작 / 저장 (`recordings/` 폴더) |
| **`1` / `2` / `3`** | **1x** (60FPS) / **5x** / **20x** 실배속 전환 (프레임 스킵) |
| **`SPACE`** | 일시정지 / 재개 |
| **`H`** | AI 자율 주행 ↔ 인간 수동 조작 전환 |
| **`T` / `V` / `N`** | *(AutoRacer)* 다음 트랙 / 정·역주행 전환 / 랜덤 서킷 생성 |
| **`S`** | 현재 모델 체크포인트(`.pth`) 즉시 수동 저장 |
| **`R`** | 현재 에피소드 / 환경 즉시 리셋 |

---

## 🧪 단위 테스트 실행

```bash
# AutoRacer-DQN (9 tests)
cd AutoRacer-DQN && python3 -m unittest discover -v tests

# SuperMario-MultiPPO (5 tests)
cd ../SuperMario-MultiPPO && python3 -m unittest discover -v tests

# SuperMario-PPO
cd ../SuperMario-PPO && python3 -m unittest discover -v tests

# Survivor-PPO
cd ../Survivor-PPO && python3 -m unittest discover -v tests
```

---

## 📊 발표 자료 및 보상 엔지니어링 문서

- **[REWARD_ENGINEERING_HISTORY.txt](./REWARD_ENGINEERING_HISTORY.txt)**: AutoRacer-DQN 및 SuperMario-MultiPPO의 보상 해킹 극복과 버전별 보상/패널티 변경 이력
- **[PRESENTATION_SCRIPT.md](./PRESENTATION_SCRIPT.md)**: Engineering Week 20분 발표 대본 및 타임라인
- **[Reinforcement_Learning_Engineering_Week.pptx](./Reinforcement_Learning_Engineering_Week.pptx)**: 17장 발표 슬라이드 (`python3 generate_presentation.py`로 재생성 가능)
