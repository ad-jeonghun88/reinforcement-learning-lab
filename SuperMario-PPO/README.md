# 🍄 SuperMario-PPO: 1985 NES 슈퍼마리오 브라더스 CNN + PPO 딥 강화학습 시뮬레이터

**"DeepMind Nature CNN(합성곱 신경망)과 PyTorch PPO 딥 강화학습으로 오리지널 슈퍼 마리오 1-1 스테이지를 시각적으로 직접 보고 자율 클리어하는 강화학습 프로젝트!"**

인공지능 마리오가 8장 연속으로 스택된 흑백 모니터 화면($8 \times 84 \times 84$)을 시각적으로 입력받아, 파이프와 낭떠러지를 인식하고 굼바 머리를 밟아 처치하며 깃발(Flagpole)까지 질주하는 과정을 레트로 CRT 화면과 실시간 Vision HUD로 감상할 수 있습니다.

---

## 🌟 핵심 기능 및 기술 요소

```
┌─────────────────────────────────────────────────────────────┐ ┌── [ 🧠 Mario Vision PPO Brain ] ──┐
│                                                             │ │ State: [4 x 84 x 84] (4-Stack) │
│       [ 📺 NES 1985 Super Mario Bros (World 1-1) ]          │ │  [🖼️] [🖼️] [🖼️] [🖼️] (시간흐름) │
│                                                             │ │           │                     │
│                ?   ?   ?                                    │ │           ▼ [Nature CNN 3-Layer]│
│                                                             │ │  Conv2D(32) -> Conv2D(64)       │
│                                           🚩 [Flagpole]     │ │  -> Linear(512) -> [Actor-Critic│
│                                                             │ ├─────────────────────────────────┤
│         🏃 [Mario AI]    🍄 [Goomba]                        │ │ Action Probabilities (확률):    │
│  ═════════════════════════════════════════════════════════  │ │  (★) 우측 달리기 + 점프: 82.4%  │
│                                                             │ │  (●) 단순 우측 이동:     12.1%  │
│                                                             │ │  (●) 제자리 점프:         3.5%  │
│                                                             │ ├─────────────────────────────────┤
│                                                             │ │ 이동 거리(X Pos):  2,450 px     │
│                                                             │ │ 진행도(Progress):  78.5% (파이프)│
│                                                             │ │ 현재 보상:         +1,820.0     │
│                                                             │ ├─────────────────────────────────┤
│                                                             │ │ [Hotkeys] [SPACE] [1/2/3] [H]   │
└─────────────────────────────────────────────────────────────┘ └─────────────────────────────────┘
```

1. **👀 8-Frame Stack 시각 입력 전처리**
   - $240 \times 256$ RGB 화면 $\to$ $84 \times 84$ 흑백 프레임 8장을 겹쳐 마리오 및 굼바의 이동 속도와 궤적을 1개의 텐서로 인지
2. **🧠 DeepMind Nature CNN (3개 Conv2D 레이어)**
   - 블록 모서리, 파이프, 적의 형태를 시각적으로 특징 추출하여 512차원 잠재 공간으로 압축
   - PPO Actor-Critic 신경망으로 8가지 조이패드 버튼(우측 걷기, 점프, 대시, 대시점프, 좌측 이동 등)의 최적 확률 계산
3. **📺 60 FPS 레트로 CRT 디스플레이 & Vision HUD**
   - 좌측에 4:3 비율의 레트로 스캔라인 게임 화면 렌더링
   - 우측 패널에 마리오의 8개 눈(8-Frame Stack)과 조이패드 확률 바 그래프 실시간 렌더링
4. **🎮 인간 수동 조이패드 플레이 모드**
   - `H` 키를 눌러 키보드 방향키와 `Z`(점프), `X`(대시)로 직접 1-1 스테이지를 플레이 가능

---

## 🚀 빠른 시작 (Quick Start)

```bash
# 1. 폴더 이동
cd SuperMario-PPO

# 2. 패키지 설치 (필요 시 1회 실행)
pip install -r requirements.txt

# 3. 60 FPS 챔피언 마리오 자율 플레이 감상 (play.py)
python play.py

# 4. 실시간 GUI CNN PPO 훈련 (train.py)
python train.py

# 5. 초고속 백그라운드 무화면 훈련 (300 에포크)
python train.py --headless --epochs 300

# 6. 키보드로 직접 플레이하기 (인간 모드)
python play.py --human

# 7. 통합 메뉴 런처
python main.py
```

### 멀티 마리오와 같은 게임 환경

싱글 마리오는 `SuperMario-MultiPPO` 와 **같은 게임 엔진 · 보상 · 행동**으로 학습합니다. 그래서 두 프로젝트의 학습 결과를 같은 기준으로 비교할 수 있습니다.

- `env/mario_env.py`, `env/actions.py`, `env/wrappers.py` 는 멀티 마리오와 같은 파일입니다. 한쪽을 고치면 다른 쪽에도 복사해야 하며, `tests/test_env.py` 가 두 파일이 같은지 검사합니다.
- 스테이지: `--stage 1-1 | 1-2 | 1-3 | 1-4 | all`
- Frame Skip: 행동 1번을 NES 4프레임 동안 반복합니다 (`--frame-skip`, 기본 4). 재생할 때도 학습할 때와 같은 값을 쓰세요.
- 보상과 점프 물리는 멀티 마리오와 같습니다. 근거는 레포 루트의 `REWARD_ENGINEERING_HISTORY.txt` 와 `env/mario_env.py` 상단 상수 주석에 있습니다.
- **기존 모델 호환 불가**: 행동이 6개에서 8개로 늘어 이전에 학습한 `models/*.pth` 는 불러올 수 없습니다. `play.py` 는 로드 실패를 알리고 멈추므로, `python train.py` 로 새로 학습하세요.

```bash
# 1-3 스테이지를 멀티 마리오와 같은 환경으로 학습
python train.py --stage 1-3 --frame-skip 4
```

### 실제 NES 게임으로 학습 (`--nes`)

자체 엔진 대신 실제 NES 슈퍼마리오(`gym-super-mario-bros`, `nes-py`)로 학습 · 재생합니다. 상태(8×84×84), 행동(8개), Frame Skip 은 자체 엔진과 같습니다.

- 한 번에 한 스테이지만 (`--stage 1-1 | 1-2 | 1-3 | 1-4`, `all` 불가)
- 보상은 게임이 알려 주는 값(x · y 위치, 생명, 상태, 깃발)으로 옮길 수 있는 것만 씁니다: 새 최고 x 진행, 속도 보상, 정체 비용, 지면 주행 보상(y 가 그대로면 지면으로 판단), 버섯 +150, 큰 마리오 피격 −50, 게임 점수 증가 1점당 +0.5 (굼바 밟기 +50, 코인 +100), 사망 · 정체(7초) −500, 클리어 +150 / +300
- 구덩이 넘기 · 굼바 지나치기 · 밟기 · 토관 · 블록 보상과 장애물 근처 점프 비용은 없습니다 (게임 안 물체 위치를 알 수 없음)
- 자체 엔진으로 학습한 모델과 화면이 달라 서로 바꿔 쓰지 않습니다
- 점프 행동을 계속 골라도 다시 뛸 수 있도록, A 를 누른 채 착지하면 그 한 프레임만 A 를 뗍니다 (원작은 A 를 다시 눌러야 뜀). `train.nes_auto_release_jump: false` 로 끕니다. 이 설정을 바꾸면 행동의 의미가 달라지므로 처음부터 다시 학습합니다

```bash
python train.py --nes --stage 1-1 --epochs 6000 --save models/best_mario_nes_11.pth
python play.py --nes --stage 1-1 --model models/best_mario_nes_11.pth
```

### 설정 파일 (`config.yaml`)

학습 · PPO · 실제 NES 보상 값은 `config.yaml` 에 모여 있습니다. 실험할 때는 이 파일만 고치면 됩니다.

- `train`: 스테이지, 판 수, Frame Skip, 실제 게임 여부(`nes`), 화면 끄기, 저장 경로, 학습 시작 단계 수, 스냅샷 간격 · 폴더, 착지 시 A 자동 떼기(`nes_auto_release_jump`)
- `ppo`: 학습률, 할인율, GAE λ, 클립 범위, 반복 수, 배치 크기, 보상 배율, 가치 · 탐색 가중치, 기울기 상한
- 실제 NES 게임 보상 값은 `env/nes_reward.yaml` 에 있습니다 (멀티 마리오와 같은 파일)
- 명령줄 인자(`--stage`, `--epochs`, `--lr`, `--save`, `--headless`, `--frame-skip`, `--nes`)를 주면 파일 값보다 우선합니다
- 다른 설정 파일: `python train.py --config my_config.yaml`
- 자체 엔진 보상 상수는 멀티 마리오와 같은 파일(`env/mario_env.py`)에 있어 여기에 없습니다

### 학습 단계별 모델 · 영상 (`record_videos.py`)

학습 중 `train.snapshot_every`(기본 500)판마다 모델을 따로 저장합니다. 학습 시작 전(0판) 모델도 저장합니다.

- 저장 위치: `train.snapshot_dir`, 비우면 `models/snapshots/<save 파일 이름>/ep_00000.pth`, `ep_00500.pth` …
- 명령줄: `--snapshot-every 500 --snapshot-dir <폴더>` (0 이면 끄기)

저장된 모델마다 한 판씩 플레이해 MP4 로 만듭니다 (ffmpeg 필요). 화면 위에 학습한 판 수 · 결과가 표시되고, 모든 모델이 같은 무작위 시드로 행동을 뽑아 공정하게 비교됩니다.

```bash
python train.py --nes --stage 1-1 --epochs 6000 --save models/best_mario_nes_11.pth
python record_videos.py --snapshot-dir models/snapshots/best_mario_nes_11 --nes --concat
# -> recordings/best_mario_nes_11/ep_00000.mp4, ep_00500.mp4, ..., all.mp4 (전부 이은 영상)
```

멀티 학습기 스냅샷(`upd_XXXX.pth`, 업데이트 횟수)도 같은 명령으로 영상을 만듭니다. 화면 위에 "after N updates" 로 표시됩니다.

```bash
python record_videos.py --snapshot-dir ../SuperMario-MultiPPO/models/snapshots_multi_nes_11 --nes --concat
```

- `--episodes N`: 모델마다 N판 녹화, `--deterministic`: 가장 확률 높은 행동만, `--seed`: 무작위 시드

---

## 🎮 인게임 조작 키

| 키 (Key) | 기능 (Function) |
|---|---|
| **`SPACE`** | 게임/훈련 일시정지 및 다시 시작 |
| **`1 / 2 / 3`** | 1x(표준) / 5x(고속) / 20x(초고속) 배속 조절 |
| **`H`** | 수동 조이패드 플레이 ↔ AI 자율 플레이 전환 |
| **`방향키 (←, →)`** | 좌 / 우 이동 |
| **`Z` 또는 `SPACE`** | 점프 (NES Button A) |
| **`X`** | 대시 / 가속 달리기 (NES Button B) |
| **`S`** | 챔피언 마리오 모델 즉시 수동 저장 |
| **`R`** | 스테이지 즉시 리셋 |
