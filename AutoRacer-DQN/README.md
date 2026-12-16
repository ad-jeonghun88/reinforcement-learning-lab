# 🏎️ PyTorch + Pygame 딥 강화학습(Deep RL) 자율주행 레이싱 시뮬레이터

**"PyTorch 딥러닝 신경망(`nn.Module`)과 Pygame 60FPS 그래픽 엔진으로 구현된 실시간 자율주행 딥 강화학습(DQN) 프로젝트!"**

인공지능 자동차가 **7채널 라이다(Lidar) 레이저 센서**를 발사하며 트랙 벽과의 거리를 실시간으로 감지하고, 에포크가 진행됨에 따라 스스로 핸들을 꺾고 드리프트하며 서킷을 완주하는 과정을 화려한 GUI 화면과 실시간 신경망 뉴런 발화(Live NN HUD)로 감상할 수 있습니다.

---

## 🌟 핵심 특징 (Key Highlights)

```
┌───────────────────────────────────────┐ ┌── [ 🧠 AI Neural Brain (DQN) ] ──┐
│             /---\                     │ │ Input(9)       Q-Outputs(5)     │
│            /     \                    │ │  (●) ─── (●) ─── (●) 좌회전      │
│     ______/       \                   │ │  (●) ─── (●) ─── (●) 우회전      │
│    /               \                  │ │  (●) ─── (●) ─── (★) 직진[Gas]   │
│   |    🏎️ ═ ═ ═ ═ ═  |  (7-Lidar Rays)│ │  (●) ─── (●) ─── (●) 감속[Brake] │
│    \               /                  │ │  (●) ─── (●) ─── (●) 타성[Coast] │
│     \______       /                   │ ├─────────────────────────────────┤
│            \_____/                    │ │ Epoch: 150 | Reward: +85.4      │
│  [60 FPS Neon Formula Circuit]        │ │ Laps: 🏁 3 | Epsilon: 0.050     │
└───────────────────────────────────────┘ └─────────────────────────────────┘
```

1. **🏎️ 7채널 라이다(Lidar) 레이저 센서**
   - 차체 전방에서 7개의 레이저 빔이 방사형($-75^\circ \sim +75^\circ$)으로 뻗어나가 벽과의 거리를 실시간 측정
   - 거리에 따라 **초록색(안전) $\rightarrow$ 노란색(주의) $\rightarrow$ 빨간색(충돌 위험)**으로 실시간 변색
2. **🧠 실시간 신경망 뉴런 발화 HUD (Live NN Visualizer)**
   - 화면 우측에 실제 **PyTorch 신경망(Input 9 $\rightarrow$ Hidden 64 $\rightarrow$ Hidden 64 $\rightarrow$ Output 5)**의 노드와 시냅스 연결선이 실시간으로 렌더링됨
   - 센서 입력에 따라 은닉층 뉴런들이 반짝이며 최종 Q-Value와 최적 행동이 결정되는 과정을 직관적으로 관찰 가능
3. **💾 PyTorch 가중치 저장(.pth) 및 Export / Load**
   - 훈련 중 최고 기록 달성 시 `models/best_car_dqn.pth`로 자동 저장
   - 훈련 완료 후 저장된 가중치를 불러와 100% 최적 주행을 감상하거나 배포 가능
4. **🎮 인간 vs AI 레이싱 대결 모드**
   - `H` 키를 눌러 사용자가 직접 방향키(↑, ←, →, ↓)로 자동차를 운전하며 AI와 비교 체험 가능

---

## 🚀 빠른 시작 (Quick Start)

### 1. 패키지 설치 (필요 시)
```bash
pip install -r requirements.txt
```

### 2. 통합 메뉴 실행
```bash
python main.py
```

### 3. 주요 명령어 직접 실행

#### (1) 60FPS Pygame GUI 실시간 훈련 관람
```bash
python main.py --train
```

#### (2) 초고속 백그라운드 훈련 (화면 없이 초스피드로 300 에포크 학습 후 저장)
```bash
python main.py --fast --epochs 300
```

#### (3) 학습된 AI 챔피언 모델로 60FPS 자율주행 감상
```bash
python main.py --play
```

#### (4) 직접 키보드로 운전하기 (인간 운전 모드)
```bash
python main.py --human
```

---

## 🏁 4대 테마 서킷 트랙 (Circuit Presets)

1. **🏎️ Grand Prix Circuit (`grand_prix`)**: F1 스타일 밸런스 정통 서킷 (고속 직선로 + 복합 테크니컬 코너)
2. **⚡ Oval Super Speedway (`oval`)**: 나스카 스타일 초고속 타원형 스피드웨이 (극한의 고속 코너링)
3. **🏙️ Monaco City Chicane (`monaco`)**: 모나코 도심 시케인 서킷 (급격한 직각 코너 & 좁은 도로)
4. **🐉 Dragon Mountain Winding (`mountain`)**: 드래곤 산악 와인딩 서킷 (연속 S자 시케인 & 드리프트 라인)

---

## 🎮 인게임 조작 단축키 (In-Game Controls)

| 키 (Key) | 기능 (Function) |
|---|---|
| **`T`** | **🏁 실시간 서킷 트랙 즉시 변경** (Grand Prix $\to$ Oval $\to$ Monaco $\to$ Mountain) |
| **`SPACE`** | 훈련/주행 일시정지 및 다시 시작 |
| **`1`** | **1x 표준 배속** (60 FPS 실시간 주행 관람) |
| **`2`** | **5x 고속 배속** (빠른 학습 진행) |
| **`3`** | **20x 터보 배속** (초고속 학습) |
| **`H`** | **인간 운전 ↔ AI 자율주행 전환** (방향키 / WASD로 직접 조종) |
| **`S`** | **현재 AI 모델 가중치 즉시 수동 저장** (`models/best_car_dqn.pth`) |
| **`R`** | 에피소드 / 차량 즉시 리셋 |

---

## 🧠 딥 강화학습 (Deep Q-Network) 수학 및 구조

### 1. 상태 공간 (State Space - 9차원)
$$s = [d_{-75^\circ}, d_{-45^\circ}, d_{-20^\circ}, d_{0^\circ}, d_{20^\circ}, d_{45^\circ}, d_{75^\circ}, \text{Speed}, \Delta\theta_{\text{checkpoint}}]$$

### 2. 행동 공간 (Action Space - 5가지 이산 행동)
- `0`: 좌회전 + 가속 (Steer Left & Gas)
- `1`: 우회전 + 가속 (Steer Right & Gas)
- `2`: 직진 가속 (Straight Gas)
- `3`: 감속 / 브레이크 (Brake)
- `4`: 타성 주행 (Coast)

### 3. Double DQN 손실 함수 (Huber Loss)
$$Q_{\text{target}} = r + \gamma \, Q_{\text{target}}\left(s', \arg\max_{a'} Q_{\text{online}}(s', a')\right)$$
$$\text{Loss} = \text{SmoothL1}\left(Q_{\text{online}}(s, a) - Q_{\text{target}}\right)$$

---

## 📁 프로젝트 디렉토리 구조

```
Rein/
├── main.py                    # 통합 실행 런처 및 인터랙티브 메뉴
├── train.py                   # PyTorch DQN 훈련 엔진
├── play.py                    # 학습된 AI 자율주행 및 인간 운전 모드
├── README.md                  # 프로젝트 설명서
├── requirements.txt           # 의존성 패키지 목록 (torch, pygame 등)
├── game/                      # 2D 게임 물리 엔진
│   ├── car.py                 # 자동차 물리, 7채널 라이다 레이캐스팅
│   └── track.py               # 서킷 트랙, 체크포인트 및 충돌 판정
├── models/                    # PyTorch 딥러닝 신경망
│   ├── dqn.py                 # Double DQN 네트워크 및 Replay Buffer
│   └── best_car_dqn.pth       # 저장된 최고 성능 AI 가중치 체크포인트
├── gui/                       # Pygame 60FPS 렌더러
│   ├── renderer.py            # 트랙, 자동차, 라이다 레이저 렌더러
│   └── nn_visualizer.py       # 실시간 신경망 뉴런 발화 HUD 렌더러
└── tests/                     # 단위 테스트
    ├── test_game.py           # 게임 물리 및 트랙 테스트
    └── test_dqn.py            # PyTorch 모델 및 리플레이 버퍼 테스트
```
