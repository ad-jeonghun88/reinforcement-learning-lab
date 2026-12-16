# 🧠 Reinforcement Learning Lab (PyTorch + Pygame)

PyTorch와 Pygame 60FPS 그래픽 엔진으로 직접 구현하고 학습한 **딥 강화학습(Deep RL) 프로젝트 4종**과 **Engineering Week 발표 자료·보상 엔지니어링 기록**을 담은 저장소입니다.

---

## 📦 포함된 프로젝트

| 프로젝트 | 알고리즘 / 모델 | 상태 입력 (State) | 행동 공간 (Action) | 핵심 특징 |
| :--- | :--- | :--- | :--- | :--- |
| **[AutoRacer-DQN](./AutoRacer-DQN/README.md)** | Double DQN (`10→64→64→5`) | 10D (7-Lidar + 속도 + 전방 2-CP 각도) | 5개 이산 행동 | 7개 서킷(좁은 90° 직각 코너 포함) × 정/역주행 14코스 + 랜덤 서킷 **18/18 100% 완주**, 실시간 신경망 발화 HUD, 내장 MP4 녹화 |
| **[SuperMario-PPO](./SuperMario-PPO/README.md)** | PPO + Nature CNN | `8×84×84` 흑백 8-Frame Stack | 8개 NES 조이패드 | 단일 레트로 CRT 화면 + 8-Frame Vision HUD & 행동 확률 바 |
| **[SuperMario-MultiPPO](./SuperMario-MultiPPO/README.md)** | Vectorized PPO + Shared CNN | 8개 병렬 환경 배치 텐서 | 8개 NES 조이패드 | 2×4 8분할 4-스테이지(`1-1`, `1-2`, `1-3 하늘다리`, `1-4 쿠파 성`) 동시 병렬 학습 & 내장 MP4 녹화 |
| **[Survivor-PPO](./Survivor-PPO/README.md)** | PPO + 3단 LayerNorm MLP | 64D (360° 몬스터/보석 레이더 + 내부상태) | 9개 이동 방향 | 3종 자동 무기, 몬스터 군집, PBRS 경험치 보석 유도 보상 |

---

## 🚀 빠른 실행

### 1. AutoRacer-DQN (18/18 챔피언 자율주행 쇼케이스)
```bash
cd AutoRacer-DQN
pip install -r requirements.txt

# 18/18 챔피언 모델 전 코스 60FPS 쇼케이스
python3 play.py --showcase --tracks all --reverse --laps-per-track 1 --random-count 2

# 멀티트랙 + 역주행 + 랜덤 서킷 실시간 GUI 학습
python3 train.py --tracks narrow90,monaco,grand_prix,oval,mountain,hairpin,chicane --reverse --random-tracks --epochs 600 --max-laps 3 --speed 1
```

### 2. SuperMario-MultiPPO (8분할 4-스테이지 병렬 PPO)
```bash
cd SuperMario-MultiPPO
pip install -r ../SuperMario-PPO/requirements.txt

# 8분할 4-스테이지 동시 병렬 실시간 학습
python3 train.py --stage all --num_envs 8 --updates 400 --speed 1

# 단일 대형 화면 (8-Frame Stack Vision HUD 포함) 시연
python3 play.py --stage 1-1 --model models/champion_multi_mario.pth
```

### 3. Survivor-PPO (360° 탄막 생존 AI)
```bash
cd Survivor-PPO
python3 play.py
```

---

## 📊 발표 자료 및 보상 엔지니어링 기록

- **[REWARD_ENGINEERING_HISTORY.txt](./REWARD_ENGINEERING_HISTORY.txt)**: AutoRacer-DQN 및 SuperMario-MultiPPO의 보상 해킹 극복 및 보상/패널티 설계 변경 이력
- **[PRESENTATION_SCRIPT.md](./PRESENTATION_SCRIPT.md)**: Engineering Week 20분 발표 대본 및 타임라인
- **[Reinforcement_Learning_Engineering_Week.pptx](./Reinforcement_Learning_Engineering_Week.pptx)**: 17장 발표 슬라이드 (`generate_presentation.py`로 자동 생성)

---

## ⌨️ 공통 GUI 단축키 (한/영 IME 무관)
- **`C` 또는 우측 상단 `● REC` 클릭**: 60FPS H.264 MP4 내장 녹화 시작/저장 (`ffmpeg` 필요)
- **`1 / 2 / 3`**: 1x / 5x / 20x 실배속 (프레임 스킵)
- **`SPACE`**: 일시정지 / 재개 | **`H`**: 수동 조작 ↔ AI 전환 | **`S`**: 모델 수동 저장 | **`R`**: 리셋
