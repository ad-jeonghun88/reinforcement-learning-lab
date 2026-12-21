# 🍄 SuperMario-MultiPPO: 8-Screen Parallel Vectorized Deep RL

PyTorch 기반 $2 \times 4$ 그리드 8개 독립 병렬 게임 환경과 단일 공유 Nature CNN(Shared Model)을 결합한 차세대 벡터화 슈퍼마리오 딥 강화학습 시스템.

---

## 🌟 핵심 기능

1. **8개 독립 게임 환경 병렬 실행 (Vectorized Mario Env)**
   - 8명의 마리오가 각자 독립된 물리 세계에서 동시에 질주
   - 1명이 사망해도 즉시 개별 자동 리셋(Auto-Reset)되며 나머지 7명은 계속 진행
2. **단일 공유 신경망 (Shared Nature CNN PPO)**
   - 8개 화면의 상태 텐서 `(8, 8, 84, 84)`를 1번의 GPU/MPS 연산으로 일괄 처리
   - 8명의 다채로운 경험(초반, 중반, 후반 계단)을 모아 PPO 일괄 역전파
3. **📺 60 FPS 8분할 실시간 멀티 뷰어**
   - $2 \times 4$ 그리드 분할 화면 + 실시간 8개 개별 텔레메트리
   - 우측 통합 마스터 대시보드 (통합 에피소드, 최고 거리, 평균 보상, 손실값, FPS)

---

## 🚀 빠른 시작

```bash
cd SuperMario-MultiPPO

# 1. 통합 인터랙티브 메뉴 실행
python main.py

# 2. 60 FPS 8분할 화면 챔피언 자율 플레이 시연
python play.py

# 3. 실시간 GUI 8분할 화면 PPO 병렬 훈련
python train.py

# 4. 초고속 백그라운드 8-병렬 무화면 훈련
python train.py --headless --updates 300

# 5. 기존 챔피언 뇌로 1-2 지하 동굴 8-병렬 전이 훈련
python train.py --stage 1-2
```

### 실제 NES 게임으로 병렬 학습 (`--nes`)

자체 엔진 대신 실제 NES 슈퍼마리오(`gym-super-mario-bros`)로 학습합니다. 에뮬레이터를 환경마다 별도 프로세스로 띄워 동시에 돌립니다 (8개 기준 1개를 차례로 돌릴 때보다 약 4.5배).

```bash
python train.py --nes --stage 1-1 --updates 1000 --save models/best_multi_nes_11.pth --snapshot-dir models/snapshots_multi_nes_11
python train.py --nes --stage all --updates 1000 --save models/best_multi_nes_all.pth   # 1-1 ~ 1-4
```

- 환경 · 보상 · 행동은 싱글 마리오의 `--nes` 와 같은 파일입니다 (`env/nes_mario_env.py`, `env/nes_reward.yaml`, 두 프로젝트에 같은 내용)
- 착지할 때 A 를 자동으로 한 프레임 떼어 점프 행동을 계속 골라도 다시 뜁니다 (원작은 A 를 다시 눌러야 뜀)
- 평가도 실제 게임으로 합니다. 게임 시간 또는 정체(7초)로 판이 끝나므로 한 판 최대 2500 스텝입니다
- 게임 점수 증가 1점당 +0.5 (굼바 밟기 +50, 코인 +100). 구덩이 넘기 · 굼바 근처 보상은 없습니다 (게임 안 물체 위치를 알 수 없음)
- 학습된 모델에서 이어 학습할 때는 탐색을 낮춥니다: `--load <모델> --ent-start 0.02 --ent-end 0.005 --lr 0.0001`. 기본값(0.070)은 1-1 을 45% 클리어하던 모델을 20 업데이트 만에 0~10% 로 흐트러뜨렸습니다. 불러온 모델은 시작 때 `--save` 경로에 먼저 저장됩니다
