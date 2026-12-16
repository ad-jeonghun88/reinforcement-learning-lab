# 🧛 Survivor-PPO: 360° Bullet Hell Vampire Survival Deep RL

PyTorch 기반 360도 전방향 레이더와 PPO(Proximal Policy Optimization) 딥 강화학습을 결합한 자율 뱀파이어 서바이벌 AI 에이전트.

---

## 🌟 핵심 기능 및 아키텍처

1. **360° 위험도 레이더 & 공간 인지 텐서 (State: 64차원)**
   - 36채널 전방향 몬스터 위험도 거리 레이더 (10도 간격)
   - 16채널 주변 경험치 보석 유인 레이더
   - 벽면 거리 (4차원) + 플레이어 내부 상태 (HP, 레벨, 킬 수, 무기 쿨타임, 몬스터 밀집도)
2. **다이나믹 무기 시스템 (Weapons)**
   - 🪄 **Magic Wand**: 가장 가까운 적을 조준하여 저격하는 에너지 탄환
   - 🧄 **Garlic Aura**: 플레이어 주변 일정 반경에 지속 광역 데미지를 주는 녹색 오라
   - 🌀 **Spinning Orbs**: 플레이어 주변을 360도 회전하며 접촉하는 적을 베어버리는 에너지 칼날
3. **몬스터 군집 (Swarm Physics)**
   - 박쥐, 좀비, 해골, 거대 보스 몬스터가 무리를 지어 플레이어를 포위 추적
   - 처치 시 경험치 보석(EXP Gems)을 드롭하며, 자석 반경 내 접근 시 플레이어에게 자동 흡수
4. **PPO Actor-Critic 신경망**
   - 3단 LayerNorm MLP 백본 + 9가지 무빙 행동 Logit Clamping `[-5.0, 5.0]`
   - GAE-λ (0.95), Clipped Surrogate Loss, Entropy Regularization

---

## 🚀 빠른 시작 (Quick Start)

```bash
cd Survivor-PPO

# 1. 통합 대화형 메뉴 실행
python main.py

# 2. 60 FPS 챔피언 서바이버 AI 자율 생존 시연
python play.py

# 3. 실시간 GUI PPO 훈련 (훈련 횟수 지정 가능)
python train.py --epochs 300       # 또는 -n 300 / --episodes 300

# 4. 초고속 무화면(Headless) 백그라운드 훈련 (횟수 지정)
python train.py --headless -n 500  # 또는 --episodes 500 / --epochs 500

# 5. 수동 키보드(WASD / 방향키) 플레이 모드
python play.py --human
```

---

## 🎯 강화학습 보상 및 패널티 엔지니어링

* **💎 보석 획득 대형 도파민 보상**: 보석 1개당 `+20.0 * value + 5.0` 보상 및 영구 공격력 `+5%` 증폭
* **🧲 GPS PBRS 중력 보상**: 보석을 향해 달려갈 때 매 스텝 `+Δd_gem * 0.30` (프레임당 `+1.15점` 즉시 가산)
* **🛑 보석 방치 제자리 캠핑 벌점**: 바닥에 보석이 있는데 서 있으면 매 스텝 `-0.25` 강력 벌점
* **⚠️ 4대 모서리 포위 데드존 패널티**: 구석에 갇혀 압사당하지 않도록 코너 진입 시 매 스텝 `-0.35` 강력 벌점 부과

