"""
Generates crisp, high-resolution visual diagram assets for Engineering Week PPT.
Configured with AppleGothic for crystal-clear Korean rendering on macOS.
"""

import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

os.makedirs("assets", exist_ok=True)

# macOS Korean Font & Dark Theme Settings
plt.rcParams['font.family'] = 'AppleGothic'
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.facecolor'] = '#161C2A'
plt.rcParams['axes.facecolor'] = '#0E121A'
plt.rcParams['text.color'] = '#F0F5FF'
plt.rcParams['axes.labelcolor'] = '#F0F5FF'
plt.rcParams['xtick.color'] = '#8CA0BE'
plt.rcParams['ytick.color'] = '#8CA0BE'

# 1. Supervised Learning Diagram
def make_supervised_img():
    fig, ax = plt.subplots(figsize=(6, 4.2), dpi=220)
    ax.axis('off')

    wb = plt.Rectangle((0.05, 0.15), 0.38, 0.7, facecolor='#1C2436', edgecolor='#2D3C58', linewidth=2, transform=ax.transAxes, zorder=2)
    ax.add_patch(wb)
    ax.text(0.24, 0.78, "학습용 문제집 (Data + Label)", fontsize=10, weight='bold', color='#00DCFF', ha='center', transform=ax.transAxes)
    ax.text(0.24, 0.48, "1 + 1 = 2   (O)\n1 + 2 = 3   (O)\n10 + 99 = 109  (O)\n50 + 50 = 100  (O)\n...\n(수만 개의 문제와 정답)", fontsize=9.5, color='#FFFFFF', ha='center', va='center', transform=ax.transAxes)

    ax.annotate("", xy=(0.58, 0.5), xytext=(0.44, 0.5),
                arrowprops=dict(arrowstyle="->", lw=3, color='#FFCD32'), transform=ax.transAxes)

    mb = plt.Rectangle((0.58, 0.25), 0.38, 0.52, facecolor='#1C2436', edgecolor='#00DCFF', linewidth=2, transform=ax.transAxes, zorder=2)
    ax.add_patch(mb)
    ax.text(0.77, 0.68, "지도학습 AI 모델", fontsize=11, weight='bold', color='#FFCD32', ha='center', transform=ax.transAxes)
    ax.text(0.77, 0.50, "[새로운 시험 문제]\n99 + 99 = ???", fontsize=10, weight='bold', color='#FFFFFF', ha='center', transform=ax.transAxes)
    ax.text(0.77, 0.33, "정답 예측: 198 !", fontsize=11, weight='bold', color='#28DC6E', ha='center', transform=ax.transAxes)

    plt.tight_layout()
    plt.savefig("assets/supervised_learning.png", bbox_inches='tight', pad_inches=0.1)
    plt.close()

# 2. Unsupervised Learning Diagram
def make_unsupervised_img():
    fig, ax = plt.subplots(figsize=(6, 4.2), dpi=220)

    np.random.seed(42)
    kpop_x, kpop_y = np.random.normal(130, 8, 35), np.random.normal(0.85, 0.05, 35)
    hiphop_x, hiphop_y = np.random.normal(90, 10, 35), np.random.normal(0.75, 0.06, 35)
    jazz_x, jazz_y = np.random.normal(75, 8, 35), np.random.normal(0.35, 0.08, 35)
    rock_x, rock_y = np.random.normal(150, 12, 35), np.random.normal(0.92, 0.04, 35)

    ax.scatter(kpop_x, kpop_y, c='#00DCFF', label='K-POP / Dance', s=55, alpha=0.85, edgecolors='white')
    ax.scatter(hiphop_x, hiphop_y, c='#FFCD32', label='Hip-Hop / Trap', s=55, alpha=0.85, edgecolors='white')
    ax.scatter(jazz_x, jazz_y, c='#28DC6E', label='Jazz / Acoustic', s=55, alpha=0.85, edgecolors='white')
    ax.scatter(rock_x, rock_y, c='#FF505A', label='Rock / Metal', s=55, alpha=0.85, edgecolors='white')

    ax.set_title("유튜브 뮤직 다차원 음악 군집화 (Clustering)", fontsize=11, weight='bold', color='#00DCFF', pad=10)
    ax.set_xlabel("BPM (템포 속도)", fontsize=9.5)
    ax.set_ylabel("Energy (에너지 / 음압)", fontsize=9.5)
    ax.grid(True, linestyle='--', alpha=0.2, color='#8CA0BE')
    ax.legend(facecolor='#161C2A', edgecolor='#2D3C58', fontsize=8.5, loc='lower right')

    plt.tight_layout()
    plt.savefig("assets/unsupervised_learning.png", bbox_inches='tight', pad_inches=0.1)
    plt.close()

# 3. Agent Environment Loop
def make_rl_loop_img():
    fig, ax = plt.subplots(figsize=(6, 4.2), dpi=220)
    ax.axis('off')

    agent_box = plt.Rectangle((0.08, 0.35), 0.35, 0.32, facecolor='#1C2436', edgecolor='#00DCFF', linewidth=2.5, transform=ax.transAxes)
    ax.add_patch(agent_box)
    ax.text(0.255, 0.51, "AI 에이전트\n(신경망 두뇌)", fontsize=11, weight='bold', color='#FFFFFF', ha='center', va='center', transform=ax.transAxes)

    env_box = plt.Rectangle((0.57, 0.35), 0.35, 0.32, facecolor='#1C2436', edgecolor='#FFCD32', linewidth=2.5, transform=ax.transAxes)
    ax.add_patch(env_box)
    ax.text(0.745, 0.51, "환경 (Environment)\n(트랙 / 게임 / 물리)", fontsize=11, weight='bold', color='#FFFFFF', ha='center', va='center', transform=ax.transAxes)

    ax.annotate("행동 (Action)\n[핸들 조향 / 점프 / 대시]", xy=(0.56, 0.57), xytext=(0.44, 0.57),
                arrowprops=dict(arrowstyle="->", lw=3, color='#00DCFF'), fontsize=9, weight='bold', color='#00DCFF', ha='center', va='bottom', transform=ax.transAxes)

    ax.annotate("상태 (State) & 보상 (Reward)\n[센서 거리 / +전진 / -충돌]", xy=(0.44, 0.43), xytext=(0.56, 0.43),
                arrowprops=dict(arrowstyle="->", lw=3, color='#FFCD32'), fontsize=9, weight='bold', color='#FFCD32', ha='center', va='top', transform=ax.transAxes)

    ax.text(0.5, 0.88, "강화학습 피드백 루프 (시행착오를 통한 자율 학습)", fontsize=11.5, weight='bold', color='#28DC6E', ha='center', transform=ax.transAxes)

    plt.tight_layout()
    plt.savefig("assets/rl_agent_loop.png", bbox_inches='tight', pad_inches=0.1)
    plt.close()

# 4. AutoRacer LiDAR & Corner Lookahead
def make_autoracer_img():
    fig, ax = plt.subplots(figsize=(6, 4.2), dpi=220)

    theta = np.linspace(0, np.pi * 0.75, 100)
    r_inner, r_outer = 80, 120
    ax.plot(r_inner * np.cos(theta), r_inner * np.sin(theta), color='#2D3C58', lw=4)
    ax.plot(r_outer * np.cos(theta), r_outer * np.sin(theta), color='#2D3C58', lw=4)

    car_x, car_y = 100 * np.cos(np.pi * 0.25), 100 * np.sin(np.pi * 0.25)
    ax.scatter([car_x], [car_y], c='#FF505A', s=200, marker='s', edgecolors='white', zorder=5, label='AutoRacer AI Car')

    angles = np.linspace(-np.pi/4, np.pi/4, 7) + (np.pi * 0.25 + np.pi/2)
    for a in angles:
        ray_end_x = car_x + 38 * np.cos(a)
        ray_end_y = car_y + 38 * np.sin(a)
        ax.plot([car_x, ray_end_x], [car_y, ray_end_y], color='#00DCFF', lw=1.5, linestyle=':')

    ax.text(car_x - 30, car_y + 22, "코너 원거리 예견 감속!\n(급커브 전 엑셀 OFF)", fontsize=10, weight='bold', color='#FFCD32')
    ax.set_title("7채널 라이다(LiDAR) 센서 & 코너 예견 주행", fontsize=11, weight='bold', color='#00DCFF')
    ax.axis('off')

    plt.tight_layout()
    plt.savefig("assets/autoracer_lidar.png", bbox_inches='tight', pad_inches=0.1)
    plt.close()

# 5. Mario 8-Frame Stack Vision
def make_mario_vision_img():
    fig, ax = plt.subplots(figsize=(6, 4.2), dpi=220)
    ax.axis('off')

    for i in range(8):
        box = plt.Rectangle((0.04 + i * 0.115, 0.45), 0.095, 0.35, facecolor='#1C2436', edgecolor='#FFCD32' if i == 7 else '#2D3C58', lw=1.5, transform=ax.transAxes)
        ax.add_patch(box)
        t_label = f"t-{7-i}" if i < 7 else "t(현재)"
        ax.text(0.04 + i * 0.115 + 0.0475, 0.38, t_label, fontsize=8, color='#FFCD32' if i == 7 else '#8CA0BE', ha='center', transform=ax.transAxes)

    ax.text(0.5, 0.90, "마리오 8-Frame Stack 시각 전처리 [8 x 84 x 84]", fontsize=11, weight='bold', color='#00DCFF', ha='center', transform=ax.transAxes)
    ax.text(0.5, 0.22, "1장: 정지 사진 (방향 불명)\n8장 스택: 점프 궤적 & 굼바 속도 완벽 인지!", fontsize=9.5, weight='bold', color='#FFFFFF', ha='center', transform=ax.transAxes)

    ax.annotate("", xy=(0.5, 0.08), xytext=(0.5, 0.18),
                arrowprops=dict(arrowstyle="->", lw=3, color='#00DCFF'), transform=ax.transAxes)
    ax.text(0.5, 0.01, "DeepMind Nature CNN (3단 Conv2D) -> PPO", fontsize=9.5, weight='bold', color='#28DC6E', ha='center', transform=ax.transAxes)

    plt.tight_layout()
    plt.savefig("assets/mario_vision_stack.png", bbox_inches='tight', pad_inches=0.1)
    plt.close()

# 6. Transfer Learning Diagram
def make_transfer_img():
    fig, ax = plt.subplots(figsize=(6, 4.2), dpi=220)
    ax.axis('off')

    s1 = plt.Rectangle((0.05, 0.35), 0.26, 0.4, facecolor='#1C2436', edgecolor='#28DC6E', lw=2, transform=ax.transAxes)
    ax.add_patch(s1)
    ax.text(0.18, 0.65, "World 1-1\n[지상 초원]", fontsize=10, weight='bold', color='#28DC6E', ha='center', transform=ax.transAxes)
    ax.text(0.18, 0.45, "점프 물리 & 굼바\n기초 지능 완성\n(champion.pth)", fontsize=8.5, color='#FFFFFF', ha='center', transform=ax.transAxes)

    ax.annotate("전이 학습\n(10x 고속)", xy=(0.37, 0.55), xytext=(0.32, 0.55),
                arrowprops=dict(arrowstyle="->", lw=2.5, color='#FFCD32'), fontsize=8, weight='bold', color='#FFCD32', ha='center', va='bottom', transform=ax.transAxes)

    s2 = plt.Rectangle((0.38, 0.35), 0.26, 0.4, facecolor='#1C2436', edgecolor='#00DCFF', lw=2, transform=ax.transAxes)
    ax.add_patch(s2)
    ax.text(0.51, 0.65, "World 1-2\n[지하 동굴]", fontsize=10, weight='bold', color='#00DCFF', ha='center', transform=ax.transAxes)
    ax.text(0.51, 0.45, "천장 블록 지형\n즉시 적응 및 돌파", fontsize=8.5, color='#FFFFFF', ha='center', transform=ax.transAxes)

    ax.annotate("전이 학습", xy=(0.70, 0.55), xytext=(0.65, 0.55),
                arrowprops=dict(arrowstyle="->", lw=2.5, color='#FFCD32'), fontsize=8, weight='bold', color='#FFCD32', ha='center', va='bottom', transform=ax.transAxes)

    s3 = plt.Rectangle((0.71, 0.35), 0.26, 0.4, facecolor='#1C2436', edgecolor='#FF505A', lw=2, transform=ax.transAxes)
    ax.add_patch(s3)
    ax.text(0.84, 0.65, "World 1-4\n[용암 쿠파성]", fontsize=10, weight='bold', color='#FF505A', ha='center', transform=ax.transAxes)
    ax.text(0.84, 0.45, "용암 도약 &\n쿠파 보스 격파!", fontsize=8.5, color='#FFFFFF', ha='center', transform=ax.transAxes)

    ax.text(0.5, 0.88, "멀티 스테이지 전이 학습 (Transfer Learning)", fontsize=11, weight='bold', color='#FFCD32', ha='center', transform=ax.transAxes)
    ax.text(0.5, 0.15, "0부터 다시 배우지 않고, 기존 챔피언 뇌를 장착해 새로운 맵을 초고속 정복!", fontsize=9.5, weight='bold', color='#FFFFFF', ha='center', transform=ax.transAxes)

    plt.tight_layout()
    plt.savefig("assets/transfer_learning.png", bbox_inches='tight', pad_inches=0.1)
    plt.close()


if __name__ == "__main__":
    make_supervised_img()
    make_unsupervised_img()
    make_rl_loop_img()
    make_autoracer_img()
    make_mario_vision_img()
    make_transfer_img()
    print("✓ All 6 crisp diagram visual assets generated successfully!")
