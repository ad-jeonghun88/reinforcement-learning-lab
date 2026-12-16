"""
Generates a detailed, high-resolution Reinforcement Learning Agent Lifecycle Flowchart.
"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams['font.family'] = 'AppleGothic'
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.facecolor'] = '#161C2A'
plt.rcParams['axes.facecolor'] = '#0E121A'
plt.rcParams['text.color'] = '#F0F5FF'

def make_detailed_rl_flowchart():
    fig, ax = plt.subplots(figsize=(7.2, 4.8), dpi=220)
    ax.axis('off')

    # Title
    ax.text(0.5, 0.94, "🔄 강화학습 에이전트 내부 실행 시퀀스 순서도 (RL Flowchart)", fontsize=11.5, weight='bold', color='#00DCFF', ha='center', transform=ax.transAxes)

    steps = [
        ("Step 1. 상태 인지 (Perception)", "센서 / 카메라 화면을\n수치 텐서 $S_t$로 변환", "#1C2436", "#00DCFF", 0.08, 0.58),
        ("Step 2. 신경망 추론 (Inference)", "DQN / Nature CNN으로\n행동 가치 $Q$ 또는 확률 $\\pi$ 계산", "#1C2436", "#FFCD32", 0.38, 0.58),
        ("Step 3. 행동 결정 (Action)", "탐험(Exploration) 고려\n최적 조작 $A_t$ 환경 전달", "#1C2436", "#28DC6E", 0.68, 0.58),
        ("Step 4. 환경 피드백 (Environment)", "물리 엔진이 다음 상태 $S_{t+1}$\n및 보상 $R_t$ (+ / -) 산출", "#1C2436", "#FF505A", 0.68, 0.16),
        ("Step 5. 역전파 학습 (Backprop)", "벨만 오차 / PPO Loss\n신경망 가중치 $\\theta$ 갱신", "#1C2436", "#00DCFF", 0.08, 0.16),
    ]

    # Draw step boxes
    for title, desc, bg_col, edge_col, x, y in steps:
        box = plt.Rectangle((x, y), 0.24, 0.24, facecolor=bg_col, edgecolor=edge_col, linewidth=2, transform=ax.transAxes, zorder=2)
        ax.add_patch(box)
        ax.text(x + 0.12, y + 0.18, title, fontsize=8.5, weight='bold', color=edge_col, ha='center', transform=ax.transAxes)
        ax.text(x + 0.12, y + 0.08, desc, fontsize=7.5, color='#FFFFFF', ha='center', va='center', transform=ax.transAxes)

    # Connecting Arrows
    # Step 1 -> Step 2
    ax.annotate("", xy=(0.38, 0.70), xytext=(0.32, 0.70),
                arrowprops=dict(arrowstyle="->", lw=2.5, color='#00DCFF'), transform=ax.transAxes)
    # Step 2 -> Step 3
    ax.annotate("", xy=(0.68, 0.70), xytext=(0.62, 0.70),
                arrowprops=dict(arrowstyle="->", lw=2.5, color='#FFCD32'), transform=ax.transAxes)
    # Step 3 -> Step 4 (Down)
    ax.annotate("", xy=(0.80, 0.40), xytext=(0.80, 0.58),
                arrowprops=dict(arrowstyle="->", lw=2.5, color='#28DC6E'), transform=ax.transAxes)
    # Step 4 -> Step 5 (Left)
    ax.annotate("", xy=(0.32, 0.28), xytext=(0.68, 0.28),
                arrowprops=dict(arrowstyle="->", lw=2.5, color='#FF505A'), transform=ax.transAxes)
    # Step 5 -> Step 1 (Up loop)
    ax.annotate("", xy=(0.20, 0.58), xytext=(0.20, 0.40),
                arrowprops=dict(arrowstyle="->", lw=2.5, color='#00DCFF'), transform=ax.transAxes)

    # Center summary text
    ax.text(0.5, 0.45, "무한 시행착오 피드백 루프\n(누적 보상 $\\sum R_t$ 최대화)", fontsize=9, weight='bold', color='#FFCD32', ha='center', va='center', transform=ax.transAxes)

    plt.tight_layout()
    plt.savefig("assets/rl_agent_flowchart.png", bbox_inches='tight', pad_inches=0.1)
    plt.close()
    print("✓ Detailed RL Flowchart generated: assets/rl_agent_flowchart.png")

if __name__ == "__main__":
    make_detailed_rl_flowchart()
