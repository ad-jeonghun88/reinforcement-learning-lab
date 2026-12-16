"""
Generates the Comprehensive 20-Minute Engineering Week Presentation PPT (.pptx)
Enhanced with:
1. Actual UI Screenshots for AutoRacer-DQN, SuperMario-PPO, and Survivor-PPO.
2. Dedicated Reward & Penalty Engineering slides for all 3 projects.
3. Input / Output Tensor Architecture breakdowns and 5-Step Agent Lifecycle Flowchart.
4. Multi-Stage Transfer Learning & Comparative Reward Design Principles.
"""

import os
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from pptx.dml.color import RGBColor

OUTPUT_FILE = "Reinforcement_Learning_Engineering_Week.pptx"

# Color Palette
C_BG = RGBColor(14, 18, 26)         # Deep Navy Background #0E121A
C_CARD_BG = RGBColor(22, 28, 42)    # Card Container #161C2A
C_CARD_BG2 = RGBColor(28, 36, 54)   # Elevated Card #1C2436
C_BORDER = RGBColor(45, 60, 88)     # Border #2D3C58
C_CYAN = RGBColor(0, 220, 255)      # Neon Cyan #00DCFF
C_GOLD = RGBColor(255, 205, 50)     # Neon Gold #FFCD32
C_GREEN = RGBColor(40, 220, 110)    # Neon Emerald #28DC6E
C_CORAL = RGBColor(255, 80, 90)     # Coral Red #FF505A
C_WHITE = RGBColor(240, 245, 255)   # Main White
C_DIM = RGBColor(140, 160, 190)     # Secondary Dim

FONT_TITLE = "Apple SD Gothic Neo"
FONT_BODY = "Apple SD Gothic Neo"


def create_full_presentation():
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank_layout = prs.slide_layouts[6]

    def set_bg(slide):
        bg = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, prs.slide_height)
        bg.fill.solid()
        bg.fill.fore_color.rgb = C_BG
        bg.line.color.rgb = C_BG

    def add_header(slide, tag_text: str, title_text: str, subtitle_text: str):
        tb = slide.shapes.add_textbox(Inches(0.8), Inches(0.32), Inches(11.7), Inches(0.28))
        tf = tb.text_frame
        tf.word_wrap = True
        tf.margin_left = tf.margin_top = tf.margin_right = tf.margin_bottom = 0
        p = tf.paragraphs[0]
        p.text = tag_text.upper()
        p.font.name = FONT_TITLE
        p.font.size = Pt(11)
        p.font.bold = True
        p.font.color.rgb = C_CYAN

        tb_t = slide.shapes.add_textbox(Inches(0.8), Inches(0.60), Inches(11.7), Inches(0.55))
        tf_t = tb_t.text_frame
        tf_t.word_wrap = True
        tf_t.margin_left = tf_t.margin_top = tf_t.margin_right = tf_t.margin_bottom = 0
        p_t = tf_t.paragraphs[0]
        p_t.text = title_text
        p_t.font.name = FONT_TITLE
        p_t.font.size = Pt(20)
        p_t.font.bold = True
        p_t.font.color.rgb = C_WHITE

        tb_s = slide.shapes.add_textbox(Inches(0.8), Inches(1.18), Inches(11.7), Inches(0.35))
        tf_s = tb_s.text_frame
        tf_s.word_wrap = True
        tf_s.margin_left = tf_s.margin_top = tf_s.margin_right = tf_s.margin_bottom = 0
        p_s = tf_s.paragraphs[0]
        p_s.text = subtitle_text
        p_s.font.name = FONT_BODY
        p_s.font.size = Pt(12)
        p_s.font.color.rgb = C_DIM

    def add_reward_penalty_slide(
        slide,
        tag: str,
        title: str,
        subtitle: str,
        rewards: list,
        penalties: list,
        insight_title: str,
        insight_desc: str
    ):
        add_header(slide, tag, title, subtitle)

        # Left Card: Rewards (Green/Cyan)
        l_card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.8), Inches(1.65), Inches(5.6), Inches(4.35))
        l_card.fill.solid()
        l_card.fill.fore_color.rgb = C_CARD_BG
        l_card.line.color.rgb = C_GREEN
        l_card.line.width = Pt(1.5)
        tf_l = l_card.text_frame
        tf_l.word_wrap = True
        tf_l.margin_left = tf_l.margin_right = Inches(0.2)
        tf_l.margin_top = Inches(0.16)

        p = tf_l.paragraphs[0]
        p.text = "🟢 보상 함수 설계 (Positive Rewards)"
        p.font.size = Pt(13)
        p.font.bold = True
        p.font.color.rgb = C_GREEN
        p.space_after = Pt(6)

        for item_title, item_math, item_desc in rewards:
            p = tf_l.add_paragraph()
            p.text = f"• {item_title} "
            p.font.size = Pt(10.5)
            p.font.bold = True
            p.font.color.rgb = C_WHITE
            run_m = p.add_run()
            run_m.text = f"[{item_math}]"
            run_m.font.size = Pt(10)
            run_m.font.bold = True
            run_m.font.color.rgb = C_CYAN

            p_sub = tf_l.add_paragraph()
            p_sub.text = f"  └ {item_desc}"
            p_sub.font.size = Pt(9.2)
            p_sub.font.color.rgb = C_DIM
            p_sub.space_after = Pt(4)

        # Right Card: Penalties (Coral/Red)
        r_card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(6.9), Inches(1.65), Inches(5.6), Inches(4.35))
        r_card.fill.solid()
        r_card.fill.fore_color.rgb = C_CARD_BG
        r_card.line.color.rgb = C_CORAL
        r_card.line.width = Pt(1.5)
        tf_r = r_card.text_frame
        tf_r.word_wrap = True
        tf_r.margin_left = tf_r.margin_right = Inches(0.2)
        tf_r.margin_top = Inches(0.16)

        p = tf_r.paragraphs[0]
        p.text = "🔴 패널티 및 벌점 설계 (Negative Penalties)"
        p.font.size = Pt(13)
        p.font.bold = True
        p.font.color.rgb = C_CORAL
        p.space_after = Pt(6)

        for item_title, item_math, item_desc in penalties:
            p = tf_r.add_paragraph()
            p.text = f"• {item_title} "
            p.font.size = Pt(10.5)
            p.font.bold = True
            p.font.color.rgb = C_WHITE
            run_m = p.add_run()
            run_m.text = f"[{item_math}]"
            run_m.font.size = Pt(10)
            run_m.font.bold = True
            run_m.font.color.rgb = C_GOLD

            p_sub = tf_r.add_paragraph()
            p_sub.text = f"  └ {item_desc}"
            p_sub.font.size = Pt(9.2)
            p_sub.font.color.rgb = C_DIM
            p_sub.space_after = Pt(4)

        # Bottom Insight Box
        b_box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.8), Inches(6.15), Inches(11.733), Inches(0.92))
        b_box.fill.solid()
        b_box.fill.fore_color.rgb = C_CARD_BG2
        b_box.line.color.rgb = C_CYAN
        tf_b = b_box.text_frame
        tf_b.word_wrap = True
        tf_b.margin_left = tf_b.margin_right = Inches(0.2)
        tf_b.margin_top = Inches(0.1)

        p = tf_b.paragraphs[0]
        p.text = f"💡 {insight_title}"
        p.font.size = Pt(11)
        p.font.bold = True
        p.font.color.rgb = C_GOLD

        p = tf_b.add_paragraph()
        p.text = insight_desc
        p.font.size = Pt(9.8)
        p.font.color.rgb = C_WHITE

    # ========================================================
    # SLIDE 1: Title Slide
    # ========================================================
    s1 = prs.slides.add_slide(blank_layout)
    set_bg(s1)

    card1 = s1.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(1.0), Inches(0.9), Inches(11.333), Inches(5.7))
    card1.fill.solid()
    card1.fill.fore_color.rgb = C_CARD_BG
    card1.line.color.rgb = C_BORDER
    card1.line.width = Pt(1.5)

    badge = s1.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(1.5), Inches(1.4), Inches(4.2), Inches(0.45))
    badge.fill.solid()
    badge.fill.fore_color.rgb = C_CARD_BG2
    badge.line.color.rgb = C_CYAN
    tf_b = badge.text_frame
    p_b = tf_b.paragraphs[0]
    p_b.text = "⚡ ENGINEERING WEEK 2026 • AI AGENT SEMINAR"
    p_b.alignment = PP_ALIGN.CENTER
    p_b.font.size = Pt(10)
    p_b.font.bold = True
    p_b.font.color.rgb = C_CYAN

    tb_t = s1.shapes.add_textbox(Inches(1.5), Inches(2.1), Inches(10.3), Inches(2.0))
    tf_t = tb_t.text_frame
    tf_t.word_wrap = True
    p1 = tf_t.paragraphs[0]
    p1.text = "AI에게 게임과 운전을 시켰더니 벌어진 일:"
    p1.font.size = Pt(28)
    p1.font.bold = True
    p1.font.color.rgb = C_WHITE

    p2 = tf_t.add_paragraph()
    p2.text = "머신러닝 기초부터 AI 에이전트 강화학습(RL) 개발 생존기"
    p2.font.size = Pt(30)
    p2.font.bold = True
    p2.font.color.rgb = C_CYAN

    tb_sub = s1.shapes.add_textbox(Inches(1.5), Inches(4.3), Inches(10.3), Inches(0.8))
    tf_sub = tb_sub.text_frame
    tf_sub.word_wrap = True
    p_sub = tf_sub.paragraphs[0]
    p_sub.text = "기계학습 3대 패러다임 비교 & 텐서 파이프라인 & 보상/패널티 엔지니어링 & 3종 라이브 시연"
    p_sub.font.size = Pt(13)
    p_sub.font.color.rgb = C_DIM

    tags = ["🏎️ AutoRacer-DQN (15바퀴 완주)", "🍄 SuperMario-PPO (Vision PPO)", "🧛 Survivor-PPO (360° 탄막 생존)"]
    for i, tag in enumerate(tags):
        ts = s1.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(1.5 + i * 3.5), Inches(5.4), Inches(3.2), Inches(0.55))
        ts.fill.solid()
        ts.fill.fore_color.rgb = C_CARD_BG2
        ts.line.color.rgb = C_CYAN if i == 2 else C_BORDER
        tf_ts = ts.text_frame
        p_ts = tf_ts.paragraphs[0]
        p_ts.text = tag
        p_ts.alignment = PP_ALIGN.CENTER
        p_ts.font.size = Pt(10.5)
        p_ts.font.bold = True
        p_ts.font.color.rgb = C_GOLD if i == 2 else C_WHITE

    # ========================================================
    # SLIDE 2: What is Learning?
    # ========================================================
    s2 = prs.slides.add_slide(blank_layout)
    set_bg(s2)
    add_header(s2, "01. Introduction", "인공지능의 '학습(Learning)'이란 대체 무엇일까?", "전통적 프로그래밍(Coding)과 기계학습(Machine Learning)의 본질적 패러다임 전환")

    l_card = s2.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.8), Inches(1.75), Inches(5.6), Inches(5.0))
    l_card.fill.solid()
    l_card.fill.fore_color.rgb = C_CARD_BG
    l_card.line.color.rgb = C_BORDER
    tf_l = l_card.text_frame
    tf_l.word_wrap = True
    tf_l.margin_left = tf_l.margin_right = Inches(0.25)
    tf_l.margin_top = Inches(0.25)
    p = tf_l.paragraphs[0]
    p.text = "💻 전통적인 소프트웨어 코딩 (Rule-based)"
    p.font.size = Pt(15)
    p.font.bold = True
    p.font.color.rgb = C_CORAL
    p.space_after = Pt(10)

    p = tf_l.add_paragraph()
    p.text = "• 사람이 직접 모든 규칙과 예외를 if-else로 정의"
    p.font.size = Pt(12)
    p.font.bold = True
    p.font.color.rgb = C_WHITE
    p.space_after = Pt(6)

    p = tf_l.add_paragraph()
    p.text = "```python\nif front_distance < 10:\n    brake()\nelif road_curve == 'left':\n    steer_left()\n```\n• 한계점: 세상의 모든 예외(수천 개 코너, 돌발 장애물, 게임 픽셀)를 사람이 전부 조건문으로 짤 수 없음!"
    p.font.size = Pt(11)
    p.font.color.rgb = C_DIM

    r_card = s2.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(6.9), Inches(1.75), Inches(5.6), Inches(5.0))
    r_card.fill.solid()
    r_card.fill.fore_color.rgb = C_CARD_BG2
    r_card.line.color.rgb = C_CYAN
    r_card.line.width = Pt(1.5)
    tf_r = r_card.text_frame
    tf_r.word_wrap = True
    tf_r.margin_left = tf_r.margin_right = Inches(0.25)
    tf_r.margin_top = Inches(0.25)
    p = tf_r.paragraphs[0]
    p.text = "🧠 머신러닝 (Machine Learning Paradigm)"
    p.font.size = Pt(15)
    p.font.bold = True
    p.font.color.rgb = C_CYAN
    p.space_after = Pt(10)

    p = tf_r.add_paragraph()
    p.text = "• 규칙을 주지 않고, 데이터와 경험을 주어 스스로 패턴을 찾게 함"
    p.font.size = Pt(12)
    p.font.bold = True
    p.font.color.rgb = C_WHITE
    p.space_after = Pt(6)

    p = tf_r.add_paragraph()
    p.text = "1. 대량의 경험/데이터를 신경망에 입력\n2. 오차(Error)를 계산하여 가중치(Weight) 스스로 미세조정\n3. 한 번도 본 적 없는 새로운 상황에서도 일반화(Generalization)된 판단을 내림!"
    p.font.size = Pt(11.5)
    p.font.color.rgb = C_DIM
    p.space_after = Pt(10)

    p = tf_r.add_paragraph()
    p.text = "👉 그렇다면 기계는 '어떤 방식'으로 경험을 배울까? (3대 학습 유형)"
    p.font.size = Pt(12)
    p.font.bold = True
    p.font.color.rgb = C_GOLD

    # ========================================================
    # SLIDE 3: Supervised Learning
    # ========================================================
    s3 = prs.slides.add_slide(blank_layout)
    set_bg(s3)
    add_header(s3, "02. Paradigm 1: Supervised Learning", "지도학습: 정답(Label) 주입식 학습", "아이가 구몬 학습지를 풀며 덧셈 규칙을 터득하는 원리")

    l_card3 = s3.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.8), Inches(1.75), Inches(5.6), Inches(5.0))
    l_card3.fill.solid()
    l_card3.fill.fore_color.rgb = C_CARD_BG
    l_card3.line.color.rgb = C_BORDER
    tf3 = l_card3.text_frame
    tf3.word_wrap = True
    tf3.margin_left = tf3.margin_right = Inches(0.25)
    tf3.margin_top = Inches(0.2)

    p = tf3.paragraphs[0]
    p.text = "📚 지도학습(Supervised Learning)의 작동 원리"
    p.font.size = Pt(14)
    p.font.bold = True
    p.font.color.rgb = C_CYAN
    p.space_after = Pt(8)

    p = tf3.add_paragraph()
    p.text = "• 직관적 비유: '구몬 학습지 훈련'\n  아이가 매일 '1+1=2', '1+2=3', '10+99=109' 수만 개 문제와 정답지를 풀며 채점을 받다 보면, 처음 보는 시험 문제 '99+99=?'가 나와도 스스로 198이라는 정답을 맞힘!"
    p.font.size = Pt(11)
    p.font.color.rgb = C_WHITE
    p.space_after = Pt(8)

    p = tf3.add_paragraph()
    p.text = "• 입력/출력: 입력 X (문제) -> 신경망 F(X) -> 출력 Y (정답)\n• 대표 사례: 이미지 객체 분류, 음성 인식, OCR 번역기"
    p.font.size = Pt(11)
    p.font.color.rgb = C_DIM
    p.space_after = Pt(8)

    p = tf3.add_paragraph()
    p.text = "⚠️ 지도학습의 치명적 한계:\n'모든 데이터에 사람이 일일이 정답(라벨)을 붙여주어야만 동작함. 정답지가 없는 미지의 영역은 풀 수 없음!'"
    p.font.size = Pt(11)
    p.font.bold = True
    p.font.color.rgb = C_CORAL

    if os.path.exists("assets/supervised_learning.png"):
        s3.shapes.add_picture("assets/supervised_learning.png", Inches(6.8), Inches(1.75), width=Inches(5.7))

    # ========================================================
    # SLIDE 4: Unsupervised Learning
    # ========================================================
    s4 = prs.slides.add_slide(blank_layout)
    set_bg(s4)
    add_header(s4, "03. Paradigm 2: Unsupervised Learning", "비지도학습: 숨겨진 패턴과 차원의 발견", "유튜브 뮤직이 내 취향의 음악을 스스로 분류해내는 원리")

    l_card4 = s4.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.8), Inches(1.75), Inches(5.6), Inches(5.0))
    l_card4.fill.solid()
    l_card4.fill.fore_color.rgb = C_CARD_BG
    l_card4.line.color.rgb = C_BORDER
    tf4 = l_card4.text_frame
    tf4.word_wrap = True
    tf4.margin_left = tf4.margin_right = Inches(0.25)
    tf4.margin_top = Inches(0.2)

    p = tf4.paragraphs[0]
    p.text = "🔍 비지도학습(Unsupervised Learning)의 작동 원리"
    p.font.size = Pt(14)
    p.font.bold = True
    p.font.color.rgb = C_GOLD
    p.space_after = Pt(8)

    p = tf4.add_paragraph()
    p.text = "• 직관적 비유: '유튜브 뮤직의 추천 알고리즘'\n  아무도 '이 노래는 힙합이야, 이건 재즈야'라고 정답을 알려주지 않아도, 음악의 수십 가지 특징(BPM, 비트 에너지, 어쿠스틱 음색)을 다차원 공간에 점으로 찍어 비슷한 노래끼리 스스로 군집(Clustering)화!"
    p.font.size = Pt(11)
    p.font.color.rgb = C_WHITE
    p.space_after = Pt(8)

    p = tf4.add_paragraph()
    p.text = "• 핵심 기술: 군집화(K-Means), 차원 축소(PCA/t-SNE)\n• 대표 사례: 음원/영상 추천, 고객 세분화, 금융 이상 거래 탐지"
    p.font.size = Pt(11)
    p.font.color.rgb = C_DIM
    p.space_after = Pt(8)

    p = tf4.add_paragraph()
    p.text = "⚠️ 비지도학습의 한계:\n'데이터를 분석하고 묶는 건 잘하지만, 환경 속에서 무엇을 해야 할지 스스로 행동(Action)을 결정하진 못함!'"
    p.font.size = Pt(11)
    p.font.bold = True
    p.font.color.rgb = C_CORAL

    if os.path.exists("assets/unsupervised_learning.png"):
        s4.shapes.add_picture("assets/unsupervised_learning.png", Inches(6.8), Inches(1.75), width=Inches(5.7))

    # ========================================================
    # SLIDE 5: Reinforcement Learning (Deep Flowchart Sequence)
    # ========================================================
    s5 = prs.slides.add_slide(blank_layout)
    set_bg(s5)
    add_header(s5, "04. Main Paradigm: Reinforcement Learning", "강화학습: 스스로 부딪히며 배우는 AI 에이전트의 순서도", "자전거를 타듯 정답 없이 5단계 피드백 시퀀스로 최적 정책(Policy)을 자율 학습")

    l_card5 = s5.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.8), Inches(1.75), Inches(5.2), Inches(5.0))
    l_card5.fill.solid()
    l_card5.fill.fore_color.rgb = C_CARD_BG2
    l_card5.line.color.rgb = C_GREEN
    l_card5.line.width = Pt(1.5)
    tf5 = l_card5.text_frame
    tf5.word_wrap = True
    tf5.margin_left = tf5.margin_right = Inches(0.2)
    tf5.margin_top = Inches(0.18)

    p = tf5.paragraphs[0]
    p.text = "🌟 AI 에이전트의 5단계 의사결정 시퀀스"
    p.font.size = Pt(13.5)
    p.font.bold = True
    p.font.color.rgb = C_GREEN
    p.space_after = Pt(6)

    rl_steps = [
        ("1. 상태 인지 (State Perception)", "센서 거리 / 카메라 화면을 수치 텐서 S_t로 변환"),
        ("2. 신경망 추론 (Inference)", "DQN / Nature CNN을 거쳐 행동 가치 Q 또는 확률 π 계산"),
        ("3. 행동 결정 (Action Selection)", "탐험(Exploration)을 고려하여 최적 조작 A_t 결정 및 실행"),
        ("4. 환경 피드백 (Environment)", "물리 엔진이 다음 상태 S_{t+1} 및 보상 R_t (+ / -) 산출"),
        ("5. 손실 역전파 (Backprop)", "벨만 오차 / PPO Loss로 신경망 가중치 θ 자동 갱신"),
    ]
    for k, v in rl_steps:
        p = tf5.add_paragraph()
        p.text = f"• {k}: "
        p.font.size = Pt(10)
        p.font.bold = True
        p.font.color.rgb = C_CYAN
        run = p.add_run()
        run.text = v
        run.font.size = Pt(9.5)
        run.font.bold = False
        run.font.color.rgb = C_WHITE
        p.space_after = Pt(3)

    p = tf5.add_paragraph()
    p.text = "💡 핵심 가치: 정답 라벨링이 불가능한 자율주행, 게임, 로보틱스의 유일한 자율 해결책!"
    p.font.size = Pt(10.5)
    p.font.bold = True
    p.font.color.rgb = C_GOLD

    if os.path.exists("assets/rl_agent_flowchart.png"):
        s5.shapes.add_picture("assets/rl_agent_flowchart.png", Inches(6.3), Inches(1.75), width=Inches(6.2))

    # ========================================================
    # SLIDE 6: Neural Optimization - Forward vs Backpropagation [NEW]
    # ========================================================
    s6_bp = prs.slides.add_slide(blank_layout)
    set_bg(s6_bp)
    add_header(s6_bp, "05. Deep Learning Optimization", "신경망은 실수를 어떻게 복기하는가: 순전파 vs 역전파", "수학적 오차(Loss)를 계산하고, 원인이 된 가중치(Weight)를 거슬러 올라가 미세 조정하는 인공지능의 영점 조절 메커니즘")

    l_card_bp = s6_bp.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.8), Inches(1.75), Inches(5.6), Inches(4.3))
    l_card_bp.fill.solid()
    l_card_bp.fill.fore_color.rgb = C_CARD_BG
    l_card_bp.line.color.rgb = C_CYAN
    l_card_bp.line.width = Pt(1.5)
    tf_bp = l_card_bp.text_frame
    tf_bp.word_wrap = True
    tf_bp.margin_left = tf_bp.margin_right = Inches(0.2)
    tf_bp.margin_top = Inches(0.18)

    p = tf_bp.paragraphs[0]
    p.text = "🎯 순전파와 역전파: 사격 영점 조절의 원리"
    p.font.size = Pt(13.5)
    p.font.bold = True
    p.font.color.rgb = C_CYAN
    p.space_after = Pt(6)

    bp_items = [
        ("➡️ 1. 순전파 (Forward Pass)", "• 상태 입력(X) -> 은닉층(W·X + b) -> 행동(Q)\n• 현재 지식으로 최선의 행동을 예측 및 실행 (사격 격발)"),
        ("📏 2. 손실 계산 (Loss Function)", "• 기대 보상과 실제 결과의 차이 L = (Q_target - Q)^2\n• 표적 과녁에서 탄착군이 얼마나 빗나갔는지 오차 측정"),
        ("⬅️ 3. 역전파 & 경사하강법 (Backprop)", "• 연쇄 법칙(Chain Rule)으로 각 뉴런의 오차 기여도 역추적\n• W <- W - η(∂L/∂W) : 오차를 줄이는 반대 방향으로 가중치 수정 (조준경 영점 튜닝)"),
    ]
    for k, v in bp_items:
        p = tf_bp.add_paragraph()
        p.text = f"• {k}:"
        p.font.size = Pt(10.5)
        p.font.bold = True
        p.font.color.rgb = C_GOLD
        p_sub = tf_bp.add_paragraph()
        p_sub.text = v
        p_sub.font.size = Pt(9.5)
        p_sub.font.color.rgb = C_WHITE
        p_sub.space_after = Pt(3)

    if os.path.exists("assets/backprop_diagram.png"):
        s6_bp.shapes.add_picture("assets/backprop_diagram.png", Inches(6.8), Inches(1.75), width=Inches(5.7))

    bot_bp = s6_bp.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.8), Inches(6.15), Inches(11.733), Inches(0.9))
    bot_bp.fill.solid()
    bot_bp.fill.fore_color.rgb = RGBColor(20, 25, 45)
    bot_bp.line.color.rgb = C_CYAN
    tf_bot_bp = bot_bp.text_frame
    tf_bot_bp.word_wrap = True
    p = tf_bot_bp.paragraphs[0]
    p.text = "💡 강화학습에서의 역전파 핵심"
    p.font.size = Pt(11)
    p.font.bold = True
    p.font.color.rgb = C_CYAN
    p = tf_bot_bp.add_paragraph()
    p.text = "지도학습은 '사람의 정답지(Label)'로 역전파하지만, 강화학습은 '환경에서 직접 겪은 벨만 시간차 오차(TD-Error)'를 기준으로 스스로 가중치를 깎아냅니다!"
    p.font.size = Pt(10)
    p.font.bold = True
    p.font.color.rgb = C_WHITE

    # ========================================================
    # SLIDE 7: RL System Architecture - Env, Agent, Map, Viewer [NEW]
    # ========================================================
    s_arch = prs.slides.add_slide(blank_layout)
    set_bg(s_arch)
    add_header(
        s_arch,
        "06. RL System Architecture",
        "강화학습 프로젝트의 4대 핵심 뼈대: Env, Agent, Map, Viewer",
        "Gym 표준 인터페이스를 기반으로 환경(규칙)과 에이전트(두뇌)를 철저히 분리한 소프트웨어 아키텍처"
    )

    if os.path.exists("assets/rl_architecture_diagram.png"):
        s_arch.shapes.add_picture("assets/rl_architecture_diagram.png", Inches(0.8), Inches(1.75), width=Inches(11.733))

    bot_arch = s_arch.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.8), Inches(6.15), Inches(11.733), Inches(0.9))
    bot_arch.fill.solid()
    bot_arch.fill.fore_color.rgb = RGBColor(16, 32, 48)
    bot_arch.line.color.rgb = C_CYAN
    tf_bot_arch = bot_arch.text_frame
    tf_bot_arch.word_wrap = True
    p = tf_bot_arch.paragraphs[0]
    p.text = "💡 아키텍처 설계 핵심 (Modularity & Reusability)"
    p.font.size = Pt(11)
    p.font.bold = True
    p.font.color.rgb = C_CYAN
    p = tf_bot_arch.add_paragraph()
    p.text = "환경(Env: 물리/보상)과 에이전트(Agent: 신경망/역전파)가 완벽히 분리되어 있어, 동일한 PPO/DQN 두뇌를 자율주행, 슈퍼마리오, 서바이버에 즉시 교체 이식할 수 있습니다!"
    p.font.size = Pt(10)
    p.font.bold = True
    p.font.color.rgb = C_WHITE

    # ========================================================
    # SLIDE 8: Project 1 - AutoRacer-DQN Architecture & Live Demo
    # ========================================================
    s6 = prs.slides.add_slide(blank_layout)
    set_bg(s6)
    add_header(s6, "07. Project 1: Sensor-based Control", "자율주행차(AutoRacer)는 어떻게 15바퀴를 돌았나?", "7채널 라이다 센서 텐서와 Double DQN을 결합한 연속 무사고 완주 시스템")

    l_card6 = s6.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.8), Inches(1.75), Inches(5.6), Inches(4.3))
    l_card6.fill.solid()
    l_card6.fill.fore_color.rgb = C_CARD_BG
    l_card6.line.color.rgb = C_BORDER
    tf6 = l_card6.text_frame
    tf6.word_wrap = True
    tf6.margin_left = tf6.margin_right = Inches(0.2)
    tf6.margin_top = Inches(0.18)

    p = tf6.paragraphs[0]
    p.text = "⚙️ AutoRacer 텐서(Tensor) 및 신경망 구조"
    p.font.size = Pt(13.5)
    p.font.bold = True
    p.font.color.rgb = C_CYAN
    p.space_after = Pt(6)

    tensor_autoracer = [
        ("📥 입력 텐서 (Input Tensor)", "Shape: (B, 9)\n• 7채널 라이다 센서 (L-80, L-50, L-25, L-0, L+25, L+50, L+80)\n• 차량 속도(Speed) + 코너 곡률 예견(Curve1, Curve2)"),
        ("📤 출력 텐서 (Output Tensor)", "Shape: (B, 5) - Q-Values\n• 5가지 행동 가치 [좌회전, 우회전, 직진(Gas), 감속(Brake), 타성(Coast)]\n• 가장 높은 Q값을 가진 최적 행동 a = argmax Q(s, a) 실행"),
        ("🎯 핵심 돌파구", "원거리 코너 예견 감속 제어 (급커브 직전 엑셀 OFF)\n-> 복합 곡선 트랙 연속 15바퀴 무사고 완주 성공!"),
    ]
    for k, v in tensor_autoracer:
        p = tf6.add_paragraph()
        p.text = f"• {k}:"
        p.font.size = Pt(10.5)
        p.font.bold = True
        p.font.color.rgb = C_GOLD
        p_sub = tf6.add_paragraph()
        p_sub.text = v
        p_sub.font.size = Pt(9.5)
        p_sub.font.color.rgb = C_WHITE
        p_sub.space_after = Pt(4)

    if os.path.exists("assets/autoracer_screenshot.png"):
        s6.shapes.add_picture("assets/autoracer_screenshot.png", Inches(6.8), Inches(1.75), width=Inches(5.7))

    demo6 = s6.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.8), Inches(6.15), Inches(11.733), Inches(0.9))
    demo6.fill.solid()
    demo6.fill.fore_color.rgb = RGBColor(10, 45, 30)
    demo6.line.color.rgb = C_GREEN
    tf_dm6 = demo6.text_frame
    tf_dm6.word_wrap = True
    p = tf_dm6.paragraphs[0]
    p.text = "🎬 [LIVE DEMO 1] 자율주행 15바퀴 완주 챔피언 실시간 라이브 시연"
    p.font.size = Pt(11)
    p.font.bold = True
    p.font.color.rgb = C_GREEN
    p = tf_dm6.add_paragraph()
    p.text = "터미널 실행 명령어: cd AutoRacer-DQN && python play.py"
    p.font.size = Pt(11)
    p.font.bold = True
    p.font.color.rgb = C_WHITE

    # ========================================================
    # SLIDE 9: Project 1 - AutoRacer-DQN Reward & Penalty Engineering
    # ========================================================
    s7_rp = prs.slides.add_slide(blank_layout)
    set_bg(s7_rp)
    add_reward_penalty_slide(
        s7_rp,
        "08. Project 1 Reward Engineering",
        "자율주행차의 보상과 패널티: 15바퀴 무사고의 비결",
        "속도 향상과 코너 안정성 사이의 딜레마를 해결한 정밀 보상 함수 설계",
        rewards=[
            ("고속 전진 속도 보상", "R += v * 0.15", "차가 앞으로 빠르게 달릴수록 속도에 비례해 매 스텝 득점"),
            ("체크포인트 & 랩 완주", "R += +5.0 / +100.0", "트랙 코스를 순서대로 통과할 때마다 마일스톤 보상 지급"),
            ("트랙 중앙선 유지 보너스", "R += (1 - d_center) * 0.05", "벽에 붙지 않고 트랙 한가운데 안전 구역을 달릴 때 가산점"),
            ("코너 예견 감속 안정성", "R += +0.10 (Brake on Curve)", "40m 전방 급커브 감지 시 미리 감속하면 코너링 안정성 보너스"),
        ],
        penalties=[
            ("벽 충돌 및 트랙 이탈", "R += -15.0 (Done = True)", "트랙 가드레일 접촉 시 강력 감점과 함께 에피소드 즉시 종료"),
            ("역주행 및 후진", "R += -0.50 per step", "체크포인트를 거꾸로 주행하거나 뒤로 갈 때 강력한 벌점"),
            ("제자리 정지 (Stalling)", "R += -0.10 if speed < 0.5", "부딪히지 않으려고 멈춰 서 있는 소극적 꼼수 차단"),
            ("벽 접근 위험 경고", "R -= (15 - d_wall) * 0.02", "벽과 거리가 15px 이내로 좁혀지면 점진적 위험 감점 부여"),
        ],
        insight_title="핵심 인사이트: 제자리 정지 버그(Zero Speed Trap)의 극복",
        insight_desc="초기 모델은 벽에 부딪혀 패널티를 받는 것이 무서워 출발선에서 아예 멈춰 섰습니다. 정지 패널티(-0.10)와 고속 전진 보상을 결합하여 '안전하게 고속으로 질주'하는 최적 정책을 유도했습니다."
    )

    # ========================================================
    # SLIDE 10: Project 2 - SuperMario-PPO Architecture & Vision
    # ========================================================
    s8 = prs.slides.add_slide(blank_layout)
    set_bg(s8)
    add_header(s8, "09. Project 2: Vision-based RL", "마리오에게 닌텐도 패미컴 화면을 보여주다", "8-Frame Stack 시각 텐서와 Nature CNN + PPO를 활용한 1-1 ~ 1-4 자율 클리어")

    l_card8 = s8.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.8), Inches(1.75), Inches(5.6), Inches(4.3))
    l_card8.fill.solid()
    l_card8.fill.fore_color.rgb = C_CARD_BG
    l_card8.line.color.rgb = C_BORDER
    tf8 = l_card8.text_frame
    tf8.word_wrap = True
    tf8.margin_left = tf8.margin_right = Inches(0.2)
    tf8.margin_top = Inches(0.18)

    p = tf8.paragraphs[0]
    p.text = "👀 SuperMario 텐서(Tensor) 및 비전 파이프라인"
    p.font.size = Pt(13.5)
    p.font.bold = True
    p.font.color.rgb = C_CYAN
    p.space_after = Pt(6)

    tensor_mario = [
        ("📥 입력 텐서 (Input Tensor)", "Shape: (B, 8, 84, 84)\n• 8연속 흑백 프레임 스택 (t-7 ~ t)\n• 점프 체공 궤적, 가속도, 굼바 이동 속도를 텐서 1개로 인지!"),
        ("🧠 두뇌 (DeepMind Nature CNN)", "Conv2D(32) -> Conv2D(64) -> Conv2D(64) -> Linear(512)\n• 블록 모서리, 파이프, 적의 형태를 시각적 특징으로 추출"),
        ("📤 출력 텐서 (Output Tensor)", "• Actor Head: Shape (B, 8) - 8개 조이패드 행동 확률 분포 π(a|s)\n• Critic Head: Shape (B, 1) - 현재 상태의 가치 V(s)"),
    ]
    for k, v in tensor_mario:
        p = tf8.add_paragraph()
        p.text = f"• {k}:"
        p.font.size = Pt(10.5)
        p.font.bold = True
        p.font.color.rgb = C_GOLD
        p_sub = tf8.add_paragraph()
        p_sub.text = v
        p_sub.font.size = Pt(9.5)
        p_sub.font.color.rgb = C_WHITE
        p_sub.space_after = Pt(4)

    if os.path.exists("assets/mario_screenshot.png"):
        s8.shapes.add_picture("assets/mario_screenshot.png", Inches(6.8), Inches(1.75), width=Inches(5.7))

    demo8 = s8.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.8), Inches(6.15), Inches(11.733), Inches(0.9))
    demo8.fill.solid()
    demo8.fill.fore_color.rgb = RGBColor(45, 35, 10)
    demo8.line.color.rgb = C_GOLD
    tf_dm8 = demo8.text_frame
    tf_dm8.word_wrap = True
    p = tf_dm8.paragraphs[0]
    p.text = "🎬 [LIVE DEMO 2] 60 FPS 실시간 8-Frame Vision HUD 마리오 시연"
    p.font.size = Pt(11)
    p.font.bold = True
    p.font.color.rgb = C_GOLD
    p = tf_dm8.add_paragraph()
    p.text = "터미널 실행 명령어: cd SuperMario-PPO && python play.py --stage 1-1"
    p.font.size = Pt(11)
    p.font.bold = True
    p.font.color.rgb = C_WHITE

    # ========================================================
    # SLIDE 11: Project 2 - SuperMario-PPO Reward & Penalty Engineering
    # ========================================================
    s9_rp = prs.slides.add_slide(blank_layout)
    set_bg(s9_rp)
    add_reward_penalty_slide(
        s9_rp,
        "10. Project 2 Reward Engineering",
        "슈퍼마리오의 보상과 패널티: 깃대를 향한 질주",
        "낙사와 굼바를 피해 깃대(Flagpole)까지 도달시키는 정밀 보상 설계",
        rewards=[
            ("우측 전진 거리 델타", "R += Δx * 0.20", "오른쪽으로 나아간 거리(px)만큼 매 프레임 즉각 보상 지급"),
            ("깃대(Flagpole) 터치", "R += +500.0 (Stage Clear)", "스테이지 최종 목표 달성 시 초대형 잭팟 보너스 부여"),
            ("굼바 밟기 처치", "R += +15.0 per Stomp", "점프로 굼바를 밟아 죽이면 위험 제거 가산점 지급"),
            ("슈퍼버섯 획득 & 변신", "R += +25.0 & Big Mario", "물음표 블록에서 나온 버섯 획득 시 대형 변신 및 실드 보상"),
        ],
        penalties=[
            ("낙사 및 굼바 충돌 사망", "R += -25.0 (Done = True)", "낭떠러지에 빠지거나 적에게 닿아 죽으면 강력 감점 및 리셋"),
            ("정체 및 멍때리기 (Stuck)", "R -= 0.02 (Timeout 350f)", "350프레임(약 6초) 동안 전진이 없으면 타임아웃으로 강제 리셋"),
            ("불필요한 좌측 후퇴", "R += -0.05 per Step", "왼쪽으로 되돌아가는 행동을 억제하여 전진 본능 유지"),
            ("시간 지연 패널티", "R += -0.001 per Frame", "빠르고 민첩하게 스테이지를 돌파하도록 미세 시간 감점"),
        ],
        insight_title="핵심 인사이트: 깃대 도달 후 행동 굳어짐(Policy Collapse) 방지",
        insight_desc="깃대 보상 500점을 받자마자 흥분해서 '우측 대시' 확률이 99.9%로 치솟아 점프를 잊어버리는 정책 붕괴가 발생했습니다. Logit Clamping([-5, 5])을 통해 항상 15%의 점프 탐험 여지를 보장하여 해결했습니다."
    )

    # ========================================================
    # SLIDE 12: SuperMario Troubleshooting & Items
    # ========================================================
    s10 = prs.slides.add_slide(blank_layout)
    set_bg(s10)
    add_header(s10, "11. Project 2 Troubleshooting", "깃대를 잡더니 고장났다? (실전 트러블슈팅)", "정책 붕괴(Policy Collapse) 방지, 슈퍼버섯 아이템 보상 및 피격 실드 보호 시스템")

    cards10 = [
        {
            "title": "💥 1. 깃대 찍고 우측대시 100% 굳어짐 (정책 붕괴, Policy Collapse)",
            "desc": "• 현상: 깃대 보상 500점을 받자마자 흥분해서 우측대시 확률이 99.9%로 고착되어 점프를 영구히 안 함!\n• 해결: Logit Clamping([-5, 5])을 걸어 특정 행동 몰빵을 방지하고 항상 15~20%의 점프 탐험 여지를 보장!",
            "border": C_CORAL,
        },
        {
            "title": "⏱️ 2. 파이프 앞 멍하니 대기 & 도약력 버프",
            "desc": "• 현상: 파이프 앞에서 전진을 못하면 멍하니 시간만 낭비\n• 해결: 6초간 전진 없으면 즉시 리셋하는 Stuck Detection 탑재 + 높은 64px 파이프도 여유롭게 넘는 High Jump 버프!",
            "border": C_GOLD,
        },
        {
            "title": "🍄 3. 슈퍼버섯 아이템 & 대형 마리오 변신",
            "desc": "• 메커니즘: 물음표 블록을 치면 버섯이 튀어나오고, 먹으면 +25.0점 대형 보너스 & 16x32 대형 마리오 변신!\n• 생존 실드: 굼바에게 부딪혀도 즉사하지 않고 꼬마 마리오로 작아지며 무적 상태로 질주!",
            "border": C_GREEN,
        }
    ]

    for i, c in enumerate(cards10):
        cy = Inches(1.75 + i * 1.7)
        card = s10.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.8), cy, Inches(11.733), Inches(1.5))
        card.fill.solid()
        card.fill.fore_color.rgb = C_CARD_BG
        card.line.color.rgb = c["border"]
        card.line.width = Pt(1.5)

        tf = card.text_frame
        tf.word_wrap = True
        tf.margin_left = tf.margin_right = Inches(0.2)
        tf.margin_top = Inches(0.12)

        p = tf.paragraphs[0]
        p.text = c["title"]
        p.font.size = Pt(13.5)
        p.font.bold = True
        p.font.color.rgb = c["border"]

        p = tf.add_paragraph()
        p.text = c["desc"]
        p.font.size = Pt(10.5)
        p.font.color.rgb = C_WHITE

    # ========================================================
    # SLIDE 13: Multi-Stage Transfer Learning
    # ========================================================
    s11 = prs.slides.add_slide(blank_layout)
    set_bg(s11)
    add_header(s11, "12. Multi-Stage Transfer Learning", "1-1을 깬 마리오의 뇌를 1-2(지하), 1-4(쿠파성)로 전이하다", "기존 챔피언 지능을 승계하여 10배 빠르게 새로운 맵을 정복하는 전이 학습(Transfer Learning)")

    l_card11 = s11.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.8), Inches(1.75), Inches(5.6), Inches(4.8))
    l_card11.fill.solid()
    l_card11.fill.fore_color.rgb = C_CARD_BG
    l_card11.line.color.rgb = C_BORDER
    tf11 = l_card11.text_frame
    tf11.word_wrap = True
    tf11.margin_left = tf11.margin_right = Inches(0.25)
    tf11.margin_top = Inches(0.2)

    p = tf11.paragraphs[0]
    p.text = "🎓 전이 학습 (Transfer Learning)의 위력"
    p.font.size = Pt(14)
    p.font.bold = True
    p.font.color.rgb = C_GOLD
    p.space_after = Pt(6)

    p = tf11.add_paragraph()
    p.text = "• 1-1 지상 초원에서 완성된 챔피언 가중치(champion.pth)에는 점프 감각과 굼바 밟기 지능이 100% 각인되어 있음."
    p.font.size = Pt(11)
    p.font.color.rgb = C_WHITE
    p.space_after = Pt(6)

    p = tf11.add_paragraph()
    p.text = "• 1-2 지하 동굴(천장 블록 지형)과 1-4 쿠파성(용암 & 32x32 쿠파 보스)에 들어갈 때, 0부터 배우지 않고 기존 뇌를 장착해 새로운 지형만 10배 빠른 속도로 초고속 정복!"
    p.font.size = Pt(11)
    p.font.bold = True
    p.font.color.rgb = C_CYAN
    p.space_after = Pt(8)

    p = tf11.add_paragraph()
    p.text = "🎬 지하 동굴 시연: python play.py --stage 1-2\n🎬 쿠파성 보스 시연: python play.py --stage 1-4"
    p.font.size = Pt(10.5)
    p.font.color.rgb = C_GOLD

    if os.path.exists("assets/transfer_learning.png"):
        s11.shapes.add_picture("assets/transfer_learning.png", Inches(6.8), Inches(1.75), width=Inches(5.7))

    # ========================================================
    # SLIDE 14: Project 3 - Survivor-PPO Architecture & Live Demo
    # ========================================================
    s12 = prs.slides.add_slide(blank_layout)
    set_bg(s12)
    add_header(s12, "13. Project 3: 360° Bullet Hell Survival", "뱀파이어 서바이벌: 360도 전방위 레이더와 자율 생존", "64차원 레이더/상태 벡터와 PPO를 결합한 탄막 회피, 보석 파밍, 카이팅 시스템")

    l_card12 = s12.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.8), Inches(1.75), Inches(5.6), Inches(4.3))
    l_card12.fill.solid()
    l_card12.fill.fore_color.rgb = C_CARD_BG
    l_card12.line.color.rgb = C_BORDER
    tf12 = l_card12.text_frame
    tf12.word_wrap = True
    tf12.margin_left = tf12.margin_right = Inches(0.2)
    tf12.margin_top = Inches(0.18)

    p = tf12.paragraphs[0]
    p.text = "🧛 Survivor-PPO 텐서 및 360° 센서 구조"
    p.font.size = Pt(13.5)
    p.font.bold = True
    p.font.color.rgb = C_CYAN
    p.space_after = Pt(6)

    tensor_survivor = [
        ("📥 입력 텐서 (Input Tensor)", "Shape: (B, 64)\n• 36-ray 몬스터 위험 레이더 (10° 간격)\n• 16-ray 전장 경험치 보석 군집 밀집도 레이더 (22.5° 간격)\n• 4-Wall 거리 + 8차원 상태(HP, 렙, GPS 보석 나침반 g_dx, g_dy)"),
        ("📤 출력 텐서 (Output Tensor)", "• Actor Head: Shape (B, 9) - 8방향 이동 + 제자리 정지\n• Critic Head: Shape (B, 1) - 기대 생존 가치 V(s)"),
        ("⏱️ 무제한 끝장 생존 (Endless)", "60초 타임아웃 제거 -> HP가 0이 될 때까지 무한 생존!\n128스텝마다 실시간 온라인 PPO 가중치 갱신"),
    ]
    for k, v in tensor_survivor:
        p = tf12.add_paragraph()
        p.text = f"• {k}:"
        p.font.size = Pt(10.5)
        p.font.bold = True
        p.font.color.rgb = C_GOLD
        p_sub = tf12.add_paragraph()
        p_sub.text = v
        p_sub.font.size = Pt(9.5)
        p_sub.font.color.rgb = C_WHITE
        p_sub.space_after = Pt(4)

    if os.path.exists("assets/survivor_screenshot.png"):
        s12.shapes.add_picture("assets/survivor_screenshot.png", Inches(6.8), Inches(1.75), width=Inches(5.7))

    demo12 = s12.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.8), Inches(6.15), Inches(11.733), Inches(0.9))
    demo12.fill.solid()
    demo12.fill.fore_color.rgb = RGBColor(45, 15, 35)
    demo12.line.color.rgb = RGBColor(255, 100, 180)
    tf_dm12 = demo12.text_frame
    tf_dm12.word_wrap = True
    p = tf_dm12.paragraphs[0]
    p.text = "🎬 [LIVE DEMO 3] 60 FPS 360° 탄막 회피 & 보석 사냥꾼 서바이버 실시간 시연"
    p.font.size = Pt(11)
    p.font.bold = True
    p.font.color.rgb = RGBColor(255, 120, 200)
    p = tf_dm12.add_paragraph()
    p.text = "터미널 실행 명령어: cd Survivor-PPO && python play.py"
    p.font.size = Pt(11)
    p.font.bold = True
    p.font.color.rgb = C_WHITE

    # ========================================================
    # SLIDE 15: Project 3 - Survivor-PPO Reward & Penalty Engineering
    # ========================================================
    s13_rp = prs.slides.add_slide(blank_layout)
    set_bg(s13_rp)
    add_reward_penalty_slide(
        s13_rp,
        "14. Project 3 Reward Engineering",
        "서바이버의 보상과 패널티: 보석 사냥꾼과 탄막 회피",
        "캠핑(말뚝 딜) 꼼수를 타파하고 적극적 전장 탐험과 보석 파밍을 유도한 PBRS 보상 설계",
        rewards=[
            ("GPS 보석 추적 거리 델타", "R += Δd_gem * 0.85", "보석을 향해 달려갈 때 매 스텝 +3.06점 초강력 연속 중력 보상!"),
            ("보석 흡입 & 공격력 버프", "R += +50.0 * val + 25.0", "보석 1개당 +75점~+525점 초대형 도파민 보상 & 영구 딜 버프"),
            ("레벨업 & 무기 진화", "R += +60.0 (Heal +15)", "레벨업 시 무기 자동 업그레이드 및 HP 회복 보너스"),
            ("전장 48개 구역 탐험", "R += +0.50 per Sector", "새로운 미개척 섹터를 밟을 때마다 전장 개척 가산점"),
        ],
        penalties=[
            ("플레이어 사망 (HP = 0)", "R += -25.0 (Episode End)", "몬스터 떼에 압사당해 체력이 0이 되면 감점 및 리셋"),
            ("외곽 벽면 충돌 (Wall Crash)", "R -= 10.0 per Bump", "벽에 닿을 때마다 -10.0점 강력 전기 충격 & 중앙 탄성 튕김"),
            ("보석 방치 제자리 캠핑", "R -= 0.50 if gems exist", "바닥에 보석이 있는데 제자리에 서 있으면 초강력 벌점 부과"),
            ("4대 모서리 포위 데드존", "R -= 1.00 (Corner Trap)", "구석에 갇혀 포위당하지 않도록 코너 진입 시 매 스텝 -1.0점 감점"),
        ],
        insight_title="핵심 인사이트: 정적 거리 보상(Static Distance) 버그와 PBRS 도입",
        insight_desc="보석 근처에 서 있기만 해도 보상을 주면 '보석 옆에 말뚝을 박는 치명적 버그'가 생깁니다. 거리 변화량(Potential-Based Δd)을 주어 실제로 보석을 향해 '달려갈 때만' 보상을 줌으로써 완벽한 보석 사냥꾼 AI를 완성했습니다."
    )

    # ========================================================
    # SLIDE 16: Comparative Reward Engineering Matrix
    # ========================================================
    s14_mx = prs.slides.add_slide(blank_layout)
    set_bg(s14_mx)
    add_header(s14_mx, "15. Reward Design Principles", "강화학습의 성패를 가르는 3대 보상 설계 원칙", "Sparse vs Dense Reward, Potential-Based Shaping, 그리고 보상 해킹(Reward Hacking) 극복기")

    matrix_cards = [
        {
            "title": "🎯 1. 희소 보상 vs 밀집 보상 (Sparse vs Dense)",
            "desc": "• Sparse Reward: '골인할 때만 +100점' 주면 초기에 우연히 골인하기 전까지 영원히 학습 불가!\n• Dense Shaping: '전진 거리(Δx)', '속도(v)', '보석 접근(Δd)'처럼 매 스텝 즉각적 피드백을 주어야 빠르고 안정적인 수렴 달성!",
            "border": C_CYAN
        },
        {
            "title": "🧲 2. 위치 기반 보상 vs 변화량 기반 보상 (PBRS)",
            "desc": "• Static Reward 위험: '목표 근처에 있으면 +점수' -> 목표 옆에 가만히 서 있는 꼼수(Camping) 발생!\n• Potential-Based Shaping: '목표와의 거리가 좁혀질 때만 +점수' (Δd = d_prev - d_curr) -> 끊임없이 목표로 전진!",
            "border": C_GOLD
        },
        {
            "title": "🛡️ 3. 보상 해킹(Reward Hacking) 방지 노하우",
            "desc": "• AI는 항상 가장 편한 꼼수를 찾음 (마리오의 뒤로 걷기, 자율주행차의 제자리 정지, 서바이버의 말뚝 딜)\n• 방지책: Stationary Penalty(-), Logit Clamping([-5, 5]), 전진 유도 항을 결합한 다면적 견제 장치 필수!",
            "border": C_GREEN
        }
    ]

    for i, mc in enumerate(matrix_cards):
        cx = Inches(0.8 + i * 3.95)
        card = s14_mx.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, cx, Inches(1.75), Inches(3.8), Inches(4.35))
        card.fill.solid()
        card.fill.fore_color.rgb = C_CARD_BG2
        card.line.color.rgb = mc["border"]
        card.line.width = Pt(1.5)

        tf = card.text_frame
        tf.word_wrap = True
        tf.margin_left = tf.margin_right = Inches(0.2)
        tf.margin_top = Inches(0.2)

        p = tf.paragraphs[0]
        p.text = mc["title"]
        p.font.size = Pt(13)
        p.font.bold = True
        p.font.color.rgb = mc["border"]
        p.space_after = Pt(10)

        p = tf.add_paragraph()
        p.text = mc["desc"]
        p.font.size = Pt(10.2)
        p.font.color.rgb = C_WHITE

    b_sum = s14_mx.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.8), Inches(6.25), Inches(11.733), Inches(0.82))
    b_sum.fill.solid()
    b_sum.fill.fore_color.rgb = RGBColor(18, 32, 48)
    b_sum.line.color.rgb = C_CYAN
    tf_bs = b_sum.text_frame
    tf_bs.word_wrap = True
    p = tf_bs.paragraphs[0]
    p.text = "💡 결론: '강화학습의 80%는 보상 함수 엔지니어링이다.' AI가 의도치 않은 꼼수에 빠지지 않도록 정교한 밀당 설계가 핵심!"
    p.alignment = PP_ALIGN.CENTER
    p.font.size = Pt(11)
    p.font.bold = True
    p.font.color.rgb = C_GOLD

    # ========================================================
    # SLIDE 17: Conclusion, Multi-Agent Scalability & Q&A
    # ========================================================
    s15 = prs.slides.add_slide(blank_layout)
    set_bg(s15)
    add_header(
        s15,
        "16. Conclusion & Industrial Scalability",
        "외우는 AI에서 문제를 해결하는 능동형 Agent로",
        "8-스크린 병렬 강화학습(MultiPPO)부터 현대차 아틀라스 4,096대 GPU 시뮬레이션까지"
    )

    # Left Column: Multi-Mario 8-Parallel Vectorized Live UI Screenshot
    img_box = s15.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.8), Inches(1.75), Inches(5.8), Inches(3.95))
    img_box.fill.solid()
    img_box.fill.fore_color.rgb = C_CARD_BG2
    img_box.line.color.rgb = C_CYAN
    img_box.line.width = Pt(1.5)

    tf_ib = img_box.text_frame
    tf_ib.word_wrap = True
    tf_ib.margin_left = tf_ib.margin_right = Inches(0.15)
    tf_ib.margin_top = Inches(0.12)
    p = tf_ib.paragraphs[0]
    p.text = "🎮 SuperMario-MultiPPO (8-Parallel Vectorized RL)"
    p.font.size = Pt(13)
    p.font.bold = True
    p.font.color.rgb = C_CYAN

    # Embed Screenshot
    if os.path.exists("assets/mario_multi_parallel.png"):
        s15.shapes.add_picture(
            "assets/mario_multi_parallel.png",
            Inches(0.95),
            Inches(2.15),
            width=Inches(5.5),
            height=Inches(3.1)
        )

    p_cap = tf_ib.add_paragraph()
    p_cap.text = "8개 독립 프로세스 동시 실행 • Apple Silicon MPS 가속 • 실시간 60 FPS 마스터 HUD"
    p_cap.font.size = Pt(9.5)
    p_cap.font.color.rgb = C_GOLD
    p_cap.space_before = Pt(230)

    # Right Column: 2 Scalability Cards (Parallel RL Innovation & Industrial Robotics)
    rc_cards = [
        {
            "title": "1. 대규모 병렬 학습의 혁신 (Vectorized Env) ⚡",
            "bullets": [
                "• 경험의 상관관계 분산(i.i.d): 8명의 마리오가 각자 다른 구간(점프/대시/장애물)을 동시 탐색하여 정책 붕괴 원천 차단",
                "• 8배 고속 수집: 1시간 만에 8시간 치 비전 텐서를 병렬 수집하여 1개의 Nature CNN 가중치로 초고속 역전파",
                "• 하드웨어 가속: Apple Silicon MPS / NVIDIA CUDA GPU 가속 연동",
            ],
            "color": C_GOLD,
            "top": Inches(1.75),
            "height": Inches(1.9)
        },
        {
            "title": "2. 현대차 아틀라스 & 로보틱스 산업 확장 🤖",
            "bullets": [
                "• 대규모 시뮬레이션: NVIDIA Isaac Sim에서 4,096대 로봇 동시 가상 배치",
                "• Sim-to-Real 압축: 단 2~3시간 만에 수백 년 치 보행/작업 데이터 학습",
                "• 차세대 응용: 자율주행 경로 예측, 6축 관절 제어, 스마트 팩토리 공정 최적화",
            ],
            "color": C_GREEN,
            "top": Inches(3.8),
            "height": Inches(1.9)
        }
    ]

    for rc in rc_cards:
        card = s15.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(6.8), rc["top"], Inches(5.733), rc["height"])
        card.fill.solid()
        card.fill.fore_color.rgb = C_CARD_BG2
        card.line.color.rgb = rc["color"]
        card.line.width = Pt(1.5)

        tf = card.text_frame
        tf.word_wrap = True
        tf.margin_left = tf.margin_right = Inches(0.2)
        tf.margin_top = Inches(0.12)

        p = tf.paragraphs[0]
        p.text = rc["title"]
        p.font.size = Pt(12.5)
        p.font.bold = True
        p.font.color.rgb = rc["color"]
        p.space_after = Pt(4)

        for b in rc["bullets"]:
            p = tf.add_paragraph()
            p.text = b
            p.font.size = Pt(10.2)
            p.font.color.rgb = C_WHITE
            p.space_after = Pt(2)

    # Bottom Banner: Q&A
    qa_box = s15.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.8), Inches(5.90), Inches(11.733), Inches(0.95))
    qa_box.fill.solid()
    qa_box.fill.fore_color.rgb = RGBColor(16, 36, 52)
    qa_box.line.color.rgb = C_CYAN
    tf_qa = qa_box.text_frame
    tf_qa.word_wrap = True
    p = tf_qa.paragraphs[0]
    p.text = "💬 Q & A  |  질의응답 및 자유 토론"
    p.alignment = PP_ALIGN.CENTER
    p.font.size = Pt(15)
    p.font.bold = True
    p.font.color.rgb = C_CYAN
    p = tf_qa.add_paragraph()
    p.text = "자율주행 DQN • 슈퍼마리오 비전 PPO • 360° 탄막 서바이버 PPO • 대규모 병렬 강화학습 (경청해 주셔서 감사합니다!)"
    p.alignment = PP_ALIGN.CENTER
    p.font.size = Pt(10.5)
    p.font.color.rgb = C_WHITE

    prs.save(OUTPUT_FILE)
    print(f"✓ 각 프로젝트 보상/패널티 상세 슬라이드가 완비된 PPT 생성 완료: {OUTPUT_FILE} (총 17장)")


if __name__ == "__main__":
    create_full_presentation()
