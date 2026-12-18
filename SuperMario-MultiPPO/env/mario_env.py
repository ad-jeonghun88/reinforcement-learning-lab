"""
Authentic Super Mario Bros Multi-Stage Environment:
1. Supports World 1-1 (Overworld), World 1-2 (Underground), World 1-4 (Bowser Castle), and 'all' (Sequential Campaign).
2. Automatically loads official gym-super-mario-bros if installed.
3. High-fidelity 16x16 / 16x32 NES 8-bit Sprite Engine with Transfer Learning support.
"""

import math
import random
from typing import Tuple, Dict, Any, Optional, Set, List
import numpy as np

from env.actions import NES_ACTIONS, NUM_ACTIONS
from env.wrappers import FrameStackWrapper

# Terminal rewards (reward v6, see REWARD_ENGINEERING_HISTORY.txt).
# Progress pays +1 per pixel, so an episode that dies at x=800 has already banked ~+800.
# The old -40 death penalty cost only ~5% of that, which made reckless dash-jump spamming
# the best strategy. -250 makes a death cost about as much as 250 px of progress.
# v12: raised to 500 to match the pit and stuck penalties. At 250 an enemy collision was the
# cheapest way to end an episode, and the v11 best (update 1200, 5 stochastic episodes per
# stage) ran into enemies in 4/5 episodes on 1-1 and 3/5 on 1-4.
DEATH_PENALTY = 500.0
# Falling into a pit costs more than other deaths (reward v9). 15 of 19 deaths of the v8 best
# model (update 60, 5 stochastic episodes per stage) were pits.
PIT_DEATH_PENALTY = 500.0
# Must be at least the LARGEST death penalty, or standing still until the stuck timeout becomes
# a cheaper way out than risking a jump (the v4 "버티기 꼼수"). v9 raised PIT_DEATH_PENALTY to
# 500 but left this at 250, and v10 learned to wait at pit / lava edges in 1-2 and 1-4 until
# the timeout (most evaluation episodes there ended "stuck"). Enforced by a unit test.
STUCK_PENALTY = 500.0

# Enemy rewards (reward v10). Passing a live goomba without touching it used to earn nothing,
# so dodging was never praised. Stomping stays above passing so it is still preferred.
GOOMBA_PASS_REWARD = 10.0
GOOMBA_STOMP_REWARD = 25.0
# Super Mario hit by a goomba only shrank, at no cost, so it could bump into enemies freely.
SUPER_HIT_PENALTY = 50.0
# Paid once per pipe passed. Before v10 the +2 was paid on every forward frame once any pipe
# had been passed, roughly adding +2 per frame for the rest of the stage (unintended).
PIPE_CLEAR_REWARD = 2.0
# (v17) Paid once per pit / lava gap when Mario lands on solid ground past its far edge. Before
# this, a doomed jump earned the same in-air progress as a good one until the fall, so the only
# signal was the delayed -500 and pit falls stayed the top cause of death (v16: 79 of 120
# evaluation episodes over 5 evaluations). Between the goomba rewards (10/25) and the pit
# death penalty (500).
PIT_CLEAR_REWARD = 100.0
CLEAR_REWARD = 150.0
CLEAR_REWARD_SUPER = 300.0

# Jump cost, charged once per take-off (reward v7).
# The previous model took off every ~20 agent steps (bunny-hopping), and one ~20-step arc
# earns ~+260 progress reward, so the old -0.5 was ~0.2% of it. -20 is ~8%: blind hops get
# expensive, while a hop that avoids a death (-250) is still clearly worth it.
JUMP_PENALTY = 20.0
# Smaller cost when a goomba / pipe / pit / '?' block is ahead. Never a bonus: the old +0.2
# rewarded spam because the "obstacle ahead" windows (26-75 px) are wide.
JUMP_PENALTY_NEAR_OBSTACLE = 2.0

# Per-frame bonus for running forward on the ground (reward v8). Only paid when the frame
# also made new forward progress, so standing still on the ground earns nothing.
# Max dash speed is 2.4 px/frame (+2.4 progress, +0.96 velocity reward), so 2.5 adds ~74%
# for staying on the ground; a ~60-frame hop forgoes ~150 on top of the take-off cost. Still
# well below any death penalty (500), so jumping over a goomba or pit stays worth it. Progress
# only counts new max x, so this cannot be farmed by running back and forth.
# v14: raised from 0.8 (v13, ~24%), which did not reduce jumps per stage in 200 updates.
GROUND_RUN_REWARD = 2.5

# 1-4 Bowser walks back and forth on the bridge only, as on the NES. He used to walk left with no
# limit and was already over the last lava pool (x 2000-2085) by the time Mario got there, so
# crossing it landed on Bowser and waiting ran into the stuck timeout: v17 ended 5/10 evaluation
# episodes "stuck" there with Bowser at x~2000. The left bound leaves ~90 px of landing room
# past the lava (Bowser hit box is +/-24 px); the right bound keeps him clear of the axe (2600).
BOWSER_PATROL_MIN_X = 2200.0
BOWSER_PATROL_MAX_X = 2420.0

# Goomba sprite width. Goombas turn back at a pit edge instead of walking across it: they have no
# gravity, so they used to float over pits / lava and wait on the landing spot. v17 ended 4/10
# 1-4 evaluation episodes hitting the goomba that had crossed the first lava pool (x ~740).
GOOMBA_WIDTH_PX = 16.0

# 1985 NES Color Palette
NES_SKY = (92, 148, 252)
NES_BLACK = (0, 0, 0)
NES_CASTLE_BG = (24, 0, 0)
NES_GROUND_ORANGE = (228, 144, 48)
NES_GROUND_BROWN = (200, 76, 12)
NES_UG_CYAN = (0, 168, 168)
NES_UG_DARK = (0, 112, 112)
NES_CASTLE_GREY = (140, 140, 140)
NES_LAVA_RED = (255, 60, 0)
NES_BRICK_BROWN = (180, 70, 10)
NES_PIPE_GREEN = (0, 168, 0)
NES_PIPE_LIGHT = (184, 248, 24)
NES_PIPE_DARK = (0, 100, 0)
NES_MARIO_RED = (228, 0, 88)
NES_MARIO_SKIN = (252, 152, 56)
NES_MARIO_BROWN = (148, 56, 0)
NES_MARIO_BLUE = (0, 88, 248)
NES_GOOMBA_BROWN = (148, 56, 0)
NES_GOOMBA_SKIN = (228, 144, 48)
NES_MUSHROOM_RED = (228, 0, 88)
NES_MUSHROOM_WHITE = (252, 252, 252)
NES_CLOUD_WHITE = (252, 252, 252)
# Background hill. Not pipe green (0, 168, 0): both were grey 99 in the 84x84 grayscale input at
# the same height above the ground, so hills looked like pipes. Grey ~131, close to the sky (143).
NES_HILL_GREEN = (64, 168, 112)
NES_BOWSER_GREEN = (0, 168, 0)
NES_BOWSER_ORANGE = (228, 144, 48)

# 16x16 Small Mario Stand Sprite
SPRITE_MARIO_STAND = [
    [0,0,0,0,0,1,1,1,1,1,0,0,0,0,0,0],
    [0,0,0,0,1,1,1,1,1,1,1,1,1,0,0,0],
    [0,0,0,0,3,3,3,2,2,3,2,0,0,0,0,0],
    [0,0,0,3,2,3,2,2,2,3,2,2,2,0,0,0],
    [0,0,0,3,2,3,3,2,2,2,3,2,2,2,0,0],
    [0,0,0,3,3,2,2,2,2,3,3,3,3,0,0,0],
    [0,0,0,0,0,2,2,2,2,2,2,2,0,0,0,0],
    [0,0,0,0,1,1,4,1,1,1,0,0,0,0,0,0],
    [0,0,0,1,1,1,4,1,1,4,1,1,1,0,0,0],
    [0,0,1,1,1,1,4,4,4,4,1,1,1,1,0,0],
    [0,0,2,2,1,4,2,4,4,2,4,1,2,2,0,0],
    [0,0,2,2,2,4,4,4,4,4,4,2,2,2,0,0],
    [0,0,2,2,4,4,4,4,4,4,4,4,2,2,0,0],
    [0,0,0,0,4,4,4,0,0,4,4,4,0,0,0,0],
    [0,0,0,3,3,3,0,0,0,0,3,3,3,0,0,0],
    [0,0,3,3,3,3,0,0,0,0,3,3,3,3,0,0],
]

# 16x16 Small Mario Jump Sprite
SPRITE_MARIO_JUMP = [
    [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
    [0,0,0,0,0,1,1,1,1,1,0,0,0,0,0,0],
    [0,0,0,0,1,1,1,1,1,1,1,1,1,0,0,0],
    [0,0,0,0,3,3,3,2,2,3,2,0,0,0,0,0],
    [0,0,0,3,2,3,2,2,2,3,2,2,2,0,0,0],
    [0,0,0,3,2,3,3,2,2,2,3,2,2,2,0,0],
    [0,0,0,3,3,2,2,2,2,3,3,3,3,0,0,0],
    [0,0,0,0,0,2,2,2,2,2,2,2,0,0,0,0],
    [0,2,2,1,1,1,4,1,1,1,2,2,0,0,0,0],
    [0,2,2,1,1,1,4,1,1,4,1,1,1,0,0,0],
    [0,0,1,1,1,1,4,4,4,4,1,1,1,1,0,0],
    [0,0,0,4,4,4,4,4,4,4,4,4,0,0,0,0],
    [0,0,4,4,4,4,4,4,4,4,4,4,4,0,0,0],
    [0,3,3,4,4,4,0,0,0,4,4,4,0,0,0,0],
    [0,3,3,3,4,0,0,0,0,0,3,3,3,0,0,0],
    [0,0,3,3,3,3,0,0,0,3,3,3,3,0,0,0],
]

# 16x16 Super Mushroom Sprite
SPRITE_MUSHROOM = [
    [0,0,0,0,0,1,1,1,1,1,1,0,0,0,0,0],
    [0,0,0,1,1,2,2,1,1,2,2,1,1,0,0,0],
    [0,0,1,1,2,2,2,2,2,2,2,2,1,1,0,0],
    [0,1,1,2,2,2,2,2,2,2,2,2,2,1,1,0],
    [0,1,2,2,2,1,1,2,2,1,1,2,2,2,1,0],
    [1,1,2,2,1,1,1,1,1,1,1,1,2,2,1,1],
    [1,2,2,2,1,1,1,1,1,1,1,1,2,2,2,1],
    [1,2,2,2,1,1,1,1,1,1,1,1,2,2,2,1],
    [1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1],
    [0,0,0,2,2,2,2,2,2,2,2,2,2,0,0,0],
    [0,0,2,2,2,3,3,2,2,3,3,2,2,2,0,0],
    [0,0,2,2,2,3,3,2,2,3,3,2,2,2,0,0],
    [0,0,2,2,2,2,2,2,2,2,2,2,2,2,0,0],
    [0,0,2,2,2,2,2,2,2,2,2,2,2,2,0,0],
    [0,0,0,2,2,2,2,2,2,2,2,2,2,0,0,0],
    [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
]

# 16x16 Goomba Sprite
SPRITE_GOOMBA = [
    [0,0,0,0,0,0,1,1,1,1,0,0,0,0,0,0],
    [0,0,0,0,0,1,1,1,1,1,1,0,0,0,0,0],
    [0,0,0,0,1,1,1,1,1,1,1,1,0,0,0,0],
    [0,0,0,1,1,1,1,1,1,1,1,1,1,0,0,0],
    [0,0,1,1,1,1,1,1,1,1,1,1,1,1,0,0],
    [0,1,1,1,1,1,1,1,1,1,1,1,1,1,1,0],
    [1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1],
    [1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1],
    [0,0,0,2,2,3,3,2,2,3,3,2,2,0,0,0],
    [0,0,2,2,2,3,3,2,2,3,3,2,2,2,0,0],
    [0,2,2,2,2,2,2,2,2,2,2,2,2,2,2,0],
    [0,0,2,2,2,2,2,2,2,2,2,2,2,2,0,0],
    [0,0,0,2,2,2,2,2,2,2,2,2,2,0,0,0],
    [0,0,0,0,3,3,3,0,0,3,3,3,0,0,0,0],
    [0,0,0,3,3,3,3,0,0,3,3,3,3,0,0,0],
    [0,0,3,3,3,3,3,0,0,3,3,3,3,3,0,0],
]

# 16x32 Big Super Mario Sprite
SPRITE_BIG_MARIO_STAND = [
    [0,0,0,0,0,1,1,1,1,1,0,0,0,0,0,0],
    [0,0,0,0,1,1,1,1,1,1,1,1,1,0,0,0],
    [0,0,0,0,3,3,3,2,2,3,2,0,0,0,0,0],
    [0,0,0,3,2,3,2,2,2,3,2,2,2,0,0,0],
    [0,0,0,3,2,3,3,2,2,2,3,2,2,2,0,0],
    [0,0,0,3,3,2,2,2,2,3,3,3,3,0,0,0],
    [0,0,0,0,0,2,2,2,2,2,2,2,0,0,0,0],
    [0,0,0,0,1,1,4,1,1,1,0,0,0,0,0,0],
    [0,0,0,1,1,1,4,1,1,4,1,1,1,0,0,0],
    [0,0,1,1,1,1,4,4,4,4,1,1,1,1,0,0],
    [0,0,2,2,1,4,2,4,4,2,4,1,2,2,0,0],
    [0,0,2,2,2,4,4,4,4,4,4,2,2,2,0,0],
    [0,0,2,2,4,4,4,4,4,4,4,4,2,2,0,0],
    [0,0,0,0,4,4,4,4,4,4,4,4,0,0,0,0],
    [0,0,0,1,1,1,4,4,4,4,1,1,1,0,0,0],
    [0,0,1,1,1,1,4,4,4,4,1,1,1,1,0,0],
    [0,0,1,1,1,1,4,4,4,4,1,1,1,1,0,0],
    [0,0,2,2,1,1,4,4,4,4,1,1,2,2,0,0],
    [0,0,2,2,2,2,4,4,4,4,2,2,2,2,0,0],
    [0,0,0,0,4,4,4,4,4,4,4,4,0,0,0,0],
    [0,0,0,4,4,4,4,4,4,4,4,4,4,0,0,0],
    [0,0,4,4,4,4,4,4,4,4,4,4,4,4,0,0],
    [0,0,4,4,4,4,4,4,4,4,4,4,4,4,0,0],
    [0,0,4,4,4,4,0,0,0,0,4,4,4,4,0,0],
    [0,0,4,4,4,0,0,0,0,0,0,4,4,4,0,0],
    [0,0,4,4,4,0,0,0,0,0,0,4,4,4,0,0],
    [0,0,3,3,3,0,0,0,0,0,0,3,3,3,0,0],
    [0,0,3,3,3,0,0,0,0,0,0,3,3,3,0,0],
    [0,0,3,3,3,3,0,0,0,0,3,3,3,3,0,0],
    [0,3,3,3,3,3,0,0,0,0,3,3,3,3,3,0],
    [0,3,3,3,3,3,0,0,0,0,3,3,3,3,3,0],
    [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
]


class RetroMario11Engine:
    """
    Authentic 1985 NES Multi-Stage Engine supporting 1-1, 1-2 (Underground), 1-4 (Bowser Castle).
    """
    def __init__(self, stage: str = "1-1"):
        self.stage = stage
        self.width = 256
        self.height = 240
        self.ground_y = 208.0

        self.x = 40.0
        self.y = 192.0
        self.vx = 0.0
        self.vy = 0.0
        self.is_super = False
        self.invincible_timer = 0
        self.is_grounded = True
        self.is_dead = False
        self.has_won = False
        self.coins = 0
        self.score = 0
        self.time_left = 400.0
        self.anim_frame = 0

        self.max_x_reached = 40.0
        self.stuck_steps = 0
        self.jump_count = 0
        self.takeoff_speed = 0.0
        self.died_in_pit = False
        self.cleared_pipes: Set[int] = set()
        self.passed_goombas: Set[int] = set()
        self.cleared_pits: Set[int] = set()

        self._setup_stage_geometry(stage)
        self.reset()

    def _setup_stage_geometry(self, stage: str):
        self.stage = stage
        if stage == "1-2":
            # 1-2 Underground Cave Layout
            self.pipes = [
                (350.0, 48.0),
                (550.0, 64.0),
                (900.0, 48.0),
                (1400.0, 64.0),
                (2200.0, 48.0),
            ]
            self.pits = [
                (700.0, 760.0),
                (1150.0, 1220.0),
                (1750.0, 1820.0),
            ]
            self.blocks = [
                [180.0, 144.0, "B", False], [200.0, 144.0, "?", True], [220.0, 144.0, "B", False],
                [420.0, 112.0, "?", True],  [440.0, 112.0, "B", False],
                [800.0, 144.0, "?", False], [820.0, 144.0, "?", True],
                [1600.0, 128.0, "B", False],[1620.0, 128.0, "?", True],
            ]
            self.flagpole_x = 2600.0 # Warp pipe exit

        elif stage == "1-3":
            # 1-3 Sky Bridges Layout: High-altitude sky chasms with floating bridge platforms & pipes
            self.pipes = [
                (260.0, 40.0),
                (920.0, 56.0),
                (1760.0, 48.0),
                (2320.0, 64.0),
            ]
            self.pits = [
                (380.0, 455.0),    # Sky Gap 1 (75px)
                (700.0, 780.0),    # Sky Gap 2 (80px)
                (1120.0, 1200.0),  # Sky Gap 3 (80px)
                (1520.0, 1605.0),  # Sky Gap 4 (85px)
                (1980.0, 2060.0),  # Sky Gap 5 (80px)
            ]
            self.blocks = [
                # Elevated sky bridges & stepping stones
                [180.0, 144.0, "?", True], [200.0, 144.0, "B", False],
                [405.0, 152.0, "B", False], [425.0, 152.0, "B", False],
                [560.0, 128.0, "B", False], [580.0, 128.0, "?", True], [600.0, 128.0, "B", False],
                [735.0, 144.0, "B", False], [755.0, 144.0, "B", False],
                [1155.0, 144.0, "B", False], [1175.0, 144.0, "?", False],
                [1340.0, 128.0, "?", True], [1360.0, 128.0, "B", False],
                [1555.0, 152.0, "B", False], [1575.0, 152.0, "B", False],
                [2015.0, 144.0, "B", False], [2035.0, 144.0, "?", True],
            ]
            self.flagpole_x = 2650.0

        elif stage == "1-4":
            # 1-4 Bowser Castle Layout (wide lava jumps calibrated for NES dash-jump physics)
            self.pipes = [
                (500.0, 32.0),
                (1100.0, 48.0),
                (1800.0, 32.0),
            ]
            self.pits = [
                (650.0, 728.0),   # Lava Pool 1 (78px)
                (1300.0, 1380.0), # Lava Pool 2 (80px)
                (2000.0, 2085.0), # Lava Pool 3 (85px - Bridge to Bowser)
            ]
            self.blocks = [
                [220.0, 144.0, "B", False], [240.0, 144.0, "B", False],
                [850.0, 128.0, "?", True],  [870.0, 128.0, "B", False],
                [1550.0, 128.0, "B", False],[1570.0, 128.0, "?", True],
            ]
            self.flagpole_x = 2600.0 # Axe switch

        else:
            # 1-1 Overworld Layout
            self.pipes = [
                (300.0, 32.0),
                (440.0, 48.0),
                (600.0, 64.0),
                (850.0, 64.0),
                (1450.0, 32.0),
                (1680.0, 32.0),
            ]
            self.pits = [
                (980.0, 1040.0),
                (1220.0, 1280.0),
                (2050.0, 2090.0),
            ]
            self.blocks = [
                [210.0, 144.0, "?", True],
                [230.0, 144.0, "B", False],
                [250.0, 144.0, "?", False],
                [270.0, 144.0, "B", False],
                [290.0, 144.0, "?", True],
                [320.0, 80.0, "?", False],
                [760.0, 144.0, "B", False],
                [780.0, 144.0, "?", True],
                [800.0, 144.0, "B", False],
                [1200.0, 144.0, "?", False],
                [1230.0, 144.0, "?", True],
            ]
            self.flagpole_x = 2800.0

    @property
    def mario_height(self) -> float:
        return 32.0 if self.is_super else 16.0

    def reset(self):
        self.x = 40.0
        self.y = 192.0
        self.vx = 0.0
        self.vy = 0.0
        self.is_super = False
        self.invincible_timer = 0
        self.is_grounded = True
        self.is_dead = False
        self.has_won = False
        self.score = 0
        self.coins = 0
        self.time_left = 400.0
        self.anim_frame = 0
        self.max_x_reached = 40.0
        self.stuck_steps = 0
        self.jump_count = 0
        self.takeoff_speed = 0.0
        self.died_in_pit = False
        self.cleared_pipes.clear()
        self.passed_goombas.clear()
        self.cleared_pits.clear()

        for b in self.blocks:
            if len(b) > 4:
                b.pop()

        # Spawn Goombas per stage (Authentic NES Speed -0.45px/f)
        if self.stage == "1-2":
            self.goombas = [
                {"x": 280.0, "y": 192.0, "vx": -0.45, "alive": True},
                {"x": 480.0, "y": 192.0, "vx": -0.45, "alive": True},
                {"x": 820.0, "y": 192.0, "vx": -0.45, "alive": True},
                {"x": 1050.0, "y": 192.0, "vx": -0.45, "alive": True},
                {"x": 1500.0, "y": 192.0, "vx": -0.45, "alive": True},
                {"x": 1900.0, "y": 192.0, "vx": -0.45, "alive": True},
            ]
        elif self.stage == "1-3":
            self.goombas = [
                {"x": 310.0, "y": 192.0, "vx": -0.45, "alive": True},
                {"x": 580.0, "y": 192.0, "vx": -0.45, "alive": True},
                {"x": 980.0, "y": 192.0, "vx": -0.45, "alive": True},
                {"x": 1350.0, "y": 192.0, "vx": -0.45, "alive": True},
                {"x": 1820.0, "y": 192.0, "vx": -0.45, "alive": True},
                {"x": 2200.0, "y": 192.0, "vx": -0.45, "alive": True},
            ]
        elif self.stage == "1-4":
            self.goombas = [
                {"x": 350.0, "y": 192.0, "vx": -0.45, "alive": True},
                {"x": 900.0, "y": 192.0, "vx": -0.45, "alive": True},
                {"x": 1600.0, "y": 192.0, "vx": -0.45, "alive": True},
                # Bowser Boss at x=2350
                {"x": 2350.0, "y": 176.0, "vx": -0.30, "alive": True, "boss": True},
            ]
        else:
            self.goombas = [
                {"x": 260.0, "y": 192.0, "vx": -0.45, "alive": True},
                {"x": 520.0, "y": 192.0, "vx": -0.45, "alive": True},
                {"x": 720.0, "y": 192.0, "vx": -0.45, "alive": True},
                {"x": 750.0, "y": 192.0, "vx": -0.45, "alive": True},
                {"x": 1100.0, "y": 192.0, "vx": -0.45, "alive": True},
                {"x": 1350.0, "y": 192.0, "vx": -0.45, "alive": True},
                {"x": 1850.0, "y": 192.0, "vx": -0.45, "alive": True},
            ]
        self.mushrooms = []

    def is_in_pit(self, x: float) -> bool:
        for p_start, p_end in self.pits:
            if p_start <= x <= p_end:
                return True
        return False

    def step(self, action: int) -> Tuple[float, bool, Dict[str, Any]]:
        if self.is_dead or self.has_won:
            return 0.0, True, {"x_pos": self.x, "flag": self.has_won, "dead": self.is_dead, "stuck": False}

        old_x = self.x
        self.time_left -= 0.1
        self.anim_frame += 1
        if self.invincible_timer > 0:
            self.invincible_timer -= 1

        # 1. Joypad Action Parsing (Authentic 1985 NES Physics & High-Flying Jump)
        accel = 0.24 if (action in [3, 4]) else 0.15
        jump_force = -7.40 if (action == 4) else (-6.80 if (action == 2) else (-6.40 if (action in [5, 7]) else 0.0))

        # Read before take-off below changes it.
        was_airborne = not self.is_grounded
        if action in [1, 2, 3, 4]:
            self.vx += accel
        elif action in [6, 7]:
            self.vx -= accel
        elif not was_airborne:
            # (v16) Ground friction only. In the air, releasing the d-pad keeps momentum, as on
            # the NES. Applying 0.88/frame in the air cut a dash jump's speed by ~40% per agent
            # step, so one stray "stop" / "jump" sample mid-air dropped Mario into 1-3 gaps.
            self.vx *= 0.88

        # Recorded here because is_grounded is already False by the time the reward is computed
        # (that made the old jump cost dead code: it checked `self.is_grounded` after take-off).
        took_off = action in [2, 4, 5, 7] and self.is_grounded
        if took_off:
            self.vy = jump_force
            self.is_grounded = False
            self.jump_count += 1

        # (reward v8) The extra +/-0.10 air acceleration was removed: on top of the normal accel
        # it made hopping reach top speed faster than running, which rewarded jump spam.

        # Authentic 1985 NES Speeds: Walk=1.5px/f, Dash=2.4px/f
        max_vx = 2.40 if (action in [3, 4]) else 1.50
        if was_airborne or took_off:
            # (v16) Keep the take-off speed for the whole jump. Releasing dash mid-air used to clamp
            # a 2.4 px/f dash jump down to 1.5 px/f at once, so it fell short of the gap.
            max_vx = max(max_vx, self.takeoff_speed)
        self.vx = max(-max_vx, min(max_vx, self.vx))
        if not was_airborne and not took_off:
            self.takeoff_speed = abs(self.vx)

        # Authentic NES Jump Arc & Gravity
        self.vy += 0.30
        if self.vy > 5.8:
            self.vy = 5.8

        self.x += self.vx
        self.y += self.vy
        if self.x < 10.0:
            self.x = 10.0
            self.vx = 0.0

        self.is_grounded = False
        m_height = self.mario_height

        # Cave Ceiling in 1-2
        if self.stage == "1-2" and self.y < 32.0:
            self.y = 32.0
            self.vy = 1.0

        # 2. Ground & Pit Collisions
        if self.is_in_pit(self.x + 8.0):
            if self.y > 230.0:
                self.is_dead = True
                self.died_in_pit = True
        else:
            ground_stand_y = self.ground_y - m_height
            if self.y >= ground_stand_y:
                self.y = ground_stand_y
                self.vy = 0.0
                self.is_grounded = True

        # 3. Block Collisions
        reward_block = 0.0
        for b in self.blocks:
            bx, by, btype, has_item = b[0], b[1], b[2], b[3]
            is_hit = len(b) > 4

            if bx - 14.0 <= self.x <= bx + 14.0:
                if self.vy < 0 and by + 6.0 <= self.y <= by + 18.0:
                    self.y = by + 16.0
                    self.vy = 1.0
                    if not is_hit:
                        b.append(True)
                        if has_item:
                            self.mushrooms.append({"x": bx, "y": by - 16.0, "vx": 1.2, "alive": True})
                            self.score += 500
                            reward_block += 30.0
                        elif btype == "?":
                            self.score += 200
                            self.coins += 1
                            reward_block += 5.0
                elif self.vy >= 0 and (by - m_height - 6.0) <= self.y <= (by - m_height + 4.0):
                    self.y = by - m_height
                    self.vy = 0.0
                    self.is_grounded = True
                elif (by - m_height + 4.0) < self.y < (by + 12.0):
                    if self.vx > 0:
                        self.x = bx - 16.0
                        self.vx = 0.0
                    elif self.vx < 0:
                        self.x = bx + 16.0
                        self.vx = 0.0

        # 4. Pipe Collisions
        reward_pipe = 0.0
        for p_idx, (pipe_x, pipe_h) in enumerate(self.pipes):
            pipe_top = self.ground_y - pipe_h
            pipe_stand_y = pipe_top - m_height

            if pipe_x - 14.0 <= self.x <= pipe_x + 26.0:
                if self.vy >= 0 and pipe_stand_y - 6.0 <= self.y <= pipe_stand_y + 4.0:
                    self.y = pipe_stand_y
                    self.vy = 0.0
                    self.is_grounded = True
                elif self.y > pipe_stand_y:
                    if self.vx > 0:
                        self.x = pipe_x - 16.0
                        self.vx = 0.0
                    elif self.vx < 0:
                        self.x = pipe_x + 28.0
                        self.vx = 0.0

            if self.x > pipe_x + 30.0 and p_idx not in self.cleared_pipes:
                self.cleared_pipes.add(p_idx)
                reward_pipe += PIPE_CLEAR_REWARD

        # 5. Mushrooms
        reward_item = 0.0
        for m in self.mushrooms:
            if m["alive"]:
                m["x"] += m["vx"]
                if m["y"] < 192.0:
                    m["y"] = min(192.0, m["y"] + 2.0)
                dx = abs(self.x - m["x"])
                dy = abs(self.y - m["y"])
                if dx < 16.0 and dy < 24.0:
                    m["alive"] = False
                    reward_item += 150.0  # Jackpot reward equal to stage victory!
                    self.score += 1000
                    if not self.is_super:
                        self.is_super = True
                        self.y -= 16.0

        # 6. Enemies & Bowser Boss
        reward_stomp = 0.0
        reward_enemy = 0.0
        for g_idx, g in enumerate(self.goombas):
            if g["alive"]:
                g["x"] += g["vx"]
                is_boss = g.get("boss", False)
                if is_boss:
                    if g["x"] <= BOWSER_PATROL_MIN_X:
                        g["x"] = BOWSER_PATROL_MIN_X
                        g["vx"] = abs(g["vx"])
                    elif g["x"] >= BOWSER_PATROL_MAX_X:
                        g["x"] = BOWSER_PATROL_MAX_X
                        g["vx"] = -abs(g["vx"])
                elif self.is_in_pit(g["x"]) or self.is_in_pit(g["x"] + GOOMBA_WIDTH_PX - 1.0):
                    g["x"] -= g["vx"]
                    g["vx"] = -g["vx"]
                hit_w = 24.0 if is_boss else 14.0
                hit_h = 32.0 if is_boss else 16.0

                dx = abs(self.x - g["x"])
                dy = abs((self.y + m_height - 16.0) - g["y"])
                if dx < hit_w and dy < hit_h:
                    if not is_boss and self.vy > 0 and (self.y + m_height) < g["y"] + 8.0:
                        g["alive"] = False
                        self.vy = -5.5
                        self.score += 100
                        reward_stomp += GOOMBA_STOMP_REWARD
                    elif self.invincible_timer <= 0:
                        if self.is_super:
                            reward_enemy -= SUPER_HIT_PENALTY
                            self.is_super = False
                            self.invincible_timer = 40
                            self.vy = -3.0
                        else:
                            self.is_dead = True

        # Dodge reward: once per live goomba that Mario gets fully past without dying.
        if not self.is_dead:
            for g_idx, g in enumerate(self.goombas):
                if not g["alive"] or g_idx in self.passed_goombas:
                    continue
                hit_w = 24.0 if g.get("boss", False) else 14.0
                if self.x > g["x"] + hit_w:
                    self.passed_goombas.add(g_idx)
                    reward_enemy += GOOMBA_PASS_REWARD

        # Pit clear reward: once per gap, on landing on the ground past its far edge.
        reward_pit = 0.0
        if self.is_grounded and not self.is_dead:
            for p_idx, (_, p_end) in enumerate(self.pits):
                if p_idx not in self.cleared_pits and self.x + 8.0 > p_end:
                    self.cleared_pits.add(p_idx)
                    reward_pit += PIT_CLEAR_REWARD

        # 7. Flagpole / Axe Clear
        if self.x >= self.flagpole_x:
            self.has_won = True

        # 8. Stagnation Detection (Generous 6.0-second / 350-frame patience window)
        is_stuck = False
        if self.x > self.max_x_reached + 1.0:
            progress = self.x - self.max_x_reached
            self.max_x_reached = self.x
            self.stuck_steps = 0
        else:
            progress = 0.0
            self.stuck_steps += 1
            if self.stuck_steps >= 240:  # ~4.0 seconds of stagnation before timeout
                is_stuck = True

        # (reward v9) Below ground level over a pit Mario can only fall, but he kept drifting right
        # for 5-7 agent steps before the death check (y > 230) and earned +50..+124 of progress
        # reward on the way down, which softened the death penalty. Pay nothing while falling.
        is_falling_in_pit = self.is_in_pit(self.x + 8.0) and self.y > self.ground_y - m_height
        if is_falling_in_pit:
            progress = 0.0

        # Forward velocity reward (encourages fast sprinting right, gentle backwards guidance)
        if is_falling_in_pit:
            vel_reward = 0.0
        elif self.vx > 0.2:
            vel_reward = self.vx * 0.40
        else:
            vel_reward = -0.05

        if self.x <= 20.0:
            vel_reward -= 0.10

        # Obstacle proximity check (Goomba, Pipe, Pit ahead)
        has_obstacle_ahead = False
        for g in self.goombas:
            if g["alive"] and 0 < (g["x"] - self.x) < 75.0:
                has_obstacle_ahead = True
                break
        if not has_obstacle_ahead:
            for px, ph in self.pipes:
                if 0 < (px - self.x) < 55.0:
                    has_obstacle_ahead = True
                    break
        if not has_obstacle_ahead:
            for p_start, p_end in self.pits:
                if 0 < (p_start - self.x) < 60.0:
                    has_obstacle_ahead = True
                    break
        if not has_obstacle_ahead:
            for b in self.blocks:
                if len(b) <= 4 and b[2] == "?" and abs(b[0] - self.x) < 26.0:
                    has_obstacle_ahead = True
                    break

        # Jump effort cost (breaks blind jump-spamming so CNN must read 8-frame visual obstacles)
        jump_cost = 0.0
        if took_off:
            jump_cost = -(JUMP_PENALTY_NEAR_OBSTACLE if has_obstacle_ahead else JUMP_PENALTY)

        living_penalty = 0.0 if progress > 0 else -0.02
        ground_reward = GROUND_RUN_REWARD if (self.is_grounded and progress > 0) else 0.0

        reward = (
            progress * 1.00 + vel_reward + living_penalty + jump_cost + ground_reward
            + reward_stomp + reward_enemy + reward_pipe + reward_item + reward_block + reward_pit
        )

        if self.has_won:
            # Double victory jackpot when clearing the stage intact as Super Mario!
            reward += CLEAR_REWARD_SUPER if self.is_super else CLEAR_REWARD
        elif self.is_dead:
            reward -= PIT_DEATH_PENALTY if self.died_in_pit else DEATH_PENALTY
        elif is_stuck:
            reward -= STUCK_PENALTY

        done = self.is_dead or self.has_won or is_stuck or (self.time_left <= 0)

        info = {
            "x_pos": self.x,
            "flag": self.has_won,
            "dead": self.is_dead,
            "stuck": is_stuck,
            "jumps": self.jump_count,
            "pit_death": self.died_in_pit,
            "is_super": self.is_super,
            "stage": self.stage,
            "score": self.score,
            "coins": self.coins,
            "time": max(0, int(self.time_left)),
            "progress": min(100.0, (self.x / self.flagpole_x) * 100.0),
        }
        return reward, done, info

    def render_rgb_screen(self) -> np.ndarray:
        """
        Renders authentic stage background palette (Overworld, Underground Cave, Bowser Castle).
        """
        # Select Background Color
        if self.stage == "1-2":
            bg_color = NES_BLACK
        elif self.stage == "1-3":
            bg_color = (110, 175, 255)  # High-altitude crisp sky blue
        elif self.stage == "1-4":
            bg_color = NES_CASTLE_BG
        else:
            bg_color = NES_SKY

        screen = np.full((self.height, self.width, 3), bg_color, dtype=np.uint8)
        cam_x = max(0.0, self.x - 100.0)

        # 1. Stage Scenery
        if self.stage in ("1-1", "1-3"):
            if self.stage == "1-1":
                for hx in [0, 300]:  # offsets inside the 600 px wrap period (see clouds)
                    sx = int(hx - cam_x * 0.4) % 600 - 100
                    if -80 <= sx <= self.width:
                        for dy in range(40):
                            y = int(self.ground_y - dy)
                            x1 = max(0, sx + dy)        # wide at the base, narrow at the top
                            x2 = min(self.width, sx + 80 - dy)
                            if x1 < x2 and 0 <= y < self.height:
                                screen[y, x1:x2] = NES_HILL_GREEN

            # Offsets spread inside the 400 px wrap period. The old world positions folded onto
            # 0 / 80 / 280-320 px, so clouds overlapped into one long bar.
            for cx in [0, 135, 270]:
                sx = int(cx - cam_x * 0.2) % 400 - 50
                if -60 <= sx <= self.width:
                    # Clamp both ends: a negative stop index wraps in numpy, which drew a
                    # full-width white bar whenever a cloud sat just left of the screen.
                    screen[50:66, max(0, sx):max(0, min(self.width, sx + 48))] = NES_CLOUD_WHITE
                    screen[42:50, max(0, sx + 12):max(0, min(self.width, sx + 36))] = NES_CLOUD_WHITE
            if self.stage == "1-3":
                # Extra low-altitude sky clouds for World 1-3 depth
                for cx in [70, 210, 350]:  # spread inside the 420 px wrap period
                    sx = int(cx - cam_x * 0.35) % 420 - 50
                    if -60 <= sx <= self.width:
                        screen[100:114, max(0, sx):max(0, min(self.width, sx + 56))] = NES_CLOUD_WHITE

        elif self.stage == "1-2":
            # Cave Ceiling (y=0..24)
            for gx in range(0, self.width):
                screen[0:24, gx] = NES_UG_DARK
                screen[20:24, gx] = NES_UG_CYAN

        elif self.stage == "1-4":
            # Castle Lava glow in pits
            for p_start, p_end in self.pits:
                sx1 = max(0, int(p_start - cam_x))
                sx2 = min(self.width, int(p_end - cam_x))
                if sx1 < sx2:
                    screen[220:240, sx1:sx2] = NES_LAVA_RED

        # 2. Ground Blocks
        if self.stage == "1-1":
            ground_top, ground_base = NES_GROUND_ORANGE, NES_GROUND_BROWN
        elif self.stage == "1-2":
            ground_top, ground_base = NES_UG_CYAN, NES_UG_DARK
        elif self.stage == "1-3":
            ground_top, ground_base = (80, 210, 80), (140, 85, 35)  # Sky tree-top green & wooden bridge base
        else:
            ground_top, ground_base = NES_CASTLE_GREY, (50, 50, 50)

        for gx in range(0, self.width):
            world_x = cam_x + gx
            if not self.is_in_pit(world_x):
                screen[208:240, gx] = ground_base
                screen[208:212, gx] = ground_top
                if int(world_x) % 16 == 0:
                    screen[208:240, gx] = [0, 0, 0]
                screen[224, gx] = [0, 0, 0]  # per column, so the line never runs into a pit

        # 3. Question Blocks & Bricks
        for b in self.blocks:
            bx, by, btype, has_item = b[0], b[1], b[2], b[3]
            is_hit = len(b) > 4
            sx = int(bx - cam_x)
            sy = int(by)

            if 0 <= sx <= self.width - 16 and 0 <= sy <= self.height - 16:
                if is_hit:
                    screen[sy:sy+16, sx:sx+16] = [148, 56, 0]
                    screen[sy+2:sy+14, sx+2:sx+14] = [200, 76, 12]
                elif btype == "?":
                    screen[sy:sy+16, sx:sx+16] = [228, 144, 48]
                    screen[sy+2:sy+14, sx+2:sx+14] = [252, 188, 60]
                    screen[sy+4:sy+6, sx+6:sx+10] = [180, 70, 10]
                    screen[sy+6:sy+8, sx+8:sx+10] = [180, 70, 10]
                    screen[sy+10:sy+12, sx+8:sx+10] = [180, 70, 10]
                else:
                    b_color = NES_BRICK_BROWN if self.stage == "1-1" else (NES_UG_CYAN if self.stage == "1-2" else NES_CASTLE_GREY)
                    screen[sy:sy+16, sx:sx+16] = b_color
                    screen[sy+7:sy+9, sx:sx+16] = [0, 0, 0]
                    screen[sy:sy+7, sx+7:sx+9] = [0, 0, 0]
                    screen[sy+9:sy+16, sx+3:sx+5] = [0, 0, 0]
                    screen[sy+9:sy+16, sx+11:sx+13] = [0, 0, 0]

        # 4. Pipes
        for pipe_x, pipe_h in self.pipes:
            sx = int(pipe_x - cam_x)
            pipe_top = int(self.ground_y - pipe_h)
            if -40 <= sx <= self.width:
                x1 = max(0, sx)
                x2 = min(self.width, sx + 28)
                if x1 < x2:
                    screen[pipe_top:208, x1:x2] = NES_PIPE_GREEN
                    screen[pipe_top:208, x1:x1+4] = NES_PIPE_LIGHT
                    screen[pipe_top:208, x2-4:x2] = NES_PIPE_DARK
                    cap_x1 = max(0, sx - 2)
                    cap_x2 = min(self.width, sx + 30)
                    screen[pipe_top:min(208, pipe_top + 14), cap_x1:cap_x2] = NES_PIPE_GREEN
                    screen[pipe_top:min(208, pipe_top + 14), cap_x1:cap_x1+4] = NES_PIPE_LIGHT
                    screen[pipe_top:min(208, pipe_top + 14), cap_x2-4:cap_x2] = NES_PIPE_DARK

        # 5. Flagpole or Axe
        fx = int(self.flagpole_x - cam_x)
        if 0 <= fx <= self.width:
            if self.stage == "1-4":
                # Bowser Axe Switch
                screen[160:192, max(0, fx):min(self.width, fx + 12)] = [255, 205, 50]
                screen[160:176, max(0, fx - 8):min(self.width, fx + 16)] = [200, 76, 12]
            else:
                screen[40:208, max(0, fx):min(self.width, fx + 3)] = [184, 248, 24]
                screen[36:40, max(0, fx - 2):min(self.width, fx + 5)] = [0, 168, 0]
                screen[44:60, max(0, fx - 16):fx] = [0, 168, 0]

        # 6. Render Super Mushrooms
        for m in self.mushrooms:
            if m["alive"]:
                mx = int(m["x"] - cam_x)
                my = int(m["y"])
                if 0 <= mx <= self.width - 16 and 0 <= my <= self.height - 16:
                    for r in range(16):
                        for c in range(16):
                            code = SPRITE_MUSHROOM[r][c]
                            if code == 1:
                                screen[my + r, mx + c] = NES_MUSHROOM_RED
                            elif code == 2:
                                screen[my + r, mx + c] = NES_MUSHROOM_WHITE
                            elif code == 3:
                                screen[my + r, mx + c] = [0, 0, 0]

        # 7. Render Enemies & Bowser
        for g in self.goombas:
            if g["alive"]:
                gx = int(g["x"] - cam_x)
                gy = int(g["y"])
                if g.get("boss", False):
                    # Render Bowser Boss (32x32)
                    if 0 <= gx <= self.width - 32 and 0 <= gy <= self.height - 32:
                        screen[gy:gy+32, gx:gx+32] = NES_BOWSER_GREEN
                        screen[gy+8:gy+24, gx+4:gx+28] = NES_BOWSER_ORANGE
                        screen[gy+4:gy+12, gx+8:gx+16] = [255, 255, 255] # Eyes
                else:
                    if 0 <= gx <= self.width - 16 and 0 <= gy <= self.height - 16:
                        for r in range(16):
                            for c in range(16):
                                code = SPRITE_GOOMBA[r][c]
                                if code == 1:
                                    screen[gy + r, gx + c] = NES_GOOMBA_BROWN
                                elif code == 2:
                                    screen[gy + r, gx + c] = NES_GOOMBA_SKIN
                                elif code == 3:
                                    screen[gy + r, gx + c] = [0, 0, 0]

        # 8. Render Mario
        if self.invincible_timer % 4 < 2:
            mx = int(self.x - cam_x)
            my = int(self.y)
            flip = (self.vx < 0)

            if self.is_super:
                if 0 <= mx <= self.width - 16 and 0 <= my <= self.height - 32:
                    for r in range(32):
                        for c in range(16):
                            actual_c = 15 - c if flip else c
                            code = SPRITE_BIG_MARIO_STAND[r][actual_c]
                            if code == 1:
                                screen[my + r, mx + c] = NES_MARIO_RED
                            elif code == 2:
                                screen[my + r, mx + c] = NES_MARIO_SKIN
                            elif code == 3:
                                screen[my + r, mx + c] = NES_MARIO_BROWN
                            elif code == 4:
                                screen[my + r, mx + c] = NES_MARIO_BLUE
            else:
                if 0 <= mx <= self.width - 16 and 0 <= my <= self.height - 16:
                    sprite = SPRITE_MARIO_JUMP if not self.is_grounded else SPRITE_MARIO_STAND
                    for r in range(16):
                        for c in range(16):
                            actual_c = 15 - c if flip else c
                            code = sprite[r][actual_c]
                            if code == 1:
                                screen[my + r, mx + c] = NES_MARIO_RED
                            elif code == 2:
                                screen[my + r, mx + c] = NES_MARIO_SKIN
                            elif code == 3:
                                screen[my + r, mx + c] = NES_MARIO_BROWN
                            elif code == 4:
                                screen[my + r, mx + c] = NES_MARIO_BLUE

        return screen


class MarioEnvironment:
    """
    Unified Multi-Stage Mario Environment supporting official NES emulator
    or High-Fidelity 16x16 / 16x32 Multi-Stage Sprite Engine.
    """
    def __init__(self, stage: str = "1-1", use_gym_if_available: bool = False, frame_skip: int = 4):
        self.stage = stage
        self.frame_skip = max(1, int(frame_skip))
        self.use_gym = False
        self.gym_env = None

        if use_gym_if_available:
            try:
                import gym_super_mario_bros
                from nes_py.wrappers import JoypadSpace
                from env.actions import NES_ACTIONS
                env_id = f'SuperMarioBros-{stage}-v0' if stage != "all" else 'SuperMarioBros-v0'
                raw_env = gym_super_mario_bros.make(env_id)
                self.gym_env = JoypadSpace(raw_env, NES_ACTIONS)
                self.use_gym = True
                print(f"✓ 닌텐도 공식 NES 에뮬레이터 로드 성공! ({env_id})")
            except Exception:
                self.use_gym = False

        if not self.use_gym:
            self.engine = RetroMario11Engine(stage=stage)

        self.frame_stacker = FrameStackWrapper(num_stack=8)
        self.current_rgb_frame: Optional[np.ndarray] = None
        self.reset()

    def reset(self) -> np.ndarray:
        if self.use_gym:
            obs = self.gym_env.reset()
            self.current_rgb_frame = obs if isinstance(obs, np.ndarray) else obs[0]
        else:
            self.engine.reset()
            self.current_rgb_frame = self.engine.render_rgb_screen()

        stacked_state = self.frame_stacker.reset(self.current_rgb_frame)
        return stacked_state

    def set_stage(self, stage: str):
        self.stage = stage
        if not self.use_gym:
            self.engine._setup_stage_geometry(stage)
            self.reset()

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict[str, Any]]:
        total_reward = 0.0
        done = False
        info: Dict[str, Any] = {}

        for _ in range(self.frame_skip):
            if self.use_gym:
                obs, r, done, info = self.gym_env.step(action)
                self.current_rgb_frame = obs
                total_reward += r
            else:
                r, done, info = self.engine.step(action)
                total_reward += r
            if done:
                break

        if not self.use_gym:
            self.current_rgb_frame = self.engine.render_rgb_screen()
        stacked_state = self.frame_stacker.step(self.current_rgb_frame)
        info["rgb_screen"] = self.current_rgb_frame
        if self.use_gym:
            info["progress"] = min(100.0, (info.get("x_pos", 0) / 2800.0) * 100.0)
        return stacked_state, total_reward, done, info
