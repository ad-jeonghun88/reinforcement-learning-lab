"""
Neon Race Track and Circuit Geometry for AI Self-Driving Car.
Defines inner/outer track walls, checkpoint gates, and line-intersection math.
"""

import math
import random
from typing import List, Optional, Tuple

Point = Tuple[float, float]
Segment = Tuple[Point, Point]


def line_intersection(p1: Point, p2: Point, p3: Point, p4: Point) -> Optional[Tuple[float, Point]]:
    """
    Computes the intersection of line segment (p1 -> p2) with line segment (p3 -> p4).
    Returns (distance_from_p1, intersection_point) or None if no intersection.
    """
    x1, y1 = p1
    x2, y2 = p2
    x3, y3 = p3
    x4, y4 = p4

    denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(denom) < 1e-8:
        return None

    t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / denom
    u = -((x1 - x2) * (y1 - y3) - (y1 - y2) * (x1 - x3)) / denom

    if 0.0 <= t <= 1.0 and 0.0 <= u <= 1.0:
        ix = x1 + t * (x2 - x1)
        iy = y1 + t * (y2 - y1)
        dist = math.hypot(ix - x1, iy - y1)
        return (dist, (ix, iy))

    return None


class Checkpoint:
    def __init__(self, idx: int, p1: Point, p2: Point):
        self.idx = idx
        self.p1 = p1
        self.p2 = p2
        self.center = ((p1[0] + p2[0]) / 2.0, (p1[1] + p2[1]) / 2.0)

    def check_passed(self, old_pos: Point, new_pos: Point) -> bool:
        """Returns True if the car's trajectory crossed this checkpoint gate."""
        return line_intersection(old_pos, new_pos, self.p1, self.p2) is not None


class Track:
    """
    Race Circuit with inner/outer boundaries, checkpoints, and starting grid.
    """

    def __init__(
        self,
        name: str,
        outer_pts: List[Point],
        inner_pts: List[Point],
        start_pos: Point,
        start_angle: float,
        is_reversed: bool = False,
        track_id: str = "",
    ):
        self.name = name
        self.outer_points = outer_pts
        self.inner_points = inner_pts
        self.start_pos = start_pos
        self.start_angle = start_angle
        self.is_reversed = is_reversed
        self.track_id = track_id or name.lower().replace(" ", "_")

        # Build wall segments
        self.wall_segments: List[Segment] = []
        n_out = len(outer_pts)
        for i in range(n_out):
            self.wall_segments.append((outer_pts[i], outer_pts[(i + 1) % n_out]))

        n_in = len(inner_pts)
        for i in range(n_in):
            self.wall_segments.append((inner_pts[i], inner_pts[(i + 1) % n_in]))

        # Generate Checkpoints across corresponding points
        self.checkpoints: List[Checkpoint] = []
        num_gates = min(len(outer_pts), len(inner_pts))
        for i in range(num_gates):
            self.checkpoints.append(Checkpoint(i, outer_pts[i], inner_pts[i]))

    def raycast(self, start: Point, angle_rad: float, max_range: float = 200.0) -> Tuple[float, Point]:
        """
        Casts a ray from start position at angle_rad.
        Returns (distance_to_nearest_wall, hit_point).
        """
        end_x = start[0] + math.cos(angle_rad) * max_range
        end_y = start[1] + math.sin(angle_rad) * max_range
        end_pt = (end_x, end_y)

        closest_dist = max_range
        closest_pt = end_pt

        for wall in self.wall_segments:
            result = line_intersection(start, end_pt, wall[0], wall[1])
            if result is not None:
                dist, hit_pt = result
                if dist < closest_dist:
                    closest_dist = dist
                    closest_pt = hit_pt

        return closest_dist, closest_pt


# -------------------------------------------------------------
# Track Presets (4 Diverse Circuits)
# -------------------------------------------------------------

def make_grand_prix_track() -> Track:
    """
    Smooth Formula 1 Style Circuit with wide corners and natural racing lines.
    """
    outer_pts = [
        (120, 100), (380, 80), (620, 100),
        (660, 240), (640, 380), (540, 430),
        (600, 540), (540, 630), (380, 610),
        (220, 630), (110, 520), (150, 360),
        (110, 240)
    ]

    inner_pts = [
        (210, 180), (380, 160), (530, 180),
        (560, 260), (520, 340), (430, 360),
        (480, 480), (440, 530), (380, 510),
        (260, 530), (200, 440), (240, 350),
        (200, 240)
    ]

    start_pos, start_angle = _compute_centerline_start(outer_pts, inner_pts, offset_ratio=0.12)
    return Track("Grand Prix Circuit", outer_pts, inner_pts, start_pos, start_angle, track_id="grand_prix")


def make_oval_speedway() -> Track:
    """
    Smooth High-Speed Oval Speedway (Best for rapid, high-speed cornering).
    """
    outer_pts = [
        (120, 130), (380, 90), (640, 130),
        (680, 360), (640, 590), (380, 630),
        (120, 590), (80, 360)
    ]
    inner_pts = [
        (230, 230), (380, 200), (530, 230),
        (560, 360), (530, 490), (380, 520),
        (230, 490), (200, 360)
    ]
    start_pos, start_angle = _compute_centerline_start(outer_pts, inner_pts, offset_ratio=0.15)
    return Track("Oval Speedway", outer_pts, inner_pts, start_pos, start_angle, track_id="oval")


def make_monaco_circuit() -> Track:
    """
    Monaco Grand Circuit (Wide, sweeping high-speed street circuit with smooth chicane).
    """
    outer_pts = [
        (110, 100), (380, 80), (630, 100),
        (670, 240), (660, 440), (630, 600),
        (480, 620), (380, 520), (280, 620),
        (110, 600), (80, 440), (80, 240)
    ]
    inner_pts = [
        (200, 180), (380, 170), (530, 180),
        (560, 260), (550, 420), (520, 510),
        (440, 520), (380, 430), (320, 520),
        (190, 510), (180, 420), (180, 260)
    ]
    start_pos, start_angle = _compute_centerline_start(outer_pts, inner_pts, offset_ratio=0.15)
    return Track("Monaco Grand Circuit", outer_pts, inner_pts, start_pos, start_angle, track_id="monaco")


def make_dragon_mountain_track() -> Track:
    """
    Dragon Mountain Circuit (Smooth, sweeping mountain curves with wide drift lines).
    """
    outer_pts = [
        (110, 100), (320, 80), (530, 100), (640, 120),
        (670, 260), (580, 370), (660, 490), (600, 620),
        (380, 610), (180, 620), (90, 490), (160, 360),
        (90, 230)
    ]
    inner_pts = [
        (200, 180), (330, 170), (490, 180), (540, 200),
        (560, 270), (470, 370), (550, 480), (500, 520),
        (380, 520), (260, 520), (190, 440), (250, 360),
        (190, 250)
    ]
    start_pos, start_angle = _compute_centerline_start(outer_pts, inner_pts, offset_ratio=0.15)
    return Track("Dragon Mountain", outer_pts, inner_pts, start_pos, start_angle, track_id="mountain")


def _compute_centerline_start(outer_pts: List[Point], inner_pts: List[Point], offset_ratio: float = 0.15) -> Tuple[Point, float]:
    """Computes a safe starting position and heading from checkpoint 0 toward checkpoint 1."""
    c0 = ((outer_pts[0][0] + inner_pts[0][0]) / 2.0, (outer_pts[0][1] + inner_pts[0][1]) / 2.0)
    c1 = ((outer_pts[1][0] + inner_pts[1][0]) / 2.0, (outer_pts[1][1] + inner_pts[1][1]) / 2.0)
    sx = c0[0] + (c1[0] - c0[0]) * offset_ratio
    sy = c0[1] + (c1[1] - c0[1]) * offset_ratio
    angle = math.atan2(c1[1] - c0[1], c1[0] - c0[0])
    return (sx, sy), angle


def _build_track_from_centerline(
    name: str,
    track_id: str,
    center_pts: List[Point],
    half_width: float = 48.0,
) -> Tuple[List[Point], List[Point]]:
    """
    Offsets a closed clockwise centerline polygon outward and inward along averaged vertex normals.
    Returns (outer_pts, inner_pts).
    """
    n = len(center_pts)
    outer_pts: List[Point] = []
    inner_pts: List[Point] = []

    for i in range(n):
        p_prev = center_pts[(i - 1) % n]
        p_curr = center_pts[i]
        p_next = center_pts[(i + 1) % n]

        # Tangent from prev to next
        tx = p_next[0] - p_prev[0]
        ty = p_next[1] - p_prev[1]
        t_len = math.hypot(tx, ty)
        if t_len < 1e-6:
            tx, ty = 1.0, 0.0
        else:
            tx /= t_len
            ty /= t_len

        # In screen coords (x right, y down), clockwise loop has outward normal = (ty, -tx)
        nx, ny = ty, -tx
        outer_pts.append((p_curr[0] + nx * half_width, p_curr[1] + ny * half_width))
        inner_pts.append((p_curr[0] - nx * half_width, p_curr[1] - ny * half_width))

    return outer_pts, inner_pts


def _segments_intersect_strict(s1: Segment, s2: Segment) -> bool:
    return line_intersection(s1[0], s1[1], s2[0], s2[1]) is not None


def validate_track_geometry(
    outer_pts: List[Point],
    inner_pts: List[Point],
    min_x: float = 45.0,
    max_x: float = 715.0,
    min_y: float = 45.0,
    max_y: float = 675.0,
    min_road_width: float = 56.0,
) -> bool:
    """Checks bounds, non-self-intersection, non-overlap between walls, and minimum road width."""
    n = len(outer_pts)
    if n < 6 or len(inner_pts) != n:
        return False

    for x, y in outer_pts + inner_pts:
        if not (min_x <= x <= max_x and min_y <= y <= max_y):
            return False

    for i in range(n):
        if math.hypot(outer_pts[i][0] - inner_pts[i][0], outer_pts[i][1] - inner_pts[i][1]) < min_road_width:
            return False

    outer_segs = [(outer_pts[i], outer_pts[(i + 1) % n]) for i in range(n)]
    inner_segs = [(inner_pts[i], inner_pts[(i + 1) % n]) for i in range(n)]

    # Self-intersection checks (skip adjacent edges)
    for segs in (outer_segs, inner_segs):
        for i in range(n):
            for j in range(i + 2, n):
                if i == 0 and j == n - 1:
                    continue
                if _segments_intersect_strict(segs[i], segs[j]):
                    return False

    # Cross-intersection between outer and inner walls
    for s_out in outer_segs:
        for s_in in inner_segs:
            if _segments_intersect_strict(s_out, s_in):
                return False

    return True


def make_hairpin_circuit() -> Track:
    """
    Hairpin Technical Circuit: Long straight into tight 180-degree hairpins and deep inner switchback.
    """
    center_pts: List[Point] = [
        (170, 130), (360, 120), (570, 130),
        (630, 210), (570, 290), (420, 300),
        (410, 385), (565, 420), (620, 520),
        (535, 600), (350, 585), (165, 595),
        (115, 500), (165, 380), (120, 240),
    ]
    outer_pts, inner_pts = _build_track_from_centerline("Hairpin Technical", "hairpin", center_pts, half_width=45.0)
    start_pos, start_angle = _compute_centerline_start(outer_pts, inner_pts)
    return Track("Hairpin Technical", outer_pts, inner_pts, start_pos, start_angle, track_id="hairpin")


def make_chicane_circuit() -> Track:
    """
    S-Chicane Gauntlet: Rapid alternating left-right S-curves demanding lookahead and throttle control.
    """
    center_pts: List[Point] = [
        (165, 135), (300, 115), (420, 175), (545, 125),
        (630, 215), (575, 330), (630, 460), (555, 585),
        (425, 535), (310, 595), (165, 575), (125, 455),
        (190, 355), (125, 250),
    ]
    outer_pts, inner_pts = _build_track_from_centerline("S-Chicane Gauntlet", "chicane", center_pts, half_width=45.0)
    start_pos, start_angle = _compute_centerline_start(outer_pts, inner_pts)
    return Track("S-Chicane Gauntlet", outer_pts, inner_pts, start_pos, start_angle, track_id="chicane")


def make_narrow90_circuit() -> Track:
    """
    Narrow 90° Grid Circuit: Tight 64px-wide orthogonal urban blocks with 10 crisp 90-degree
    left & right corners requiring early braking and precision apex control.
    """
    corners: List[Point] = [
        (130.0, 120.0),
        (420.0, 120.0),
        (420.0, 235.0),
        (610.0, 235.0),
        (610.0, 420.0),
        (470.0, 420.0),
        (470.0, 585.0),
        (265.0, 585.0),
        (265.0, 465.0),
        (130.0, 465.0),
    ]
    half_width = 32.0  # Exact 64px narrow corridor everywhere
    n = len(corners)
    outer_pts: List[Point] = []
    inner_pts: List[Point] = []

    def _unit_dir(a: Point, b: Point) -> Tuple[float, float]:
        dx, dy = b[0] - a[0], b[1] - a[1]
        length = math.hypot(dx, dy)
        return (dx / length, dy / length) if length > 1e-6 else (1.0, 0.0)

    for i in range(n):
        p_prev = corners[(i - 1) % n]
        p_curr = corners[i]
        p_next = corners[(i + 1) % n]

        d_in = _unit_dir(p_prev, p_curr)
        d_out = _unit_dir(p_curr, p_next)
        # Outward normals for clockwise loop in screen coords (x right, y down)
        n_in = (d_in[1], -d_in[0])
        n_out = (d_out[1], -d_out[0])

        ox = p_curr[0] + half_width * (n_in[0] + n_out[0])
        oy = p_curr[1] + half_width * (n_in[1] + n_out[1])
        ix = p_curr[0] - half_width * (n_in[0] + n_out[0])
        iy = p_curr[1] - half_width * (n_in[1] + n_out[1])
        outer_pts.append((ox, oy))
        inner_pts.append((ix, iy))

        # Add a midpoint checkpoint on long straights (>180px) for clean corner lookahead
        seg_len = math.hypot(p_next[0] - p_curr[0], p_next[1] - p_curr[1])
        if seg_len > 180.0:
            mx = (p_curr[0] + p_next[0]) / 2.0
            my = (p_curr[1] + p_next[1]) / 2.0
            outer_pts.append((mx + half_width * n_out[0], my + half_width * n_out[1]))
            inner_pts.append((mx - half_width * n_out[0], my - half_width * n_out[1]))

    start_pos, start_angle = _compute_centerline_start(outer_pts, inner_pts, offset_ratio=0.20)
    return Track("Narrow 90° Grid", outer_pts, inner_pts, start_pos, start_angle, track_id="narrow90")


def make_reversed_track(track: Track) -> Track:
    """
    Creates a counter-clockwise (reversed direction) version of any Track.
    Keeps checkpoint 0 anchored and reverses the traversal sequence.
    """
    rev_outer = [track.outer_points[0]] + list(reversed(track.outer_points[1:]))
    rev_inner = [track.inner_points[0]] + list(reversed(track.inner_points[1:]))
    start_pos, start_angle = _compute_centerline_start(rev_outer, rev_inner, offset_ratio=0.15)
    rev_flag = not track.is_reversed
    base_name = track.name.replace(" [REV]", "")
    new_name = f"{base_name} [REV]" if rev_flag else base_name
    return Track(
        name=new_name,
        outer_pts=rev_outer,
        inner_pts=rev_inner,
        start_pos=start_pos,
        start_angle=start_angle,
        is_reversed=rev_flag,
        track_id=track.track_id,
    )


def rotate_track_start(track: Track, start_idx: Optional[int] = None, rng: Optional[random.Random] = None) -> Track:
    """
    Rotates the track's checkpoint/start-line index so the white Start/Finish line (cp[0])
    and starting grid move together to a new (or random) gate along the circuit.
    """
    n = min(len(track.outer_points), len(track.inner_points))
    if n < 3:
        return track

    idx = (rng.randrange(n) if rng is not None else random.randrange(n)) if start_idx is None else (start_idx % n)
    if idx == 0:
        return track

    rot_outer = track.outer_points[idx:] + track.outer_points[:idx]
    rot_inner = track.inner_points[idx:] + track.inner_points[:idx]
    start_pos, start_angle = _compute_centerline_start(rot_outer, rot_inner, offset_ratio=0.15)
    return Track(
        name=track.name,
        outer_pts=rot_outer,
        inner_pts=rot_inner,
        start_pos=start_pos,
        start_angle=start_angle,
        is_reversed=track.is_reversed,
        track_id=track.track_id,
    )


def make_random_track(seed: Optional[int] = None, reverse: bool = False) -> Track:
    """
    Procedurally generates a smooth, geometrically valid random closed circuit using Fourier harmonics.
    """
    rng = random.Random(seed)
    cx, cy = 380.0, 360.0

    for attempt in range(80):
        num_pts = rng.randint(14, 18)
        base_rx = rng.uniform(210.0, 245.0)
        base_ry = rng.uniform(195.0, 225.0)
        half_width = rng.uniform(43.0, 52.0)

        # Low-frequency harmonic perturbations for smooth corners and chicanes
        amps = [rng.uniform(12.0, 42.0), rng.uniform(10.0, 34.0), rng.uniform(5.0, 20.0)]
        phases = [rng.uniform(0.0, 2.0 * math.pi) for _ in range(3)]

        center_pts: List[Point] = []
        for i in range(num_pts):
            # Start near top-left (-3*pi/4) and proceed clockwise in screen coords (increasing angle)
            theta = -0.75 * math.pi + (2.0 * math.pi * i) / num_pts
            dr = (
                amps[0] * math.cos(2.0 * theta + phases[0])
                + amps[1] * math.cos(3.0 * theta + phases[1])
                + amps[2] * math.cos(4.0 * theta + phases[2])
            )
            rx = max(135.0, min(265.0, base_rx + dr))
            ry = max(125.0, min(245.0, base_ry + dr * 0.9))
            px = cx + rx * math.cos(theta)
            py = cy + ry * math.sin(theta)
            center_pts.append((px, py))

        outer_pts, inner_pts = _build_track_from_centerline("Random Circuit", "random", center_pts, half_width=half_width)
        if validate_track_geometry(outer_pts, inner_pts):
            start_pos, start_angle = _compute_centerline_start(outer_pts, inner_pts, offset_ratio=0.15)
            seed_tag = f"#{seed}" if seed is not None else ""
            track = Track(
                name=f"Procedural Circuit {seed_tag}".strip(),
                outer_pts=outer_pts,
                inner_pts=inner_pts,
                start_pos=start_pos,
                start_angle=start_angle,
                track_id="random",
            )
            return make_reversed_track(track) if reverse else track

    # Safe fallback
    fallback = make_grand_prix_track()
    return make_reversed_track(fallback) if reverse else fallback


TRACK_PRESETS = {
    "grand_prix": make_grand_prix_track,
    "oval": make_oval_speedway,
    "monaco": make_monaco_circuit,
    "mountain": make_dragon_mountain_track,
    "dragon": make_dragon_mountain_track,
    "hairpin": make_hairpin_circuit,
    "chicane": make_chicane_circuit,
    "narrow90": make_narrow90_circuit,
    "narrow_90": make_narrow90_circuit,
}

CORE_TRACK_NAMES = ["grand_prix", "oval", "monaco", "mountain"]
TRACK_NAMES = ["grand_prix", "oval", "monaco", "mountain", "hairpin", "chicane", "narrow90"]


def get_track(name: str, reverse: bool = False, seed: Optional[int] = None) -> Track:
    """Returns a Track instance by name (supports 'random', reverse=True, or '_rev' suffix)."""
    clean_name = name.lower().replace("-", "_").replace(" ", "_")
    if clean_name.endswith("_rev"):
        clean_name = clean_name[:-4]
        reverse = True
    elif clean_name.endswith(":rev"):
        clean_name = clean_name[:-4]
        reverse = True

    if clean_name == "random":
        return make_random_track(seed=seed, reverse=reverse)

    factory = TRACK_PRESETS.get(clean_name, make_grand_prix_track)
    track = factory()
    if reverse:
        return make_reversed_track(track)
    return track

