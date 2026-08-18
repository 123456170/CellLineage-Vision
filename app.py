import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, Circle, Rectangle
from collections import deque
from dataclasses import dataclass, field
from typing import Optional, List, Dict
import math
import time
import colorsys
import json
import pandas as pd


# =====================================================================
# CellLineage Vision — Live Tracking Demo
# Synthetic demonstration of a microscopy cell-tracking pipeline.
#
# Module boundaries:
#   1. SyntheticCultureSimulator  - synthetic microscopy/video generator
#   2. Mitosis confirmation       - confidence model + review queue
#   3. Lineage tree construction  - live SVG tree + JSON export
#   4. Analytics                  - dose-response and per-condition stats
#   5. Review queue               - human-in-the-loop correction logging
#
# This demo is intentionally self-contained and starts automatically.
# =====================================================================


st.set_page_config(
    page_title="CellLineage Vision — Live Tracking Demo",
    page_icon="🧫",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------------------
# Global demo constants
# ---------------------------------------------------------------------
SIM_MIN_PER_REAL_SEC = 8.0          # simulated minutes per real second at 1x speed
DIVISION_ANIMATION_SEC = 1.25       # real seconds for mitosis split animation
DEATH_ANIMATION_SEC = 1.6           # real seconds for apoptosis fade animation
CONDITION_DURATION_MIN = 140.0      # simulated minutes per dose condition
REVIEW_CONF_THRESHOLD = 0.65        # low-confidence mitosis threshold


SCENARIOS = [
    {
        "name": "Control · 0 µM",
        "dose": 0.0,
        "division_factor": 1.0,
        "death_factor": 0.35,
        "color": "#2ecc71",
    },
    {
        "name": "Drug Low · 0.1 µM",
        "dose": 0.1,
        "division_factor": 0.62,
        "death_factor": 0.95,
        "color": "#f1c40f",
    },
    {
        "name": "Drug High · 1.0 µM",
        "dose": 1.0,
        "division_factor": 0.28,
        "death_factor": 2.35,
        "color": "#e74c3c",
    },
]


# ---------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------
@dataclass
class Cell:
    id: int
    parent_id: Optional[int]
    founder_id: int
    birth_time: float
    x: float
    y: float
    base_radius: float
    radius: float
    vx: float
    vy: float
    phase: float
    cycle_length: float
    age: float = 0.0
    generation: int = 0
    state: str = "alive"  # alive, dividing, divided, dying, dead
    division_progress: float = 0.0
    death_progress: float = 0.0
    division_time: Optional[float] = None
    death_time: Optional[float] = None
    daughters: List[int] = field(default_factory=list)
    trail: deque = field(default_factory=lambda: deque(maxlen=48))
    hue: float = 0.6
    seg_conf: float = 0.9
    fate: str = "active"
    division_angle: float = 0.0
    division_event: Optional[dict] = None
    entered_from_edge: bool = False


# ---------------------------------------------------------------------
# 1. Synthetic microscopy generator + tracker ground truth
# ---------------------------------------------------------------------
class SyntheticCultureSimulator:
    """
    Generates a synthetic time-lapse cell culture:
    - amoeboid drifting blobs
    - growth during cell cycle
    - mitosis events with parent-daughter branching
    - apoptosis/disappearance events
    - FOV boundary handling and occasional edge entry

    The demo uses this synthetic ground truth as both the "image simulation"
    and the tracking output. In a full pipeline, this module would be replaced
    by real microscopy ingestion + segmentation + learned track linking.
    """

    def __init__(self, rng: np.random.Generator):
        self.rng = rng
        self.time = 0.0
        self.cells: Dict[int, Cell] = {}
        self.next_id = 1

        self.total_divisions = 0
        self.total_deaths = 0
        self.division_times: List[float] = []
        self.division_events: List[dict] = []
        self.death_events: List[dict] = []
        self.event_seq = 0

        self.scenarios = SCENARIOS
        self.condition_idx = 0
        self.condition_start = 0.0

        self.W = 820
        self.H = 520

        self.min_pop = 10
        self.target_pop = 18
        self.max_pop = 26

        self._seed_founders(16)

    @property
    def condition(self):
        return self.scenarios[self.condition_idx]

    def _new_id(self) -> int:
        cid = self.next_id
        self.next_id += 1
        return cid

    def _sample_cycle_length(self, generation: int) -> float:
        base = float(self.rng.normal(190, 45))
        if generation > 0:
            base *= 0.96
        return float(np.clip(base, 95, 360))

    def _make_cell(
        self,
        x: float,
        y: float,
        radius: float,
        parent_id: Optional[int],
        founder_id: Optional[int],
        generation: int,
        hue: Optional[float] = None,
    ) -> Cell:
        cid = self._new_id()
        if founder_id is None:
            founder_id = cid
        if hue is None:
            hue = (cid * 0.61803398875) % 1.0

        cell = Cell(
            id=cid,
            parent_id=parent_id,
            founder_id=founder_id,
            birth_time=self.time,
            x=float(x),
            y=float(y),
            base_radius=float(radius),
            radius=float(radius),
            vx=float(self.rng.uniform(-9, 9)),
            vy=float(self.rng.uniform(-9, 9)),
            phase=float(self.rng.uniform(0, 2 * math.pi)),
            cycle_length=self._sample_cycle_length(generation),
            age=0.0,
            generation=generation,
            hue=float(hue % 1.0),
        )
        cell.trail.append((cell.x, cell.y))
        self.cells[cid] = cell
        return cell

    def _seed_founders(self, n: int):
        for i in range(n):
            x = float(self.rng.uniform(60, self.W - 60))
            y = float(self.rng.uniform(50, self.H - 50))
            r = float(self.rng.uniform(9, 14))
            hue = (i * 0.61803398875) % 1.0
            cell = self._make_cell(x, y, r, None, None, 0, hue)
            cell.age = float(self.rng.uniform(0.0, 0.88) * cell.cycle_length)

        # Force a couple of early division events so the live demo is immediate.
        ids = sorted(self.cells.keys())
        for cid in ids[:2]:
            self.cells[cid].age = self.cells[cid].cycle_length * 0.995

    def step(
        self,
        dt_real: float,
        speed: float,
        jump_requested: bool,
        auto_cycle: bool,
        manual_condition_idx: int = 0,
    ):
        if dt_real <= 0:
            return

        dt_sim = dt_real * SIM_MIN_PER_REAL_SEC * float(speed)
        self.time += dt_sim

        if auto_cycle:
            if self.time - self.condition_start >= CONDITION_DURATION_MIN:
                self.condition_idx = (self.condition_idx + 1) % len(self.scenarios)
                self.condition_start = self.time
        else:
            if 0 <= manual_condition_idx < len(self.scenarios):
                if manual_condition_idx != self.condition_idx:
                    self.condition_idx = manual_condition_idx
                    self.condition_start = self.time

        cond = self.condition

        # Update animation/state for visible cells.
        for cell in list(self.cells.values()):
            if cell.state == "alive":
                self._update_alive(cell, dt_real, dt_sim, speed)
            elif cell.state == "dividing":
                cell.division_progress += dt_real * speed / DIVISION_ANIMATION_SEC
                if cell.division_progress >= 1.0:
                    self._finalize_division(cell)
            elif cell.state == "dying":
                cell.death_progress += dt_real * speed / DEATH_ANIMATION_SEC
                if cell.death_progress >= 1.0:
                    cell.state = "dead"
                    cell.fate = "apoptosis"

        # Event scaling makes probabilities less dependent on exact framerate.
        event_scale = float(np.clip((dt_real / 0.08) * speed, 0.05, 6.0))
        self._trigger_events(event_scale, jump_requested, cond)

    def _update_alive(self, cell: Cell, dt_real: float, dt_sim: float, speed: float):
        cell.phase += dt_sim * 0.35

        # Random-walk amoeboid motion.
        cell.vx = cell.vx * 0.97 + float(self.rng.normal(0, 5.0)) * dt_real * speed
        cell.vy = cell.vy * 0.97 + float(self.rng.normal(0, 5.0)) * dt_real * speed

        sp = math.hypot(cell.vx, cell.vy)
        max_speed = 16.0
        if sp > max_speed:
            cell.vx *= max_speed / sp
            cell.vy *= max_speed / sp

        cell.x += cell.vx * dt_real * speed
        cell.y += cell.vy * dt_real * speed

        # FOV boundary handling: bounce instead of disappearing.
        margin = cell.radius + 4.0
        if cell.x < margin:
            cell.x = margin
            cell.vx = abs(cell.vx)
        elif cell.x > self.W - margin:
            cell.x = self.W - margin
            cell.vx = -abs(cell.vx)

        if cell.y < margin:
            cell.y = margin
            cell.vy = abs(cell.vy)
        elif cell.y > self.H - margin:
            cell.y = self.H - margin
            cell.vy = -abs(cell.vy)

        cell.age += dt_sim

        growth = min(1.0, cell.age / max(1.0, cell.cycle_length))
        cell.radius = (
            cell.base_radius
            * (1.0 + 0.50 * growth)
            * (1.0 + 0.045 * math.sin(cell.phase))
        )

        cell.trail.append((cell.x, cell.y))
        cell.seg_conf = float(
            np.clip(cell.seg_conf + self.rng.normal(0, 0.015), 0.55, 0.995)
        )

    def _trigger_events(self, event_scale: float, jump_requested: bool, cond: dict):
        alive_cells = [c for c in self.cells.values() if c.state == "alive"]
        active_count = len(
            [c for c in self.cells.values() if c.state in ("alive", "dividing")]
        )

        # Jump-to-next-division helper.
        if jump_requested and alive_cells:
            candidates = [c for c in alive_cells if c.age >= 0.70 * c.cycle_length]
            if not candidates:
                candidates = alive_cells
            target = candidates[int(self.rng.integers(len(candidates)))]
            target.age = max(target.age, target.cycle_length)
            self._start_division(target, forced=True)

        for cell in alive_cells:
            if cell.state != "alive":
                continue

            mature = cell.age >= cell.cycle_length

            # Mitosis triggering.
            if mature and active_count < self.max_pop:
                overcrowd = max(0.0, (active_count - self.target_pop) / float(self.target_pop))
                p_div = 0.022 * cond["division_factor"] * event_scale
                if overcrowd > 0:
                    p_div *= max(0.08, 1.0 - 1.7 * overcrowd)
                if active_count < self.min_pop:
                    p_div *= 1.8

                if self.rng.random() < p_div:
                    self._start_division(cell)

            # Apoptosis triggering.
            if cell.state == "alive":
                p_death = 0.0009 * cond["death_factor"] * event_scale
                if active_count > self.target_pop:
                    p_death *= 1.7
                if active_count < self.min_pop:
                    p_death *= 0.35

                if self.rng.random() < p_death:
                    self._start_death(cell)
                    active_count -= 1

        # Occasional cell entering FOV.
        if active_count < 8 and self.rng.random() < 0.05 * event_scale:
            self._spawn_edge_cell()

    def _start_division(self, cell: Cell, forced: bool = False):
        if cell.state != "alive":
            return

        cell.state = "dividing"
        cell.division_progress = 0.0
        cell.division_time = self.time
        cell.division_angle = float(self.rng.uniform(0, math.pi))

        self.event_seq += 1

        # Synthetic mitosis-confirmation classifier confidence.
        conf = float(
            np.clip(
                self.rng.beta(7, 2) * 0.35 + 0.62 + self.rng.normal(0, 0.04),
                0.05,
                0.99,
            )
        )
        if self.rng.random() < 0.16:
            conf = float(self.rng.uniform(0.38, 0.62))
        if forced:
            conf = max(conf, 0.75)

        event = {
            "id": self.event_seq,
            "time": self.time,
            "parent_id": cell.id,
            "daughter_ids": [],
            "confidence": conf,
            "condition": self.condition["name"],
            "review": "auto-confirmed" if conf >= REVIEW_CONF_THRESHOLD else "pending",
        }

        self.division_events.append(event)
        if len(self.division_events) > 120:
            self.division_events = self.division_events[-120:]

        cell.division_event = event

    def _finalize_division(self, cell: Cell):
        if cell.state != "dividing":
            return

        daughter_ids = []
        angle = cell.division_angle
        sep = cell.radius * 0.85

        for off in (0.0, math.pi):
            dx = math.cos(angle + off) * sep
            dy = math.sin(angle + off) * sep

            nx = float(np.clip(cell.x + dx, 12, self.W - 12))
            ny = float(np.clip(cell.y + dy, 12, self.H - 12))

            daughter = self._make_cell(
                nx,
                ny,
                max(5.5, cell.radius * 0.58),
                parent_id=cell.id,
                founder_id=cell.founder_id,
                generation=cell.generation + 1,
                hue=cell.hue + float(self.rng.normal(0, 0.015)),
            )

            daughter.vx = math.cos(angle + off) * float(self.rng.uniform(4, 9))
            daughter.vy = math.sin(angle + off) * float(self.rng.uniform(4, 9))
            daughter.cycle_length = self._sample_cycle_length(daughter.generation)

            daughter_ids.append(daughter.id)

        cell.state = "divided"
        cell.fate = "divided"
        cell.daughters = daughter_ids

        self.total_divisions += 1
        self.division_times.append(self.time)
        if len(self.division_times) > 400:
            self.division_times = self.division_times[-400:]

        if cell.division_event is not None:
            cell.division_event["daughter_ids"] = daughter_ids

    def _start_death(self, cell: Cell):
        if cell.state != "alive":
            return

        cell.state = "dying"
        cell.death_progress = 0.0
        cell.death_time = self.time
        cell.fate = "apoptosis"

        self.total_deaths += 1
        self.death_events.append(
            {
                "time": self.time,
                "cell_id": cell.id,
                "condition": self.condition["name"],
            }
        )
        if len(self.death_events) > 120:
            self.death_events = self.death_events[-120:]

    def _spawn_edge_cell(self):
        edge = int(self.rng.integers(4))
        radius = float(self.rng.uniform(7, 10))

        if edge == 0:  # left
            x = radius + 3
            y = float(self.rng.uniform(20, self.H - 20))
            vx = abs(float(self.rng.uniform(6, 12)))
            vy = float(self.rng.uniform(-5, 5))
        elif edge == 1:  # right
            x = self.W - radius - 3
            y = float(self.rng.uniform(20, self.H - 20))
            vx = -abs(float(self.rng.uniform(6, 12)))
            vy = float(self.rng.uniform(-5, 5))
        elif edge == 2:  # top
            x = float(self.rng.uniform(20, self.W - 20))
            y = radius + 3
            vx = float(self.rng.uniform(-5, 5))
            vy = abs(float(self.rng.uniform(6, 12)))
        else:  # bottom
            x = float(self.rng.uniform(20, self.W - 20))
            y = self.H - radius - 3
            vx = float(self.rng.uniform(-5, 5))
            vy = -abs(float(self.rng.uniform(6, 12)))

        cell = self._make_cell(x, y, radius, None, None, 0)
        cell.entered_from_edge = True
        cell.vx = vx
        cell.vy = vy
        cell.hue = float(self.rng.random())


# ---------------------------------------------------------------------
# 2. Human-in-the-loop review queue
# ---------------------------------------------------------------------
class ReviewQueue:
    def __init__(self):
        self.pending: List[dict] = []
        self.seen = set()
        self.corrections: List[dict] = []

    def sync(self, sim: SyntheticCultureSimulator):
        for ev in sim.division_events:
            if ev.get("confidence", 1.0) < REVIEW_CONF_THRESHOLD and ev["id"] not in self.seen:
                self.seen.add(ev["id"])
                ev["review"] = "pending"
                self.pending.append(ev)

        self.pending = [ev for ev in self.pending if ev.get("review") == "pending"][-6:]

    def resolve(self, ev: dict, decision: str):
        ev["review"] = decision
        self.corrections.append(
            {
                "event_id": ev.get("id"),
                "decision": decision,
                "real_time": time.time(),
            }
        )
        self.pending = [e for e in self.pending if e.get("id") != ev.get("id")]


# ---------------------------------------------------------------------
# 3. High-content analytics / dose-response statistics
# ---------------------------------------------------------------------
class Analytics:
    def __init__(self):
        self.stats: Dict[str, dict] = {}
        self.last_divisions = 0
        self.last_deaths = 0

    def update(self, sim: SyntheticCultureSimulator, dt_sim: float):
        if dt_sim <= 0:
            return

        name = sim.condition["name"]
        dose = sim.condition["dose"]

        if name not in self.stats:
            self.stats[name] = {
                "dose": dose,
                "exposure_min": 0.0,
                "divisions": 0,
                "deaths": 0,
                "cell_time": 0.0,
            }

        s = self.stats[name]
        s["exposure_min"] += dt_sim

        active = len([c for c in sim.cells.values() if c.state in ("alive", "dividing")])
        s["cell_time"] += active * dt_sim

        s["divisions"] += sim.total_divisions - self.last_divisions
        s["deaths"] += sim.total_deaths - self.last_deaths

        self.last_divisions = sim.total_divisions
        self.last_deaths = sim.total_deaths

    def table(self):
        rows = []
        for name, s in self.stats.items():
            cell_hours = s["cell_time"] / 60.0
            div_rate = (100.0 * s["divisions"] / cell_hours) if cell_hours > 1e-6 else 0.0
            death_rate = (100.0 * s["deaths"] / cell_hours) if cell_hours > 1e-6 else 0.0

            rows.append(
                {
                    "Condition": name,
                    "Dose (µM)": s["dose"],
                    "Exposure (min)": round(s["exposure_min"], 1),
                    "Divisions": s["divisions"],
                    "Divisions / 100 cell-h": round(div_rate, 2),
                    "Apoptosis / 100 cell-h": round(death_rate, 2),
                }
            )

        rows.sort(key=lambda r: r["Dose (µM)"])
        return rows

    def fit_dose_response(self, doses, responses):
        """
        Lightweight 4-parameter-logistic-style grid fit.
        This is intentionally simple and dependency-free.
        """
        x = np.asarray(doses, dtype=float) + 1e-3
        y = np.asarray(responses, dtype=float)

        if len(x) < 2 or np.all(y == 0):
            return None

        ymin = min(0.0, float(np.min(y)))
        ymax = max(0.1, float(np.max(y)) * 1.15 + 0.05)

        emins = np.linspace(ymin, float(np.mean(y)), 4)
        emaxs = np.linspace(float(np.mean(y)), ymax, 4)

        lo = max(1e-3, float(np.min(x)) * 0.2)
        hi = max(1.0, float(np.max(x)) * 5.0)
        if hi <= lo:
            hi = lo * 10.0

        ec50s = np.logspace(np.log10(lo), np.log10(hi), 12)
        hills = [0.7, 1.0, 1.8, 3.0]

        best = None
        best_err = float("inf")

        for emin in emins:
            for emax in emaxs:
                if emax <= emin:
                    continue
                for ec50 in ec50s:
                    for hill in hills:
                        pred = emin + (emax - emin) / (1.0 + (x / ec50) ** hill)
                        err = float(np.mean((pred - y) ** 2))
                        if err < best_err:
                            best_err = err
                            best = (float(emin), float(emax), float(ec50), float(hill))

        return best


# ---------------------------------------------------------------------
# Controller object stored in Streamlit session_state
# ---------------------------------------------------------------------
class CellLineageVisionDemo:
    def __init__(self):
        self.rng = np.random.default_rng(int(time.time() * 1000) % (2**32))
        self.sim = SyntheticCultureSimulator(self.rng)
        self.analytics = Analytics()
        self.review = ReviewQueue()
        self.last_real = time.time()

    def update(
        self,
        speed: float,
        paused: bool,
        jump: bool,
        auto_cycle: bool,
        manual_condition_idx: int,
    ):
        now = time.time()
        dt_real = min(0.35, max(0.0, now - self.last_real))
        self.last_real = now

        if paused:
            return

        self.sim.step(dt_real, speed, jump, auto_cycle, manual_condition_idx)

        dt_sim = dt_real * SIM_MIN_PER_REAL_SEC * speed
        self.analytics.update(self.sim, dt_sim)
        self.review.sync(self.sim)


# ---------------------------------------------------------------------
# Rendering helpers
# ---------------------------------------------------------------------
def hsv_color(h: float, s: float = 0.78, v: float = 0.95):
    r, g, b = colorsys.hsv_to_rgb(h % 1.0, s, v)
    return (r, g, b)


def mean_division_interval(sim: SyntheticCultureSimulator):
    if len(sim.division_times) < 2:
        return None
    diffs = np.diff(np.asarray(sim.division_times[-30:]))
    if len(diffs) == 0:
        return None
    return float(np.mean(diffs))


def render_stats(sim: SyntheticCultureSimulator):
    active = [c for c in sim.cells.values() if c.state in ("alive", "dividing")]
    active_count = len(active)
    total_divisions = sim.total_divisions
    deaths = sim.total_deaths
    mdi = mean_division_interval(sim)

    max_gen = max([c.generation for c in active], default=0)

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Active cells", active_count)
    c2.metric("Total divisions", total_divisions)
    c3.metric(
        "Mean division interval",
        "—" if mdi is None else f"{mdi:.0f} min",
    )
    c4.metric("Apoptosis events", deaths)
    c5.metric("Max generation", max_gen)

    st.caption(
        f"Synthetic demo · simulated time: {sim.time:.0f} min · "
        f"current condition: {sim.condition['name']} · "
        f"dose: {sim.condition['dose']} µM"
    )


def render_microscopy_view(sim: SyntheticCultureSimulator):
    fig, ax = plt.subplots(figsize=(6.9, 4.35), dpi=100)
    ax.set_facecolor("#0b0f14")
    fig.patch.set_facecolor("#0b0f14")

    ax.set_xlim(0, sim.W)
    ax.set_ylim(0, sim.H)
    ax.axis("off")

    ax.add_patch(
        Rectangle(
            (2, 2),
            sim.W - 4,
            sim.H - 4,
            fill=False,
            edgecolor="#33475b",
            linewidth=1.2,
            linestyle="--",
        )
    )

    visible = [
        c
        for c in sim.cells.values()
        if c.state in ("alive", "dividing", "dying")
    ]

    # Trails
    for cell in visible:
        if len(cell.trail) > 2:
            xs, ys = zip(*cell.trail)
            color = hsv_color(cell.hue)
            ax.plot(xs, ys, color=color, alpha=0.35, linewidth=1.2)

    # Cells
    for cell in visible:
        track_color = hsv_color(cell.hue)

        if cell.state == "alive":
            speed = math.hypot(cell.vx, cell.vy)
            angle = math.degrees(math.atan2(cell.vy, cell.vx)) if speed > 0.5 else 0.0

            width = cell.radius * 2.0 * (1.0 + 0.12 * math.sin(cell.phase))
            height = cell.radius * 2.0 * (1.0 + 0.12 * math.cos(cell.phase * 0.8))

            edge_color = track_color
            if cell.seg_conf < REVIEW_CONF_THRESHOLD:
                edge_color = "#ff8f00"

            e = Ellipse(
                (cell.x, cell.y),
                width,
                height,
                angle=angle,
                facecolor="#cfd8dc",
                edgecolor=edge_color,
                alpha=0.82,
                linewidth=1.6,
            )
            ax.add_patch(e)

            ax.add_patch(
                Circle(
                    (cell.x, cell.y),
                    cell.radius * 0.35,
                    facecolor="#90a4ae",
                    edgecolor="none",
                    alpha=0.45,
                )
            )

            ax.text(
                cell.x,
                cell.y,
                str(cell.id),
                color="white",
                fontsize=7,
                ha="center",
                va="center",
            )

        elif cell.state == "dividing":
            p = min(1.0, cell.division_progress)

            ax.add_patch(
                Circle(
                    (cell.x, cell.y),
                    cell.radius * 1.8,
                    fill=False,
                    edgecolor="#ffd166",
                    linewidth=2.2,
                    alpha=0.9,
                )
            )

            angle = cell.division_angle
            sep = cell.radius * (0.2 + 0.9 * p)
            dx = math.cos(angle) * sep
            dy = math.sin(angle) * sep
            r = cell.radius * (0.75 + 0.15 * p)

            for s in (-1, 1):
                ax.add_patch(
                    Ellipse(
                        (cell.x + s * dx, cell.y + s * dy),
                        r * 1.8,
                        r * 1.5,
                        angle=math.degrees(angle),
                        facecolor="#cfd8dc",
                        edgecolor=track_color,
                        alpha=0.9,
                        linewidth=1.8,
                    )
                )

            ax.text(
                cell.x,
                cell.y - cell.radius * 2.1,
                f"Mitosis {cell.id}",
                color="#ffd166",
                fontsize=7,
                ha="center",
            )

        elif cell.state == "dying":
            p = min(1.0, cell.death_progress)
            ax.add_patch(
                Circle(
                    (cell.x, cell.y),
                    max(1.0, cell.radius * (1.0 - 0.45 * p)),
                    facecolor="#7f5555",
                    edgecolor="#ff6b6b",
                    alpha=0.6 * (1.0 - 0.6 * p),
                    linewidth=1.5,
                )
            )
            ax.text(
                cell.x,
                cell.y,
                f"†{cell.id}",
                color="#ff9f9f",
                fontsize=6,
                ha="center",
                va="center",
            )

    ax.text(
        8,
        sim.H - 12,
        f"{sim.condition['name']} | t={sim.time:.0f} min",
        color=sim.condition["color"],
        fontsize=8,
        alpha=0.95,
    )
    ax.text(
        sim.W - 8,
        sim.H - 12,
        "Synthetic live-cell imaging",
        color="#8899aa",
        fontsize=7,
        ha="right",
    )

    st.pyplot(fig)
    plt.close(fig)


def build_lineage_svg(sim: SyntheticCultureSimulator) -> str:
    current_time = max(sim.time, 1.0)

    selected = set()

    # Select active cells and recently dead terminal cells.
    for c in sim.cells.values():
        if c.state in ("alive", "dividing", "dying"):
            selected.add(c.id)
        elif c.state == "dead" and c.death_time is not None:
            if current_time - c.death_time < 160:
                selected.add(c.id)

    # Add ancestors so active cells have complete lineage paths.
    for cid in list(selected):
        cell = sim.cells.get(cid)
        while cell is not None and cell.parent_id is not None:
            selected.add(cell.parent_id)
            cell = sim.cells.get(cell.parent_id)

    children_map: Dict[int, List[Cell]] = {}
    for cid in selected:
        cell = sim.cells[cid]
        children_map[cid] = [
            sim.cells[d]
            for d in cell.daughters
            if d in sim.cells and d in selected
        ]

    roots = [
        cid
        for cid in selected
        if sim.cells[cid].parent_id is None or sim.cells[cid].parent_id not in selected
    ]

    if not roots and selected:
        roots = list(selected)

    roots.sort(key=lambda cid: sim.cells[cid].id)

    pos: Dict[int, float] = {}
    node_order: List[int] = []
    leaf_counter = 0

    def layout(cid: int) -> float:
        nonlocal leaf_counter
        children = children_map.get(cid, [])
        if not children:
            y = leaf_counter
            leaf_counter += 1
        else:
            ys = [layout(ch.id) for ch in children]
            y = sum(ys) / len(ys)

        pos[cid] = y
        node_order.append(cid)
        return y

    for rid in roots:
        layout(rid)

    if leaf_counter == 0:
        return "<div style='color:#90a4ae'>No lineage yet.</div>"

    row_h = 19
    top = 24
    left = 12
    right = 95
    width = 470
    height = top + leaf_counter * row_h + 26

    x_max = max(current_time, 1.0)
    x_scale = (width - left - right) / x_max

    def X(t: float) -> float:
        return left + max(0.0, min(x_max, float(t))) * x_scale

    def Y(cid: int) -> float:
        return top + pos[cid] * row_h

    svg = [
        f"<svg xmlns='http://www.w3.org/2000/svg' width='100%' height='{height}' "
        f"viewBox='0 0 {width} {height}' "
        "style='background:#0d1117;border-radius:8px;'>"
    ]

    # Time ticks
    for frac in (0.0, 0.5, 1.0):
        t = frac * x_max
        x = X(t)
        svg.append(
            f"<line x1='{x:.1f}' y1='12' x2='{x:.1f}' y2='{height - 10}' "
            "stroke='#263238' stroke-width='1'/>"
        )
        svg.append(
            f"<text x='{x:.1f}' y='10' fill='#78909c' font-size='9' "
            "text-anchor='middle'>{t:.0f}m</text>"
        )

    # Edges
    for cid in node_order:
        cell = sim.cells[cid]
        px = X(cell.birth_time)
        py = Y(cid)

        for child in children_map.get(cid, []):
            cx = X(child.birth_time)
            cy = Y(child.id)
            svg.append(
                f"<path d='M {px:.1f} {py:.1f} L {cx:.1f} {py:.1f} "
                f"L {cx:.1f} {cy:.1f}' fill='none' stroke='#546e7a' "
                "stroke-width='1.4' opacity='0.85'/>"
            )

        # Continuation lines for leaves/current cells.
        if not children_map.get(cid, []):
            if cell.state in ("alive", "dividing"):
                end_t = current_time
                stroke = "#00e676"
                dash = "4,3"
                opacity = 0.75
            elif cell.state == "dying":
                end_t = cell.death_time if cell.death_time is not None else current_time
                stroke = "#ffb300"
                dash = "2,2"
                opacity = 0.75
            elif cell.state == "dead":
                end_t = cell.death_time if cell.death_time is not None else cell.birth_time
                stroke = "#ff5252"
                dash = "1,2"
                opacity = 0.75
            else:
                end_t = cell.division_time if cell.division_time is not None else cell.birth_time
                stroke = "#40c4ff"
                dash = "3,3"
                opacity = 0.65

            if end_t > cell.birth_time:
                svg.append(
                    f"<line x1='{px:.1f}' y1='{py:.1f}' x2='{X(end_t):.1f}' y2='{py:.1f}' "
                    f"stroke='{stroke}' stroke-width='1.2' stroke-dasharray='{dash}' "
                    f"opacity='{opacity}'/>"
                )

    # Nodes and labels
    for cid in node_order:
        cell = sim.cells[cid]
        px = X(cell.birth_time)
        py = Y(cid)

        if cell.state == "alive":
            fill = "#00e676"
        elif cell.state == "dividing":
            fill = "#ffb300"
        elif cell.state == "dying":
            fill = "#ff7043"
        elif cell.state == "dead":
            fill = "#ef5350"
        elif cell.state == "divided":
            fill = "#40c4ff"
        else:
            fill = "#90a4ae"

        title = f"Cell {cid} | gen {cell.generation} | born {cell.birth_time:.0f} min"
        if cell.division_time is not None:
            title += f" | divided {cell.division_time:.0f} min"
        if cell.death_time is not None:
            title += f" | died {cell.death_time:.0f} min"

        svg.append(
            f"<circle cx='{px:.1f}' cy='{py:.1f}' r='4.2' fill='{fill}' "
            f"stroke='#0d1117' stroke-width='1'><title>{title}</title></circle>"
        )

        if not children_map.get(cid, []):
            label = f"#{cid}"
            if cell.state == "dead":
                label += " †"
            if cell.state == "dividing":
                label += " ⏳"

            svg.append(
                f"<text x='{width - right + 8:.1f}' y='{py + 3:.1f}' "
                "fill='#cfd8dc' font-size='10' font-family='monospace'>"
                f"{label}</text>"
            )

    svg.append("</svg>")
    return "".join(svg)


def render_event_panel(demo: CellLineageVisionDemo):
    sim = demo.sim
    review = demo.review

    st.markdown("#### Division event log")
    rows = []
    for ev in reversed(sim.division_events[-10:]):
        rows.append(
            {
                "Sim time (min)": round(ev["time"], 1),
                "Parent": ev["parent_id"],
                "Daughters": ",".join(map(str, ev["daughter_ids"])) or "…",
                "Confidence": round(ev["confidence"], 2),
                "Review": ev["review"],
            }
        )

    if rows:
        df = pd.DataFrame(rows)
        st.dataframe(df, use_container_width=True, height=190)
    else:
        st.info("No division events yet.")

    pending = [ev for ev in review.pending if ev.get("review") == "pending"][-3:]

    if pending:
        st.markdown("##### Human-in-the-loop review queue")
        for ev in pending:
            st.warning(
                f"Low-confidence mitosis: parent #{ev['parent_id']} at "
                f"{ev['time']:.0f} min, confidence {ev['confidence']:.2f}"
            )
            b1, b2, _ = st.columns([1, 1, 2])
            if b1.button("Confirm", key=f"confirm_{ev['id']}"):
                review.resolve(ev, "confirmed")
            if b2.button("Reject", key=f"reject_{ev['id']}"):
                review.resolve(ev, "rejected")
    else:
        st.caption("No pending low-confidence division calls.")


def render_analytics(demo: CellLineageVisionDemo):
    rows = demo.analytics.table()

    if not rows:
        st.info("No analytics accumulated yet.")
        return

    df = pd.DataFrame(rows)
    st.dataframe(df, use_container_width=True)

    doses = [r["Dose (µM)"] for r in rows]
    rates = [r["Divisions / 100 cell-h"] for r in rows]

    fig, ax = plt.subplots(figsize=(5.2, 2.6), dpi=100)
    ax.set_facecolor("#0b0f14")
    fig.patch.set_facecolor("#0b0f14")

    ax.scatter(doses, rates, color="#00e5ff", s=42, label="Observed")

    fit = demo.analytics.fit_dose_response(doses, rates)
    if fit is not None:
        emin, emax, ec50, hill = fit
        xs = np.logspace(
            np.log10(max(1e-3, min([d + 1e-3 for d in doses]) * 0.5)),
            np.log10(max(max([d + 1e-3 for d in doses]) * 2.0, 1.0)),
            100,
        )
        ys = emin + (emax - emin) / (1.0 + (xs / ec50) ** hill)
        ax.plot(xs, ys, color="#ff4081", linewidth=2, label="Fit")

    ax.set_xscale("symlog")
    ax.set_xlabel("Dose (µM)", color="#cfd8dc", fontsize=8)
    ax.set_ylabel("Divisions / 100 cell-h", color="#cfd8dc", fontsize=8)
    ax.tick_params(colors="#90a4ae", labelsize=7)
    ax.grid(True, alpha=0.15)
    ax.legend(facecolor="#11151c", edgecolor="#263238", fontsize=7, labelcolor="#cfd8dc")

    st.pyplot(fig)
    plt.close(fig)

    cycles = [
        c.cycle_length
        for c in demo.sim.cells.values()
        if c.state in ("alive", "dividing")
    ]

    if cycles:
        fig2, ax2 = plt.subplots(figsize=(5.2, 2.2), dpi=100)
        ax2.set_facecolor("#0b0f14")
        fig2.patch.set_facecolor("#0b0f14")
        ax2.hist(cycles, bins=14, color="#7c4dff", alpha=0.8)
        ax2.set_title("Cell-cycle length distribution (active cells)", color="#cfd8dc", fontsize=9)
        ax2.tick_params(colors="#90a4ae", labelsize=7)
        ax2.grid(True, alpha=0.15)
        st.pyplot(fig2)
        plt.close(fig2)


def build_lineage_json(sim: SyntheticCultureSimulator) -> str:
    payload = {
        "generated_at_real_time": time.time(),
        "sim_time_min": sim.time,
        "condition": sim.condition["name"],
        "dose_um": sim.condition["dose"],
        "total_divisions": sim.total_divisions,
        "total_deaths": sim.total_deaths,
        "cells": [],
        "division_events": sim.division_events[-100:],
    }

    for c in list(sim.cells.values())[-500:]:
        payload["cells"].append(
            {
                "id": c.id,
                "parent_id": c.parent_id,
                "founder_id": c.founder_id,
                "generation": c.generation,
                "birth_time_min": c.birth_time,
                "division_time_min": c.division_time,
                "death_time_min": c.death_time,
                "state": c.state,
                "fate": c.fate,
                "daughters": c.daughters,
                "entered_from_edge": c.entered_from_edge,
            }
        )

    return json.dumps(payload, indent=2, default=str)


def render_pipeline_readme():
    st.markdown(
        """
**Dataset assumptions**

- This demo uses a self-contained synthetic microscopy simulator.
- Real deployment would ingest multi-well time-lapse phase-contrast or fluorescence stacks.
- Synthetic cells are generated as deformable elliptical blobs with:
  - random-walk amoeboid motion,
  - growth during cell cycle,
  - noisy segmentation confidence,
  - stochastic division and apoptosis,
  - field-of-view boundary handling,
  - occasional edge entry.

**Module boundaries**

1. **Ingestion / synthetic generator**  
   Creates frames, cell shapes, motion, division events, and death events.

2. **Segmentation**  
   In a full pipeline: Cellpose-style or fine-tuned SAM2 instance segmentation.  
   In this demo: synthetic segmentation confidence and visual mask outlines.

3. **Track linking**  
   In a full pipeline: learned-affinity or GNN linker with edge types:
   - same-cell continuation,
   - mitosis parent→daughter edges,
   - death/disappearance edges.

4. **Mitosis confirmation classifier**  
   A spatiotemporal CNN would verify division candidates.  
   In this demo: a synthetic confidence model routes low-confidence events to review.

5. **Lineage construction**  
   Live SVG lineage tree plus JSON export.

6. **Analytics**  
   Per-condition division rate, apoptosis rate, and dose-response fitting.

7. **Human-in-the-loop review**  
   Low-confidence division calls appear in the review queue and can be confirmed/rejected.

**Known failure modes**

- Dense colonies cause under-segmentation and merged masks.
- Out-of-focus drift reduces segmentation confidence.
- Overlapping non-dividing cells can create false mitosis candidates.
- Rapid stage drift can break track continuity.
- Low contrast fluorescence may weaken membrane boundary detection.

**Validation path**

- Validate against public benchmarks such as Cell Tracking Challenge datasets.
- Report segmentation IoU, tracking accuracy, mitosis precision/recall.
- Report lineage-tree edit distance against curated ground truth.
- Export GraphML/JSON lineage graphs for external comparison.

**Deployment target**

- On-premise GPU workstation for interactive live-preview.
- HPC batch mode for large multi-well screens.
        """
    )


# ---------------------------------------------------------------------
# Streamlit state initialization
# ---------------------------------------------------------------------
if "paused" not in st.session_state:
    st.session_state.paused = False

if "jump" not in st.session_state:
    st.session_state.jump = False

if "speed" not in st.session_state:
    st.session_state.speed = 1.0

if "auto_cycle" not in st.session_state:
    st.session_state.auto_cycle = True

if "manual_condition_idx" not in st.session_state:
    st.session_state.manual_condition_idx = 0

if "show_analytics" not in st.session_state:
    st.session_state.show_analytics = False

if "clv" not in st.session_state:
    st.session_state.clv = CellLineageVisionDemo()


# ---------------------------------------------------------------------
# Callbacks
# ---------------------------------------------------------------------
def toggle_pause():
    st.session_state.paused = not st.session_state.paused


def request_jump():
    st.session_state.jump = True
    st.session_state.paused = False


# ---------------------------------------------------------------------
# Sidebar controls
# ---------------------------------------------------------------------
st.sidebar.title("CellLineage Vision")
st.sidebar.caption("Synthetic live-tracking demo")

st.sidebar.button(
    "Pause" if not st.session_state.paused else "Resume",
    on_click=toggle_pause,
    use_container_width=True,
)

st.sidebar.button(
    "Jump to next division event",
    on_click=request_jump,
    use_container_width=True,
)

st.session_state.speed = st.sidebar.slider(
    "Playback speed",
    min_value=0.25,
    max_value=4.0,
    value=float(st.session_state.speed),
    step=0.25,
)

st.session_state.auto_cycle = st.sidebar.checkbox(
    "Auto-cycle dose conditions",
    value=bool(st.session_state.auto_cycle),
)

scenario_names = [s["name"] for s in st.session_state.clv.sim.scenarios]

if not st.session_state.auto_cycle:
    current_idx = st.session_state.clv.sim.condition_idx
    manual_name = st.sidebar.selectbox(
        "Dose condition",
        scenario_names,
        index=current_idx if 0 <= current_idx < len(scenario_names) else 0,
    )
    st.session_state.manual_condition_idx = scenario_names.index(manual_name)
else:
    st.sidebar.caption("Dose condition cycles: Control → Low → High.")
    st.session_state.manual_condition_idx = st.session_state.clv.sim.condition_idx

st.session_state.show_analytics = st.sidebar.checkbox(
    "Show dose-response analytics",
    value=bool(st.session_state.show_analytics),
)

st.sidebar.download_button(
    "Export lineage JSON",
    data=build_lineage_json(st.session_state.clv.sim),
    file_name="celllineage.json",
    mime="application/json",
    use_container_width=True,
)

if st.sidebar.button("Reset simulation", use_container_width=True):
    st.session_state.clv = CellLineageVisionDemo()
    st.session_state.paused = False
    st.session_state.jump = False
    st.rerun()

with st.sidebar.expander("README / failure modes / benchmark", expanded=False):
    render_pipeline_readme()


# ---------------------------------------------------------------------
# Main page header
# ---------------------------------------------------------------------
st.title("CellLineage Vision — Live Tracking Demo")
st.caption(
    "Synthetic demonstration of a microscopy cell-tracking and lineage-reconstruction "
    "pipeline. The demo auto-starts and simulates live-cell imaging, tracking, mitosis "
    "detection, lineage-tree construction, and dose-response analytics."
)


# ---------------------------------------------------------------------
# Live update fragment
# ---------------------------------------------------------------------
def live_update():
    demo: CellLineageVisionDemo = st.session_state.clv

    speed = float(st.session_state.get("speed", 1.0))
    paused = bool(st.session_state.get("paused", False))
    auto_cycle = bool(st.session_state.get("auto_cycle", True))
    manual_idx = int(st.session_state.get("manual_condition_idx", 0))
    jump = bool(st.session_state.get("jump", False))

    demo.update(speed, paused, jump, auto_cycle, manual_idx)

    if jump:
        st.session_state.jump = False

    render_stats(demo.sim)

    left, right = st.columns([1.55, 1.0], gap="small")

    with left:
        st.markdown("### Live cell tracking canvas")
        render_microscopy_view(demo.sim)

        st.markdown("### Event log & review queue")
        render_event_panel(demo)

    with right:
        st.markdown("### Live lineage tree")
        svg = build_lineage_svg(demo.sim)
        st.markdown(svg, unsafe_allow_html=True)

        if st.session_state.get("show_analytics", False):
            st.markdown("### Screening analytics")
            render_analytics(demo)


# Use st.fragment when available for smooth partial reruns.
# Fallback to full rerun loop for older Streamlit versions.
if hasattr(st, "fragment"):
    live_fragment = st.fragment(run_every=0.12)(live_update)
    live_fragment()
else:
    live_update()
    time.sleep(0.12)
    try:
        st.rerun()
    except AttributeError:
        try:
            st.experimental_rerun()
        except Exception:
            pass