"""Tripod gait generator.

Converts a behavioural command into 18 joint angles for a standard 3-DOF-per-leg
hexapod. Legs are indexed 0-5:

    0 front-left    3 front-right
    1 mid-left      4 mid-right
    2 rear-left     5 rear-right

Tripod A is {front-left, mid-right, rear-left}, tripod B is the other three;
one group swings while the other is in stance, half a cycle apart. Turning is
differential stride length, which is how a fly turns too: it does not pivot its
legs, it shortens the stride on the inside.

Angles are degrees of deflection from the neutral stance, so a servo driver only
has to add its own trim and sign convention.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from ..config import RobotConfig
from ..control.decoder import Behaviour, MotorCommand

__all__ = ["LEG_NAMES", "TRIPOD_A", "GaitEngine", "JointAngles"]

LEG_NAMES = (
    "front_left",
    "mid_left",
    "rear_left",
    "front_right",
    "mid_right",
    "rear_right",
)

#: Legs that swing together in the first half of the cycle.
TRIPOD_A = (0, 4, 2)
_IS_LEFT = (True, True, True, False, False, False)


@dataclass
class JointAngles:
    """18 angles in degrees: (coxa, femur, tibia) per leg, in LEG_NAMES order."""

    coxa: tuple[float, ...]
    femur: tuple[float, ...]
    tibia: tuple[float, ...]

    def flat(self) -> list[float]:
        out: list[float] = []
        for i in range(len(LEG_NAMES)):
            out += [self.coxa[i], self.femur[i], self.tibia[i]]
        return [round(v, 2) for v in out]


class GaitEngine:
    """Phase-driven tripod gait."""

    def __init__(self, cfg: RobotConfig | None = None) -> None:
        self.cfg = cfg or RobotConfig()
        self.phase = 0.0
        self.step_hz = 0.0

    def reset(self) -> None:
        self.phase = 0.0
        self.step_hz = 0.0

    def step(self, cmd: MotorCommand, dt: float) -> JointAngles:
        """Advance the gait clock and return the current joint angles."""
        cfg = self.cfg
        if cmd.behaviour is Behaviour.ESCAPE:
            base = cfg.escape_step_hz
        elif cmd.behaviour in (Behaviour.FORAGE, Behaviour.EXPLORE):
            base = cfg.base_step_hz
        else:
            base = 0.0
        speed = max(abs(cmd.forward), abs(cmd.turn))
        self.step_hz = base * max(speed, 0.0 if base == 0.0 else 0.25)
        self.phase = (self.phase + self.step_hz * dt) % 1.0

        coxa: list[float] = []
        femur: list[float] = []
        tibia: list[float] = []
        for leg in range(len(LEG_NAMES)):
            local = (self.phase + (0.0 if leg in TRIPOD_A else 0.5)) % 1.0
            swinging = local < 0.5
            if self.step_hz <= 0.0:
                coxa.append(0.0)
                femur.append(0.0)
                tibia.append(0.0)
                continue
            # Differential stride: a turn lengthens the stride on the outside leg
            # and shortens (or reverses) it on the inside, which spins the body
            # even when `forward` is zero. turn > 0 is a right turn (the decoder's
            # convention), so the left legs are the outside ones and get longer.
            side = 1.0 if _IS_LEFT[leg] else -1.0
            stride_cmd = max(-1.0, min(1.0, cmd.forward + cmd.turn * side * 0.9))
            # Coxa sweeps back through stance and forward through swing. The side
            # flip assumes mirrored servo mounting; see firmware/esp32s3_hexapod/README.md.
            sweep = math.cos(2.0 * math.pi * local)
            coxa.append(cfg.stride_deg * stride_cmd * sweep * side)
            if swinging:
                lift = math.sin(2.0 * math.pi * local)
                femur.append(cfg.lift_deg * lift)
                tibia.append(-cfg.lift_deg * 0.5 * lift)
            else:
                femur.append(-cfg.stance_deg * 0.25)
                tibia.append(cfg.stance_deg * 0.15)
        return JointAngles(coxa=tuple(coxa), femur=tuple(femur), tibia=tuple(tibia))
