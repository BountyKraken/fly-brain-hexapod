"""Where motor commands go.

Three links, all with the same interface:

* ``print`` -- one line per command on stdout. The default, because it needs no
  hardware and makes the brain's output readable while tuning.
* ``udp``   -- newline-delimited JSON datagrams, which is what the ESP32-S3
  firmware in ``firmware/`` listens for. Fire-and-forget on purpose: a dropped
  packet must never stall the brain loop, and the next one is 33 ms away.
* ``null``  -- discard.

Sending is rate-limited independently of the frame rate so a 60 FPS loop does
not flood a microcontroller that can only service 30 updates a second.
"""

from __future__ import annotations

import json
import socket
import time
from typing import Protocol

from ..config import RobotConfig
from ..control.decoder import MotorCommand
from .gait import GaitEngine, JointAngles

__all__ = ["NullLink", "PrintLink", "RobotLink", "UdpJsonLink", "make_link"]


class RobotLink(Protocol):
    """Anything that can receive motor commands."""

    def send(self, cmd: MotorCommand, angles: JointAngles | None = None) -> bool: ...

    def close(self) -> None: ...

    @property
    def description(self) -> str: ...


class _RateLimited:
    def __init__(self, send_hz: float) -> None:
        self._min_interval = 1.0 / send_hz if send_hz > 0 else 0.0
        self._last = 0.0
        self.sent = 0
        self.skipped = 0

    def _due(self) -> bool:
        now = time.perf_counter()
        if self._min_interval and (now - self._last) < self._min_interval:
            self.skipped += 1
            return False
        self._last = now
        self.sent += 1
        return True


def payload_for(cmd: MotorCommand, angles: JointAngles | None, seq: int) -> dict:
    """The wire format. Kept small and flat: a microcontroller has to parse it."""
    out: dict = {
        "seq": seq,
        "t": round(cmd.t, 3),
        "mode": cmd.behaviour.value,
        "fwd": round(cmd.forward, 3),
        "turn": round(cmd.turn, 3),
        "gain": round(cmd.intensity, 3),
    }
    if angles is not None:
        out["joints"] = angles.flat()
    return out


class NullLink(_RateLimited):
    def __init__(self, cfg: RobotConfig | None = None) -> None:
        super().__init__(0.0)

    def send(self, cmd: MotorCommand, angles: JointAngles | None = None) -> bool:
        self.sent += 1
        return True

    def close(self) -> None:
        return None

    @property
    def description(self) -> str:
        return "null (commands discarded)"


class PrintLink(_RateLimited):
    def __init__(self, cfg: RobotConfig | None = None) -> None:
        cfg = cfg or RobotConfig()
        super().__init__(cfg.send_hz)
        self.cfg = cfg
        self._seq = 0

    def send(self, cmd: MotorCommand, angles: JointAngles | None = None) -> bool:
        if not self._due():
            return False
        self._seq += 1
        rates = " ".join(f"{k}={v:.0f}" for k, v in sorted(cmd.rates_hz.items()))
        print(
            f"[motor {self._seq:>6}] {cmd.behaviour.value:<6} "
            f"fwd={cmd.forward:+.2f} turn={cmd.turn:+.2f} gain={cmd.intensity:.2f}  {rates}",
            flush=True,
        )
        return True

    def close(self) -> None:
        return None

    @property
    def description(self) -> str:
        return f"print @ {self.cfg.send_hz:.0f} Hz"


class UdpJsonLink(_RateLimited):
    """Newline-delimited JSON over UDP."""

    def __init__(self, cfg: RobotConfig | None = None) -> None:
        cfg = cfg or RobotConfig()
        super().__init__(cfg.send_hz)
        self.cfg = cfg
        self._seq = 0
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.setblocking(False)
        self._addr = (cfg.host, int(cfg.port))
        self.errors = 0

    def send(self, cmd: MotorCommand, angles: JointAngles | None = None) -> bool:
        if not self._due():
            return False
        self._seq += 1
        body = payload_for(cmd, angles if self.cfg.send_joint_angles else None, self._seq)
        try:
            self._sock.sendto((json.dumps(body) + "\n").encode("utf-8"), self._addr)
        except OSError:
            # A robot that is off, or a dropped packet, must not stall the brain.
            self.errors += 1
            return False
        return True

    def close(self) -> None:
        self._sock.close()

    @property
    def description(self) -> str:
        kind = "joints" if self.cfg.send_joint_angles else "command"
        return f"udp {self.cfg.host}:{self.cfg.port} ({kind}) @ {self.cfg.send_hz:.0f} Hz"


def make_link(cfg: RobotConfig) -> RobotLink:
    kinds = {"print": PrintLink, "udp": UdpJsonLink, "null": NullLink}
    if cfg.link not in kinds:
        raise ValueError(f"robot.link must be one of {sorted(kinds)} (got {cfg.link!r})")
    return kinds[cfg.link](cfg)  # type: ignore[return-value]


__all__ += ["GaitEngine", "payload_for"]
