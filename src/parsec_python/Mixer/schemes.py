"""The mixer of an SCF loop with the opt-in scheme of :mod:`.magnetization` around it, and the check of every mixer
switch before the SCF (:mod:`.anderson_schedule` too)."""

from __future__ import annotations

from .anderson_schedule import anderson_depth_setting, anderson_period_setting
from .magnetization import (
    magnetization_mixer,
    magnetization_mixing_setting,
    mixing_stall_setting,
    rotation_mixing_setting,
)


def scheme_mixer(mixer, *, channels: int = 1, points: int | None = None):
    """``mixer`` with the magnetization parameter of the joined spin channels (``channels=2``) or of the field of a
    non-collinear loop of ``points`` points, from the start or after a stall, where the switches ask for it; otherwise
    the mixer object itself."""

    return magnetization_mixer(mixer, channels=channels, points=points)


def mixer_note(mixer) -> tuple[str, ...]:
    """The NOTE a mixer of :mod:`.magnetization` has for the iteration record (its switch after a stall), else
    nothing."""

    take = getattr(mixer, "take_note", None)
    return tuple(take()) if callable(take) else ()


def validate_mixer_switches() -> None:
    """Read every mixer switch, so that an unknown value is refused before the SCF (``ValueError``)."""

    anderson_period_setting()
    anderson_depth_setting()
    magnetization_mixing_setting()
    rotation_mixing_setting()
    mixing_stall_setting()


__all__ = ["mixer_note", "scheme_mixer", "validate_mixer_switches"]
