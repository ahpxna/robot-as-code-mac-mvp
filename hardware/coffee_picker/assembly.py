"""The whole robot: every part of every section, in the frame of its own moving group."""

from __future__ import annotations

from . import base, boom, carriage, gripper, portal
from .common import Part


def build() -> list[Part]:
    """All parts in the order in which they are assembled."""
    return [part for section in (base, portal, carriage, boom, gripper) for part in section.parts()]
