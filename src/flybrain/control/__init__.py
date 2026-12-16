"""Sensory injection and motor decoding: the two interfaces to the brain."""

from .decoder import Behaviour, MotorCommand, MotorDecoder
from .injection import GroupBinding, InjectionMap

__all__ = ["Behaviour", "GroupBinding", "InjectionMap", "MotorCommand", "MotorDecoder"]
