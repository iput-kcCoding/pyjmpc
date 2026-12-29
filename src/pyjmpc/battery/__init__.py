"""Fast charging of a lithium-ion cell, the battery case study of the textbook."""

from __future__ import annotations

from pyjmpc.battery.charging import (
    ChargingSetup,
    ConstantCurrentConstantVoltage,
    ScheduledController,
    charging_controller,
    linear_model,
)
from pyjmpc.battery.model import ChargingModel
from pyjmpc.battery.parameters import LG_M50

__all__ = [
    "LG_M50",
    "ChargingModel",
    "ChargingSetup",
    "ConstantCurrentConstantVoltage",
    "ScheduledController",
    "charging_controller",
    "linear_model",
]
