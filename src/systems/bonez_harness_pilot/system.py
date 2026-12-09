"""`bonez_harness` without the framework's baseline phase."""

from __future__ import annotations

from ...registry import register_system
from ..bonez_harness.system import BonezHarnessSystem


@register_system("bonez_harness_pilot")
class BonezHarnessPilotSystem(BonezHarnessSystem):
    """`bonez_harness` without the framework's baseline phase.

    The pilot's comparison arm is `memory=False`, run as its own `clbench run`. The framework baseline (a reset, and
    so a fresh org, before every instance) would add a third arm the pilot does not need.
    """

    supports_baseline = False
