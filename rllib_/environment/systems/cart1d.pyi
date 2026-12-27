"""Implementation of CarPole System."""

import numpy as np

from rllib_.dataset.datatypes import Action, State
from rllib_.environment.systems.ode_system import ODESystem

class Cart1d(ODESystem):
    max_action: float
    def __init__(self, step_size: float = ..., max_action: float = ...) -> None: ...
    def _ode(self, _: float, state: State, action: Action) -> State: ...
