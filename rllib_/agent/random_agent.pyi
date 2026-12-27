from typing import Any

from rllib_.environment import AbstractEnvironment
from rllib_.policy import RandomPolicy

from .abstract_agent import AbstractAgent

class RandomAgent(AbstractAgent):
    """Agent that interacts randomly in an environment."""

    policy: RandomPolicy
    def __init__(
        self, environment: AbstractEnvironment, *args: Any, **kwargs: Any,
    ) -> None: ...
