from typing import Any

from rllib_.algorithms.fpo import FPO
from rllib_.dataset.datatypes import Loss

from .actor_critic_agent import ActorCriticAgent

class FPOAgent(ActorCriticAgent):

    algorithm: FPO
    target_kl: float
    def __init__(
        self,
        epsilon: float = ...,
        td_lambda: float = ...,
        target_kl: float = ...,
        eta: float = ...,
        monte_carlo_target: bool = ...,
        clamp_value: bool = ...,
        *args: Any,
        **kwargs: Any,
    ) -> None: ...
    def early_stop(self, losses: Loss, **kwargs: Any) -> bool: ...
