from typing import Any

from rllib_.algorithms.policy_evaluation.gae import GAE
from rllib_.value_function import AbstractValueFunction

from .ac import ActorCritic

class GAAC(ActorCritic):
    gae: GAE
    critic: AbstractValueFunction
    critic_target: AbstractValueFunction
    def __init__(self, td_lambda: float, *args: Any, **kwargs: Any) -> None: ...
