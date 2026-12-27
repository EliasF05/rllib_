from typing import Any, Type

from torch.nn.modules.loss import _Loss

from rllib_.algorithms.q_learning import QLearning
from rllib_.policy import AbstractQFunctionPolicy
from rllib_.value_function import AbstractQFunction

from .off_policy_agent import OffPolicyAgent

class QLearningAgent(OffPolicyAgent):
    algorithm: QLearning
    policy: AbstractQFunctionPolicy
    def __init__(
        self,
        critic: AbstractQFunction,
        policy: AbstractQFunctionPolicy,
        criterion: Type[_Loss] = ...,
        *args: Any,
        **kwargs: Any,
    ) -> None: ...
