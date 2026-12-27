from typing import Any, Type

from torch.nn.modules.loss import _Loss

from rllib_.algorithms.sarsa import SARSA
from rllib_.policy import AbstractQFunctionPolicy
from rllib_.value_function import AbstractQFunction

from .on_policy_agent import OnPolicyAgent

class SARSAAgent(OnPolicyAgent):
    algorithm: SARSA
    policy: AbstractQFunctionPolicy
    def __init__(
        self,
        critic: AbstractQFunction,
        policy: AbstractQFunctionPolicy,
        criterion: Type[_Loss],
        *args: Any,
        **kwargs: Any,
    ) -> None: ...
