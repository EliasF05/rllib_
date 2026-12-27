from typing import Any, Optional, Type

from torch.nn.modules.loss import _Loss

from rllib_.algorithms.bptt import BPTT
from rllib_.model import AbstractModel
from rllib_.policy import AbstractPolicy
from rllib_.value_function import AbstractQFunction

from .model_based_agent import ModelBasedAgent

class BPTTAgent(ModelBasedAgent):
    algorithm: BPTT
    def __init__(
        self,
        policy: AbstractPolicy,
        critic: AbstractQFunction,
        dynamical_model: AbstractModel,
        reward_model: AbstractModel,
        criterion: Type[_Loss],
        termination_model: Optional[AbstractModel] = ...,
        algorithm: Type[BPTT] = ...,
        num_model_steps: int = ...,
        num_model_samples: int = ...,
        *args: Any,
        **kwargs: Any,
    ) -> None: ...
