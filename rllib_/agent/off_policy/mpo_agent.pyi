from typing import Any, Optional, Type, Union

from torch.nn.modules.loss import _Loss

from rllib_.agent.off_policy.off_policy_agent import OffPolicyAgent
from rllib_.algorithms.mpo import MPO
from rllib_.policy import AbstractPolicy
from rllib_.util.parameter_decay import ParameterDecay
from rllib_.value_function import AbstractQFunction

class MPOAgent(OffPolicyAgent):

    algorithm: MPO
    def __init__(
        self,
        policy: AbstractPolicy,
        critic: AbstractQFunction,
        criterion: Type[_Loss] = ...,
        num_action_samples: int = ...,
        epsilon: Union[ParameterDecay, float] = ...,
        epsilon_mean: Union[ParameterDecay, float] = ...,
        epsilon_var: Optional[Union[ParameterDecay, float]] = ...,
        kl_regularization: bool = ...,
        *args: Any,
        **kwargs: Any,
    ) -> None: ...
