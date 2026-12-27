from typing import Any, Union

from rllib_.agent import QLearningAgent
from rllib_.algorithms.soft_q_learning import SoftQLearning
from rllib_.policy import SoftMax
from rllib_.util.parameter_decay import ParameterDecay
from rllib_.value_function import AbstractQFunction

class SoftQLearningAgent(QLearningAgent):
    algorithm: SoftQLearning
    policy: SoftMax
    def __init__(
        self,
        critic: AbstractQFunction,
        temperature: Union[float, ParameterDecay] = 0.2,
        *args: Any,
        **kwargs: Any,
    ) -> None: ...
