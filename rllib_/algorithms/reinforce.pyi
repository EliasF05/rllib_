from typing import Any

from rllib_.algorithms.policy_evaluation.gae import GAE
from rllib_.value_function import AbstractValueFunction

from .abstract_algorithm import AbstractAlgorithm

class REINFORCE(AbstractAlgorithm):
    gae: GAE
    def __init__(
        self, baseline: AbstractValueFunction, *args: Any, **kwargs: Any,
    ) -> None: ...
