from abc import ABCMeta
from typing import Any, Union

from torch import Tensor

from rllib_.util.multi_objective_reduction import AbstractMultiObjectiveReduction
from rllib_.util.parameter_decay import ParameterDecay
from rllib_.value_function import AbstractQFunction

from ..abstract_policy import AbstractPolicy

class AbstractQFunctionPolicy(AbstractPolicy, metaclass=ABCMeta):
    q_function: AbstractQFunction
    param: ParameterDecay
    multi_objective_reduction: AbstractMultiObjectiveReduction
    def __init__(
        self,
        q_function: AbstractQFunction,
        param: Union[float, ParameterDecay],
        multi_objective_reduction: AbstractMultiObjectiveReduction = ...,
        *args: Any,
        **kwargs: Any,
    ) -> None: ...
    def forward(self, *args: Tensor, **kwargs: Any) -> Tensor: ...
