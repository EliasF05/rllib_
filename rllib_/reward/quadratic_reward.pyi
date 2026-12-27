from typing import Any, Optional

from torch import Tensor

from rllib_.dataset.datatypes import TupleDistribution
from rllib_.model import AbstractModel

class QuadraticReward(AbstractModel):
    q: Tensor
    r: Tensor
    def __init__(self, q: Tensor, r: Tensor, goal: Optional[Tensor] = ...) -> None: ...
    def forward(self, *args: Tensor, **kwargs: Any) -> TupleDistribution: ...
