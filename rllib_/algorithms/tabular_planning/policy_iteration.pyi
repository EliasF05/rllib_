from typing import Optional, Tuple

from rllib_.environment import MDP
from rllib_.policy import TabularPolicy
from rllib_.value_function import TabularValueFunction

def policy_iteration(
    model: MDP,
    gamma: float,
    eps: float = ...,
    max_iter: int = ...,
    value_function: Optional[TabularValueFunction] = ...,
) -> Tuple[TabularPolicy, TabularValueFunction]: ...
