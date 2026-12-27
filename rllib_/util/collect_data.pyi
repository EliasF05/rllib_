"""Utilities to collect data."""
from typing import List, Union

from torch.distributions import Distribution

from rllib_.dataset.datatypes import Observation
from rllib_.environment import AbstractEnvironment
from rllib_.model import AbstractModel
from rllib_.policy import AbstractPolicy

def collect_environment_transitions(
    state_dist: Distribution,
    policy: Union[Distribution, AbstractPolicy],
    environment: AbstractEnvironment,
    num_transitions: int,
) -> List[Observation]: ...
def collect_model_transitions(
    state_dist: Distribution,
    policy: Union[Distribution, AbstractPolicy],
    dynamical_model: AbstractModel,
    reward_model: AbstractModel,
    num_transitions: int,
) -> List[Observation]: ...
