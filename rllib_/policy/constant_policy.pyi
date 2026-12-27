from torch import Tensor

from rllib_.policy import AbstractPolicy

class ConstantPolicy(AbstractPolicy):
    mean: Tensor
    std: Tensor
    logits: Tensor
