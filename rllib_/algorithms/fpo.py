"""Proximal Policy Optimization algorithm."""

import torch
import torch.distributions

from rllib_.dataset.datatypes import Loss
from rllib_.util.neural_networks.utilities import resume_learning
from rllib_.util.parameter_decay import Constant, ParameterDecay

from .trpo import TRPO


class FPO(TRPO):
    """Free Policy Optimization algorithm.

    Parameters
    ----------
    policy : AbstractPolicy
    value_function : AbstractValueFunction
    criterion: Type[_Loss], optional.
        Criterion for value function.
    epsilon: float, optional (default=0.2)
        The clipping parameter.
    monte_carlo_target: bool, optional. (default=False).
        Whether to calculate the value targets using MC estimation or adv + value.
    clamp_value: bool, optional. (default=False).
        Whether to clamp the value estimate before computing the value loss.
    gamma: float, optional. (default=1).
        Discount factor.

    References
    ----------
    Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017).
    Proximal policy optimization algorithms. ArXiv.

    Engstrom, L., et al. (2020).
    Implementation Matters in Deep Policy Gradients: A Case Study on PPO and TRPO. ICLR.
    """

    def __init__(self, epsilon=0.2, clamp_value=False, *args, **kwargs):
        super().__init__(
            epsilon_mean=0, epsilon_var=0, kl_regularization=True, *args, **kwargs
        )

        if not isinstance(epsilon, ParameterDecay):
            epsilon = Constant(epsilon)
        self.epsilon = epsilon

        self.clamp_value = clamp_value

    def reset(self):
        """Reset the optimization (kl divergence) for the next epoch."""
        super().reset()
        # Resume learning after early stopping.
        resume_learning(self.policy)

    def actor_loss(self, trajectory):
        """Get actor loss."""
        state, action, reward, next_state, done, *r = trajectory
        _, ratio = self.get_log_p_and_ope_weight(state, action)
        print(state.shape, action.shape, reward.shape, next_state.shape)
        with torch.no_grad():
            adv = self.returns(trajectory)
            if self.standardize_returns:
                adv = (adv - adv.mean()) / (adv.std() + self.eps)
        print(adv.shape)
        # Compute surrogate loss.
        adv = self.multi_objective_reduction(adv)
        print(adv.shape)
        weighted_advantage = ratio * adv
        clipped_advantage = ratio.clamp(1 - self.epsilon(), 1 + self.epsilon()) * adv
        surrogate_loss = -torch.min(weighted_advantage, clipped_advantage)
        # Instead of using the Trust-region, TRPO takes the minimum in line 80.

        return Loss(policy_loss=surrogate_loss).reduce(self.criterion.reduction)

    def get_value_prediction(self, observation):
        """Clamp predicted value."""
        value_prediction = super().get_value_prediction(observation)
        if self.clamp_value:
            old_value_pred = self.critic_target(observation.state).detach()
            value_prediction = torch.max(
                torch.min(value_prediction, old_value_pred + self.epsilon()),
                old_value_pred - self.epsilon(),
            )
        return value_prediction
