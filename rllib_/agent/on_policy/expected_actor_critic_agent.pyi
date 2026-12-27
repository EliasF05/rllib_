from rllib_.algorithms.eac import ExpectedActorCritic

from .actor_critic_agent import ActorCriticAgent

class ExpectedActorCriticAgent(ActorCriticAgent):
    algorithm: ExpectedActorCritic
