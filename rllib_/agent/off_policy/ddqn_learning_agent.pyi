from rllib_.agent import QLearningAgent
from rllib_.algorithms.ddqn import DDQN

class DDQNAgent(QLearningAgent):
    algorithm: DDQN
