from .agent import Agent
from src.brain.agent_brain import AgentBrain

class Prey(Agent):
    def __init__(self, name, position=(640, 360), velocity=(1.5, 1.5), brain_config=(6, 16, 2)):
        input_size, hidden_size, output_size = brain_config
        brain = AgentBrain(input_size, hidden_size, output_size)
        super().__init__(name, position, velocity, color="blue", brain=brain)

    # def compute_reward(self, predator):
    #     px, py = self.position
    #     qx, qy = predator.position
    #     dist = ((qx - px)**2 + (qy - py)**2) ** 0.5
    #     return dist