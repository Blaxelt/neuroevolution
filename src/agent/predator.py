from .agent import Agent
from src.brain.agent_brain import AgentBrain

class Predator(Agent):
    def __init__(self, name, position=(800, 360), velocity=(1, 1), brain_config=(6, 16, 2)):
        input_size, hidden_size, output_size = brain_config
        brain = AgentBrain(input_size, hidden_size, output_size)
        super().__init__(name, position, velocity, color="red", brain=brain)
    
    # def compute_reward(self, prey):
    #     px, py = self.position
    #     qx, qy = prey.position
    #     dist = ((qx - px)**2 + (qy - py)**2) ** 0.5
    #     return -dist