from abc import ABC, abstractmethod
from src.brain.agent_brain import AgentBrain

class Agent(ABC):
    def __init__(self, name, position=(640, 360), velocity=(1, 1), color="blue", brain=None):
        self.name = name
        self.position = position
        self.velocity = velocity
        self.color = color
        self.brain = brain if brain is not None else AgentBrain(input_size=6, hidden_size=12, output_size=2)

    def move(self):
        self.position = (self.position[0] + self.velocity[0], 
                         self.position[1] + self.velocity[1])
        
    def update_velocity(self, new_velocity):
        self.velocity = new_velocity
        
    # @abstractmethod
    # def compute_reward(self, other):
    #     pass