from .agent import Agent

class Prey(Agent):
    def __init__(self, name, position=(640, 360), velocity=(1.5, 1.5), color="blue"):
        super().__init__(name, position, velocity, color)