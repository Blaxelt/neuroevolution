from .agent import Agent

class Predator(Agent):
    def __init__(self, name, position=(800, 360), velocity=(1, 1)):
        super().__init__(name, position, velocity, color="red")