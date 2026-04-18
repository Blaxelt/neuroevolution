import pygame
from src.config import WIDTH, HEIGHT
import torch

class Environment:
    def __init__(self, screen):
        self.screen = screen

    def get_state(self, predator, prey):
        px, py = predator.position
        qx, qy = prey.position
        dx = (qx - px) / WIDTH
        dy = (qy - py) / HEIGHT
        pvx, pvy = predator.velocity
        qvx, qvy = prey.velocity
        return [dx, dy, pvx, pvy, qvx, qvy]

    def step(self, predator, prey):
        state = self.get_state(predator, prey)
        tensor_state = torch.Tensor(state)
        new_velocity = predator.brain.forward(tensor_state)
        predator.update_velocity(new_velocity)
        self._update(predator)
        self._update(prey)

    def _update(self, entity):
        radius = 20
        x, y = entity.position
        if x - radius <= 0 or x + radius >= WIDTH:
            entity.update_velocity((-entity.velocity[0], entity.velocity[1]))
        if y - radius <= 0 or y + radius >= HEIGHT:
            entity.update_velocity((entity.velocity[0], -entity.velocity[1]))
        entity.move()

    def render(self, entity):
        x, y = entity.position
        pygame.draw.circle(self.screen, entity.color, (int(x), int(y)), 20)