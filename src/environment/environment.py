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
        tensor_state = torch.tensor(state, dtype=torch.float32)
        new_velocity = predator.brain.forward(tensor_state)
        vx, vy = new_velocity[0].item(), new_velocity[1].item()
        predator.update_velocity((vx, vy))
        self._update(predator)
        self._update(prey)
        return self._compute_reward(predator, prey)

    def render(self, entity):
        pygame.draw.circle(self.screen, entity.color, (int(entity.position[0]), int(entity.position[1])), 20)

    def _compute_reward(self, predator, prey):
        px, py = predator.position
        qx, qy = prey.position
        dist = ((qx - px)**2 + (qy - py)**2) ** 0.5
        return -dist

    def _update(self, entity):
        radius = 20
        x, y = entity.position
        if x - radius <= 0 or x + radius >= WIDTH:
            entity.update_velocity((-entity.velocity[0], entity.velocity[1]))
        if y - radius <= 0 or y + radius >= HEIGHT:
            entity.update_velocity((entity.velocity[0], -entity.velocity[1]))
        entity.move()