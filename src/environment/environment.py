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
        pred_state = self.get_state(predator, prey)
        pred_tensor = torch.tensor(pred_state, dtype=torch.float32)
        pred_velocity = predator.brain.forward(pred_tensor)
        predator.update_velocity((pred_velocity[0].item(), pred_velocity[1].item()))

        prey_state = self.get_state(prey, predator)  
        prey_tensor = torch.tensor(prey_state, dtype=torch.float32)
        prey_velocity = prey.brain.forward(prey_tensor)
        prey.update_velocity((prey_velocity[0].item(), prey_velocity[1].item()))

        self._update(predator)
        self._update(prey)

        return predator.compute_reward(prey), prey.compute_reward(predator)

    def render(self, entity):
        pygame.draw.circle(self.screen, entity.color, (int(entity.position[0]), int(entity.position[1])), 20)

    def _update(self, entity):
        radius = 20
        x, y = entity.position
        if x - radius <= 0 or x + radius >= WIDTH:
            entity.update_velocity((-entity.velocity[0], entity.velocity[1]))
        if y - radius <= 0 or y + radius >= HEIGHT:
            entity.update_velocity((entity.velocity[0], -entity.velocity[1]))
        entity.move()