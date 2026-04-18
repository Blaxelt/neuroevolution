import pygame
from src.config import WIDTH, HEIGHT, CAPTURE_RADIUS, CAPTURE_BONUS
import torch

class Environment:
    def __init__(self, screen):
        self.screen = screen

    def get_state(self, predator, prey):
        px, py = predator.position
        qx, qy = prey.position
        dx = (qx - px) / WIDTH
        dy = (qy - py) / HEIGHT
        pvx, pvy = predator.velocity[0] / 3, predator.velocity[1] / 3
        qvx, qvy = prey.velocity[0] / 3, prey.velocity[1] / 3
        return [dx, dy, pvx, pvy, qvx, qvy]

    def step(self, predator, prey):
        px, py = predator.position
        qx, qy = prey.position
        dist_before = ((qx - px)**2 + (qy - py)**2) ** 0.5

        pred_state = self.get_state(predator, prey)
        pred_tensor = torch.tensor(pred_state, dtype=torch.float32)
        pred_velocity = predator.brain.forward(pred_tensor)
        predator.update_velocity((pred_velocity[0].item() * 3, pred_velocity[1].item() * 3))

        # prey_state = self.get_state(prey, predator)  
        # prey_tensor = torch.tensor(prey_state, dtype=torch.float32)
        # prey_velocity = prey.brain.forward(prey_tensor)
        # prey.update_velocity((prey_velocity[0].item(), prey_velocity[1].item()))
        prey.update_velocity((0, 0))
        self._update(predator)
        self._update(prey)

        px, py = predator.position
        qx, qy = prey.position
        dist_after = ((qx - px)**2 + (qy - py)**2) ** 0.5

        delta = dist_before - dist_after

        pred_reward = delta 
        prey_reward = -delta
        caught = self._is_caught(predator, prey)

        if caught:
            pred_reward += CAPTURE_BONUS
            prey_reward -= CAPTURE_BONUS
        else:
            pred_reward -= 0.05
            prey_reward += 0.05

        return pred_reward, prey_reward, caught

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

    def _is_caught(self, predator, prey):
        px, py = predator.position
        qx, qy = prey.position
        dist_sq = (qx - px) ** 2 + (qy - py) ** 2
        return dist_sq <= CAPTURE_RADIUS ** 2
