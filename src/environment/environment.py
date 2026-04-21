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
        
        # Wall distances
        dist_top = py / HEIGHT
        dist_bottom = (HEIGHT - py) / HEIGHT
        dist_left = px / WIDTH
        dist_right = (WIDTH - px) / WIDTH
        
        return [dx, dy, pvx, pvy, qvx, qvy, dist_top, dist_bottom, dist_left, dist_right]

    def step(self, predator, prey):
        px, py = predator.position
        qx, qy = prey.position
        dist_before = ((qx - px)**2 + (qy - py)**2) ** 0.5

        pred_state = self.get_state(predator, prey)
        pred_tensor = torch.tensor(pred_state, dtype=torch.float32)
        pred_accel = predator.brain.forward(pred_tensor)
        
        pvx, pvy = predator.velocity
        pvx = (pvx + pred_accel[0].item() * 1.5) * 0.75
        pvy = (pvy + pred_accel[1].item() * 1.5) * 0.75
        predator.update_velocity((pvx, pvy))

        prey_state = self.get_state(prey, predator)  
        prey_tensor = torch.tensor(prey_state, dtype=torch.float32)
        prey_accel = prey.brain.forward(prey_tensor)
        
        qvx, qvy = prey.velocity
        qvx = (qvx + prey_accel[0].item() * 1.5) * 0.85
        qvy = (qvy + prey_accel[1].item() * 1.5) * 0.85
        prey.update_velocity((qvx, qvy))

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

        # Apply negative rewards for dragging strictly against walls calculation
        radius = 20
        px, py = predator.position
        if px - radius <= 0 or px + radius >= WIDTH or py - radius <= 0 or py + radius >= HEIGHT:
            pred_reward -= 1
            
        qx, qy = prey.position
        if qx - radius <= 0 or qx + radius >= WIDTH or qy - radius <= 0 or qy + radius >= HEIGHT:
            prey_reward -= 1

        return pred_reward, prey_reward, caught

    def render(self, entity):
        pygame.draw.circle(self.screen, entity.color, (int(entity.position[0]), int(entity.position[1])), 20)

    def _update(self, entity):
        radius = 20
        x, y = entity.position
        
        vx, vy = entity.velocity
        if x - radius <= 0 or x + radius >= WIDTH:
            vx = -vx
        if y - radius <= 0 or y + radius >= HEIGHT:
            vy = -vy
        entity.update_velocity((vx, vy))
        
        entity.move()
        
        # Hard clamp positions
        new_x, new_y = entity.position
        new_x = max(radius, min(WIDTH - radius, new_x))
        new_y = max(radius, min(HEIGHT - radius, new_y))
        entity.position = (new_x, new_y)

    def _is_caught(self, predator, prey):
        px, py = predator.position
        qx, qy = prey.position
        dist_sq = (qx - px) ** 2 + (qy - py) ** 2
        return dist_sq <= CAPTURE_RADIUS ** 2
