import pygame
from src.config import WIDTH, HEIGHT

class Environment:
    def __init__(self, screen):
        self.screen = screen

    def update(self, entity):
        radius = 20
        x, y = entity.position

        if x - radius <= 0 or x + radius >= WIDTH:
            entity.update_velocity((-entity.velocity[0], entity.velocity[1]))
        if y - radius <= 0 or y + radius >= HEIGHT:
            entity.update_velocity((entity.velocity[0], -entity.velocity[1]))

        entity.update_pos()

    def render(self, entity):
        self.screen.fill("white")
        x, y = entity.position
        pygame.draw.circle(self.screen, "blue", (int(x), int(y)), 20)