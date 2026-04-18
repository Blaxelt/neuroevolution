import pygame
from src.config import WIDTH, HEIGHT
from src.agent.agent import Agent
from src.rendering.environment import Environment

pygame.init()
screen = pygame.display.set_mode((WIDTH, HEIGHT))
clock = pygame.time.Clock()

entity = Agent("Thing")
env = Environment(screen)

running = True
while running:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False

    env.update(entity)
    env.render(entity)

    pygame.display.flip()
    clock.tick(60)

pygame.quit()