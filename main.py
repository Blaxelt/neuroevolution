import pygame
from src.config import WIDTH, HEIGHT
from src.agent.prey import Prey
from src.agent.predator import Predator
from src.environment.environment import Environment

pygame.init()
pygame.display.set_caption("Predator-Prey Simulation")
screen = pygame.display.set_mode((WIDTH, HEIGHT))
clock = pygame.time.Clock()

prey = Prey("Prey")
predator = Predator("Predator")

env = Environment(screen)

running = True
while running:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False
            
    screen.fill("white")

    env.update(prey)
    env.update(predator)

    env.render(prey)
    env.render(predator)

    pygame.display.flip()
    clock.tick(60)

pygame.quit()