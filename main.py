import pygame
from src.config import WIDTH, HEIGHT, POP_SIZE, N_GENERATIONS, EPISODE_STEPS, INPUT_SIZE, HIDDEN_SIZE, OUTPUT_SIZE
from src.agent.prey import Prey
from src.agent.predator import Predator
from src.environment.environment import Environment
from src.brain.neuroevolution import Neuroevolution

pygame.init()
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("Predator-Prey Neuroevolution")
clock = pygame.time.Clock()

def make_predator():
    return Predator("Predator", brain_config=(INPUT_SIZE, HIDDEN_SIZE, OUTPUT_SIZE))

def reset(predator, prey):
    predator.position = (800, 360)
    predator.velocity = (1.0, 1.0)
    prey.position = (200, 360)
    prey.velocity = (1.0, 1.0)

def run_episode_headless(predator, prey, env):
    """No pygame calls — runs as fast as CPU/GPU allows."""
    reset(predator, prey)
    total_fitness = 0.0
    for _ in range(EPISODE_STEPS):
        total_fitness += env.step(predator, prey)
    return total_fitness

def run_episode_visual(predator, prey, env, screen, clock):
    """Best agent showcase."""
    reset(predator, prey)
    total_fitness = 0.0
    for _ in range(EPISODE_STEPS):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return total_fitness
        screen.fill("white")
        total_fitness += env.step(predator, prey)
        env.render(predator)
        env.render(prey)
        pygame.display.flip()
        clock.tick(120)
    return total_fitness

evo = Neuroevolution(POP_SIZE, mutation_rate=0.1, mutation_scale=0.1)
population = evo.init_population(make_predator)
env = Environment(screen=None)

for generation in range(N_GENERATIONS):
    prey = Prey("Prey")
    fitnesses = []

    for predator in population:
        fitness = run_episode_headless(predator, prey, env)
        fitnesses.append(fitness)

    best_idx = fitnesses.index(max(fitnesses))
    best_fitness = fitnesses[best_idx]
    print(f"Gen {generation:3d} | Best fitness: {best_fitness:.1f}")

    if generation % 10 == 0 or generation == N_GENERATIONS - 1:
        pygame.init()
        screen = pygame.display.set_mode((WIDTH, HEIGHT))
        pygame.display.set_caption(f"Gen {generation} — best agent")
        clock = pygame.time.Clock()
        env.screen = screen
        run_episode_visual(population[best_idx], Prey("Prey"), env, screen, clock)
        pygame.quit()
        env.screen = None  

    population = evo.next_generation(population, fitnesses, make_predator)