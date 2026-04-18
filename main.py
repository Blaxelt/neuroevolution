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

def make_prey():
    return Prey("Prey", brain_config=(INPUT_SIZE, HIDDEN_SIZE, OUTPUT_SIZE))

def reset(predator, prey):
    predator.position = (800, 360)
    predator.velocity = (1.0, 1.0)
    prey.position = (200, 360)
    prey.velocity = (1.0, 1.0)

def run_episode_headless(predator, prey, env):
    """No pygame calls — runs as fast as CPU/GPU allows."""
    reset(predator, prey)
    pred_fitness = 0.0
    prey_fitness = 0.0
    for _ in range(EPISODE_STEPS):
        pred_reward, prey_reward = env.step(predator, prey)
        pred_fitness += pred_reward
        prey_fitness += prey_reward
    return pred_fitness, prey_fitness

def run_episode_visual(predator, prey, env, screen, clock):
    """Best agent showcase."""
    reset(predator, prey)
    pred_fitness = 0.0
    prey_fitness = 0.0
    for _ in range(EPISODE_STEPS):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return pred_fitness, prey_fitness
        screen.fill("white")
        pred_reward, prey_reward = env.step(predator, prey)
        pred_fitness += pred_reward
        prey_fitness += prey_reward
        env.render(predator)
        env.render(prey)
        pygame.display.flip()
        clock.tick(120)
    return pred_fitness, prey_fitness

evo_predator = Neuroevolution(POP_SIZE, mutation_rate=0.1, mutation_scale=0.3)
pred_population = evo_predator.init_population(make_predator)

evo_prey = Neuroevolution(POP_SIZE, mutation_rate=0.1, mutation_scale=0.3)
prey_population = evo_prey.init_population(make_prey)

env = Environment(screen=None)

for generation in range(N_GENERATIONS):
    pred_fitnesses = []
    prey_fitnesses = []

    for predator, prey in zip(pred_population, prey_population):
        pred_fitness, prey_fitness = run_episode_headless(predator, prey, env)
        pred_fitnesses.append(pred_fitness)
        prey_fitnesses.append(prey_fitness)

    best_pred_idx = pred_fitnesses.index(max(pred_fitnesses))
    best_prey_idx = prey_fitnesses.index(max(prey_fitnesses))
    print(f"Gen {generation:3d} | Best predator: {pred_fitnesses[best_pred_idx]:.1f} | Best prey: {prey_fitnesses[best_prey_idx]:.1f}")

    if generation % 10 == 0 or generation == N_GENERATIONS - 1:
        pygame.init()
        screen = pygame.display.set_mode((WIDTH, HEIGHT))
        pygame.display.set_caption(f"Gen {generation} — best agent")
        clock = pygame.time.Clock()
        env.screen = screen
        run_episode_visual(pred_population[best_pred_idx], prey_population[best_prey_idx], env, screen, clock)
        pygame.quit()
        env.screen = None  

    pred_population = evo_predator.next_generation(pred_population, pred_fitnesses, make_predator)
    prey_population = evo_prey.next_generation(prey_population, prey_fitnesses, make_prey)