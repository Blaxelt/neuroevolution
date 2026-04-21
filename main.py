import os
import warnings

os.environ['PYGAME_HIDE_SUPPORT_PROMPT'] = "1"
warnings.filterwarnings("ignore", category=UserWarning, message="pkg_resources is deprecated as an API")

import pygame
import random
import multiprocessing as mp
import torch
import time

from src.config import (
    WIDTH,
    HEIGHT,
    POP_SIZE,
    N_GENERATIONS,
    EPISODE_STEPS,
    MATCHUPS_PER_GENERATION,
    INPUT_SIZE,
    HIDDEN_SIZE,
    OUTPUT_SIZE,
    CAPTURE_BONUS,
)
from src.agent.prey import Prey
from src.agent.predator import Predator
from src.environment.environment import Environment
from src.brain.neuroevolution import Neuroevolution

def make_predator():
    return Predator("Predator", brain_config=(INPUT_SIZE, HIDDEN_SIZE, OUTPUT_SIZE))

def make_prey():
    return Prey("Prey", brain_config=(INPUT_SIZE, HIDDEN_SIZE, OUTPUT_SIZE))

def reset(predator, prey):
    predator.position = (random.uniform(20, WIDTH - 20), random.uniform(20, HEIGHT - 20))
    prey.position = (random.uniform(20, WIDTH - 20), random.uniform(20, HEIGHT - 20))
    predator.velocity = (1, 1)
    prey.velocity = (1, 1)

def run_episode_headless(predator, prey, env):
    """No pygame calls — runs as fast as CPU/GPU allows."""
    reset(predator, prey)
    pred_fitness = 0.0
    prey_fitness = 0.0
    done = False
    for _ in range(EPISODE_STEPS):
        pred_reward, prey_reward, done = env.step(predator, prey)
        pred_fitness += pred_reward
        prey_fitness += prey_reward
        if done:
            break
    if not done:
        pred_fitness -= CAPTURE_BONUS
        prey_fitness += CAPTURE_BONUS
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
        pred_reward, prey_reward, done = env.step(predator, prey)
        pred_fitness += pred_reward
        prey_fitness += prey_reward
        env.render(predator)
        env.render(prey)
        pygame.display.flip()
        clock.tick(60)
        if done:
            break
    return pred_fitness, prey_fitness

def evaluate_matchup(args):
    # Set to 1 thread to avoid contention in multiprocessing
    torch.set_num_threads(1)
    pred_idx, prey_idx, predator, prey = args
    env = Environment(screen=None)
    with torch.no_grad(): # Disable gradient calculation for faster inference
        pred_fitness, prey_fitness = run_episode_headless(predator, prey, env)
    return pred_idx, prey_idx, pred_fitness, prey_fitness

def main():
    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("Predator-Prey Neuroevolution")
    clock = pygame.time.Clock()

    evo_predator = Neuroevolution(POP_SIZE, mutation_rate=0.1, mutation_scale=0.1)
    pred_population = evo_predator.init_population(make_predator)

    evo_prey = Neuroevolution(POP_SIZE, mutation_rate=0.1, mutation_scale=0.1)
    prey_population = evo_prey.init_population(make_prey)

    env = Environment(screen=None)
    
    # Create the pool
    processes = max(1, mp.cpu_count() - 1)
    print(f"Starting multiprocessing pool with {processes} workers.")
    
    mp.set_start_method('spawn', force=True)
    pool = mp.Pool(processes)

    for generation in range(N_GENERATIONS):
        t0 = time.time()
        pred_fitnesses = [0.0 for _ in range(POP_SIZE)]
        prey_fitnesses = [0.0 for _ in range(POP_SIZE)]

        tasks = []
        for _ in range(MATCHUPS_PER_GENERATION):
            prey_indices = list(range(POP_SIZE))
            random.shuffle(prey_indices)
            for pred_idx, prey_idx in enumerate(prey_indices):
                tasks.append((pred_idx, prey_idx, pred_population[pred_idx], prey_population[prey_idx]))

        # Map all matchups for the entire generation to workers at once
        results = pool.map(evaluate_matchup, tasks)
        
        for pred_idx, prey_idx, pred_fitness, prey_fitness in results:
            pred_fitnesses[pred_idx] += pred_fitness
            prey_fitnesses[prey_idx] += prey_fitness

        pred_fitnesses = [fitness / MATCHUPS_PER_GENERATION for fitness in pred_fitnesses]
        prey_fitnesses = [fitness / MATCHUPS_PER_GENERATION for fitness in prey_fitnesses]

        best_pred_idx = pred_fitnesses.index(max(pred_fitnesses))
        best_prey_idx = prey_fitnesses.index(max(prey_fitnesses))
        avg_pred = sum(pred_fitnesses) / len(pred_fitnesses)
        avg_prey = sum(prey_fitnesses) / len(prey_fitnesses)
        t1 = time.time()
        print(f"Gen {generation:3d} | Time: {t1-t0:.2f}s | Predator (Best: {pred_fitnesses[best_pred_idx]:.1f}, Avg: {avg_pred:.1f}) | Prey (Best: {prey_fitnesses[best_prey_idx]:.1f}, Avg: {avg_prey:.1f})")

        if generation % 50 == 0 or generation == N_GENERATIONS - 1:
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

    pool.close()
    pool.join()

if __name__ == "__main__":
    main()
