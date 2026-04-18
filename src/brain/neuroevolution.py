import torch
import numpy as np

class Neuroevolution:
    def __init__(self, pop_size, mutation_rate=0.1, mutation_scale=0.05):
        self.pop_size = pop_size
        self.mutation_rate = mutation_rate
        self.mutation_scale = mutation_scale

    def get_weights(self, brain):
        return torch.cat([p.data.flatten() for p in brain.parameters()])

    def set_weights(self, brain, weights):
        idx = 0
        for p in brain.parameters():
            size = p.numel()
            p.data = weights[idx:idx+size].reshape(p.shape)
            idx += size

    def init_population(self, agent_factory):
        """agent_factory is a callable that returns a fresh Agent"""
        population = [agent_factory() for _ in range(self.pop_size)]
        return population

    def select_parents(self, population, fitnesses, n_parents=10):
        ranked = sorted(zip(fitnesses, population), key=lambda x: x[0], reverse=True)
        return [agent for _, agent in ranked[:n_parents]]

    def crossover(self, parent_a, parent_b):
        wa = self.get_weights(parent_a.brain)
        wb = self.get_weights(parent_b.brain)
        mask = torch.rand(wa.shape) > 0.5
        child_weights = torch.where(mask, wa, wb)
        return child_weights

    def mutate(self, weights):
        mask = torch.rand(weights.shape) < self.mutation_rate
        noise = torch.randn(weights.shape) * self.mutation_scale
        return weights + mask.float() * noise

    def next_generation(self, population, fitnesses, agent_factory):
        parents = self.select_parents(population, fitnesses)
        new_population = []

        # elitism: keep best agent unchanged
        best = parents[0]
        new_population.append(best)

        # fill the rest with crossover + mutation
        while len(new_population) < self.pop_size:
            idx_a, idx_b = np.random.choice(len(parents), 2, replace=False)
            child = agent_factory()
            child_weights = self.crossover(parents[idx_a], parents[idx_b])
            child_weights = self.mutate(child_weights)
            self.set_weights(child.brain, child_weights)
            new_population.append(child)

        return new_population