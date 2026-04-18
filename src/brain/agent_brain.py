import torch
import torch.nn as nn

class AgentBrain(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        
        self.network_stack = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, output_size),
            nn.Tanh() 
        )

    def forward(self, x):
        return self.network_stack(x)    