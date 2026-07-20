# src/models/middle.py
import torch
from src.config import cfg

class FoundryMiddle:
    def __init__(self):
        self.C_foundry = cfg.C_foundry
        self.C_fix = cfg.C_fix
        self.Cap_m = cfg.Cap_m

    def get_optimal_reaction(self, Q_order: torch.Tensor, foundry_yield_noise: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Calculates the optimal reaction of the Foundry sub-leader.
        The Foundry attempts to fulfill the Fabless order Q_order, but is strictly 
        bounded by the physical capacity limit Cap_m.
        """
        # Mathematical singularity point: A* = min(Q, Cap_m)
        # Note: Using standard torch.min causes gradient discontinuity during backpropagation.
        # This raw function is used for baseline evaluation, not for the smoothed optimization.
        A_optimal = torch.min(Q_order, torch.tensor(self.Cap_m))
        
        # Semi-finished output transferred to OSAT = Admitted capacity * physical yield noise
        output_to_osat = A_optimal * foundry_yield_noise
        
        return A_optimal, output_to_osat