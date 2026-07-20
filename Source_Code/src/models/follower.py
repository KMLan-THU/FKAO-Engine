# src/models/follower.py
import torch
from src.config import cfg

class OsatFollower:
    def __init__(self):
        self.C_osat = cfg.C_osat
        self.C_test = cfg.C_test
        self.T_min = cfg.T_min
        self.T_max = cfg.T_max

    def get_optimal_reaction(self, input_wafers: torch.Tensor, osat_yield_noise: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Calculates the optimal reaction of the OSAT facility.
        The follower balances testing costs against yield requirements to maximize profit.
        (Simplified assumption: Without strict contract penalties, they default to T_min 
        to minimize variable costs, subject to stochastic noise).
        """
        batch_size = input_wafers.shape[0]
        
        # In practice, testing time T* is a bounded/discontinuous decision.
        # Modeled here as a boundary decision subject to physical noise.
        optimal_T = torch.full((batch_size,), self.T_min, dtype=torch.float32) 
        
        # Final output = Input volume * OSAT yield (perturbed by noise)
        final_output = input_wafers * osat_yield_noise
        
        return optimal_T, final_output