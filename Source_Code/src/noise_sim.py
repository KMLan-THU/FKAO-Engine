# src/noise_sim.py
import torch
import numpy as np
from src.config import cfg

class WienerNoiseSimulator:
    def __init__(self, seed: int = 42):
        """
        Initializes the stochastic noise simulator.
        Fixing the random seed is critical for academic research to ensure 
        the reproducibility of the numerical simulations.
        """
        torch.manual_seed(seed)
        np.random.seed(seed)
        
    def simulate_market_demand(self, num_samples: int = 1000) -> torch.Tensor:
        """
        [Experiment 1] Simulates the terminal market demand faced by the Fabless leader.
        Utilizes a Lognormal distribution to ensure strictly positive demand with 
        long-tail volatility characteristics.
        """
        mu = cfg.demand_mu
        sigma = cfg.demand_sigma
        
        # Parameter transformation for the Lognormal distribution
        normal_std = np.sqrt(np.log(1 + (sigma)**2))
        normal_mean = np.log(mu) - (normal_std**2 / 2)
        
        # rsample() utilizes the re-parameterization trick, allowing gradients 
        # to backpropagate through the stochastic nodes.
        m = torch.distributions.LogNormal(normal_mean, normal_std)
        demand_samples = m.rsample((num_samples,))
        return demand_samples

    def simulate_foundry_yield(self, num_samples: int = 1000) -> torch.Tensor:
        """
        [Experiment 2] Simulates the physical yield drift at the Foundry stage 
        driven by a Wiener process.
        """
        base_yield = cfg.Y_m_base
        volatility = cfg.Y_m_volatility
        
        # Generate Brownian motion perturbations (dW)
        noise = torch.randn(num_samples) * volatility
        yield_samples = base_yield + noise
        
        # Physical constraints: Yield must be bounded within [0.60, 0.99]
        yield_samples = torch.clamp(yield_samples, min=0.60, max=0.99)
        return yield_samples
        
    def simulate_osat_yield(self, num_samples: int = 1000) -> torch.Tensor:
        """
        [Experiment 3] Simulates the yield and lead-time noise at the OSAT stage.
        """
        volatility = cfg.Y_b_volatility
        
        # Baseline OSAT yield is typically high (0.98), subject to equipment noise
        noise = torch.randn(num_samples) * volatility
        osat_yield_samples = 0.98 + noise
        
        # Physical constraints: Yield must be bounded within [0.90, 0.999]
        osat_yield_samples = torch.clamp(osat_yield_samples, min=0.90, max=0.999)
        return osat_yield_samples