# src/config.py
from dataclasses import dataclass

@dataclass
class GameConfig:
    """
    Global parameter configuration for the tri-level semiconductor Stackelberg game 
    (Fabless Leader -> Foundry Sub-leader -> OSAT Follower).
    Parameters are calibrated based on 2024-2025 financial reports and gross margins 
    of industry benchmarks (e.g., NVIDIA, TSMC, ASE).
    """
    
    # ==========================================
    # Level 1 (Leader): Fabless Designer
    # ==========================================
    P_chip: float = 10000.0      # Base selling price per terminal chip
    C_penalty: float = 15000.0   # Shortage penalty cost (opportunity cost of lost market share)
    
    # Market Demand Noise Parameters (Lognormal Distribution)
    demand_mu: float = 1000.0    # Expected baseline market demand
    demand_sigma: float = 0.2    # Demand volatility coefficient

    # ==========================================
    # Level 2 (Sub-leader): Pure-play Foundry
    # ==========================================
    C_foundry: float = 2500.0    # Manufacturing fee charged to the Leader
    C_fix: float = 1000.0        # Fixed depreciation cost (reflecting high capital expenditure)
    
    # Capacity and Yield Noise Parameters (Wiener Process)
    Cap_m: float = 1200.0        # Maximum installed physical capacity of the foundry
    Y_m_base: float = 0.85       # Baseline manufacturing yield (85%)
    Y_m_volatility: float = 0.05 # Yield volatility driven by Brownian motion (sigma_m)

    # ==========================================
    # Level 3 (Follower): OSAT Facility
    # ==========================================
    C_osat: float = 400.0        # Packaging and testing fee charged to the Foundry
    C_test: float = 330.0        # Variable testing cost
    
    # Testing Time and Yield Boundaries
    T_min: float = 1.0           # Minimum testing time unit
    T_max: float = 5.0           # Maximum testing time unit
    Y_b_volatility: float = 0.02 # Yield/Lead-time noise at the packaging stage (sigma_b)

    def print_margin_check(self):
        """
        Outputs the profit margin structure for validation in the manuscript.
        """
        top_margin = (self.P_chip - self.C_foundry) / self.P_chip
        mid_margin = (self.C_foundry - self.C_osat - self.C_fix) / self.C_foundry
        bot_margin = (self.C_osat - self.C_test) / self.C_osat
        
        print("-" * 50)
        print("[INFO] Industry Profit Margin Calibration Check")
        print("-" * 50)
        print(f"Top    (Fabless) Expected Margin: {top_margin:.1%}")
        print(f"Middle (Foundry) Expected Margin: {mid_margin:.1%}")
        print(f"Bottom (OSAT)    Expected Margin: {bot_margin:.1%}")
        print("-" * 50)

# Instantiate a globally accessible configuration object
cfg = GameConfig()