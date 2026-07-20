# src/models/leader.py
import torch
from src.config import cfg

class FablessLeader:
    def __init__(self):
        # Load leader-specific economic parameters
        self.P_chip = cfg.P_chip
        self.C_foundry = cfg.C_foundry
        self.C_penalty = cfg.C_penalty

    def calculate_expected_profit(self, Q_order: torch.Tensor, final_output: torch.Tensor, market_demand: torch.Tensor) -> torch.Tensor:
        """
        Calculates the expected profit for the Fabless leader.
        
        :param Q_order: Decision variable (initial wafer start quantity).
        :param final_output: Realized functional chips after multi-stage yield noise.
        :param market_demand: Terminal market demand subject to volatility.
        """
        # 1. Sunk Cost: Manufacturing fee paid to the foundry based on the initial order
        manufacturing_cost = self.C_foundry * Q_order
        
        # 2. Realized Revenue: Truncated by the minimum of market demand and actual output
        actual_sales = torch.min(market_demand, final_output)
        revenue = self.P_chip * actual_sales
        
        # 3. Shortage Penalty: Triggered when demand exceeds final output
        # torch.nn.functional.relu(x) is mathematically equivalent to max(0, x)
        shortage = torch.nn.functional.relu(market_demand - final_output)
        penalty_cost = self.C_penalty * shortage
        
        # 4. Net profit under a single stochastic realization
        profit = revenue - manufacturing_cost - penalty_cost
        
        # Expected profit computed over the Sample Average Approximation (SAA) batch
        expected_profit = torch.mean(profit)
        
        return expected_profit