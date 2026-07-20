# experiments/plot_landscape.py
import sys
import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

from src.config import cfg
from src.noise_sim import WienerNoiseSimulator
from src.models.leader import FablessLeader
from src.models.middle import FoundryMiddle
from src.models.follower import OsatFollower
from src.models.smooth_kac import KacSmoother

def plot_profit_landscape():
    """
    Visualizes the true non-smooth objective landscape alongside the
    Feynman-Kac smoothed manifold to illustrate singularity resolution.
    """
    print("[INFO] Plotting the true vs. Feynman-Kac smoothed profit landscape...")
    
    simulator = WienerNoiseSimulator(seed=2026)
    leader = FablessLeader()
    follower = OsatFollower()
    
    batch_size = 5000  
    Q_values = torch.linspace(500, 1500, 100) 
    
    true_profits = []
    smoothed_profits = []
    
    # Constant temperature for visualization purposes
    tau = 60.0 
    
    demand = simulator.simulate_market_demand(batch_size)
    yield_m = simulator.simulate_foundry_yield(batch_size)
    yield_b = simulator.simulate_osat_yield(batch_size)
    Cap_m_tensor = torch.tensor(cfg.Cap_m).expand(batch_size)

    for q_val in Q_values:
        Q_batch = torch.tensor(q_val).expand(batch_size)
        
        # 1. Non-differentiable Exact Profit
        A_true = torch.min(Q_batch, Cap_m_tensor)
        wafers_to_osat_true = A_true * yield_m
        _, final_out_true = follower.get_optimal_reaction(wafers_to_osat_true, yield_b)
        
        mfg_cost = leader.C_foundry * Q_batch
        sales_true = torch.min(demand, final_out_true)
        shortage_true = torch.nn.functional.relu(demand - final_out_true)
        
        profit_true = (leader.P_chip * sales_true) - mfg_cost - (leader.C_penalty * shortage_true)
        true_profits.append(torch.mean(profit_true).item())
        
        # 2. Feynman-Kac Smoothed Profit
        A_smooth = KacSmoother.kac_min(Q_batch, Cap_m_tensor, tau)
        wafers_to_osat_smooth = A_smooth * yield_m
        _, final_out_smooth = follower.get_optimal_reaction(wafers_to_osat_smooth, yield_b)
        
        sales_smooth = KacSmoother.kac_min(demand, final_out_smooth, tau)
        shortage_smooth = KacSmoother.kac_relu(demand - final_out_smooth, tau)
        
        profit_smooth = (leader.P_chip * sales_smooth) - mfg_cost - (leader.C_penalty * shortage_smooth)
        smoothed_profits.append(torch.mean(profit_smooth).item())

    # --- Plotting Configuration ---
    plt.figure(figsize=(10, 6))
    plt.plot(Q_values.numpy(), true_profits, label='True Expected Profit (Non-differentiable)', 
             color='red', linewidth=2, linestyle='--')
    plt.plot(Q_values.numpy(), smoothed_profits, label=f'Kac Smoothed Profit (tau={tau})', 
             color='blue', linewidth=2.5)
    
    best_Q_idx = np.argmax(true_profits)
    best_Q = Q_values[best_Q_idx].item()
    plt.axvline(x=best_Q, color='gray', linestyle=':', label=f'Optimal Q* \u2248 {best_Q:.1f}')
    
    plt.title('Profit Landscape: True vs. Feynman-Kac Smoothed Objective', fontsize=14)
    plt.xlabel('Wafer Starts Q (Decision Variable)', fontsize=12)
    plt.ylabel('Expected Profit', fontsize=12)
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    save_path = Path(__file__).parent.parent / 'results' / 'profit_landscape.png'
    plt.savefig(save_path, dpi=300)
    print(f"[SUCCESS] Plot saved to: {save_path}")
    plt.show()

if __name__ == "__main__":
    plot_profit_landscape()