# experiments/exp1_top_noise.py
import sys
import torch
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

from src.config import cfg
from src.noise_sim import WienerNoiseSimulator
from src.models.leader import FablessLeader
from src.models.middle import FoundryMiddle
from src.models.follower import OsatFollower
from src.models.smooth_kac import KacSmoother
from src.utils.recorder import ResultRecorder

def run_experiment():
    """
    Experiment 1: Convergence Analysis and Landscape Smoothing.
    Tracks the optimization trajectory of the Feynman-Kac Autograd framework
    as the thermodynamic temperature (tau) approaches the non-smooth limit.
    """
    print("[INFO] Starting Experiment 1: Convergence tracking under dynamic stochastic environments\n")
    
    recorder = ResultRecorder(experiment_name="exp1_convergence")
    
    simulator = WienerNoiseSimulator(seed=2026)
    leader = FablessLeader()
    middle = FoundryMiddle()
    follower = OsatFollower()
    
    Q = torch.tensor(500.0, requires_grad=True)
    optimizer = torch.optim.Adam([Q], lr=5.0)
    
    epochs = 200
    batch_size = 2000 
    
    for epoch in range(epochs):
        optimizer.zero_grad()
        # Linear annealing schedule for the thermodynamic temperature
        current_tau = max(0.1, 100.0 * (1.0 - epoch / epochs))
        
        # Sample Average Approximation (SAA) via Wiener processes
        demand = simulator.simulate_market_demand(batch_size)
        yield_m = simulator.simulate_foundry_yield(batch_size)
        yield_b = simulator.simulate_osat_yield(batch_size)
        
        Q_batch = Q.expand(batch_size)
        Cap_m_tensor = torch.tensor(cfg.Cap_m).expand(batch_size)
        
        # Forward pass through the smoothed hierarchical network
        A_optimal = KacSmoother.kac_min(Q_batch, Cap_m_tensor, current_tau)
        wafers_to_osat = A_optimal * yield_m
        _, final_output = follower.get_optimal_reaction(wafers_to_osat, yield_b)
        
        # Objective: Maximize expected profit (Minimize negative expected profit)
        loss = -(torch.mean(leader.P_chip * KacSmoother.kac_min(demand, final_output, current_tau) 
                 - leader.C_foundry * Q_batch 
                 - leader.C_penalty * KacSmoother.kac_relu(demand - final_output, current_tau)))
        
        # Automatic differentiation and gradient descent
        loss.backward()
        optimizer.step()
        with torch.no_grad(): Q.clamp_(min=0.0)
            
        # Log convergence state every 10 epochs
        if (epoch + 1) % 10 == 0 or epoch == 0:
            current_profit = -loss.item()
            recorder.add_row({
                "Epoch": epoch + 1,
                "Temperature_Tau": round(current_tau, 2),
                "Current_Q": round(Q.item(), 2),
                "Expected_Profit": round(current_profit, 0)
            })
            if (epoch + 1) % 20 == 0:
                print(f"Epoch {epoch+1:3d} | Tau: {current_tau:5.1f} | Q*: {Q.item():6.1f} | Expected Profit: {current_profit:,.0f}")

    print("\n[SUCCESS] Optimization completed.")
    recorder.save()

if __name__ == "__main__":
    run_experiment()