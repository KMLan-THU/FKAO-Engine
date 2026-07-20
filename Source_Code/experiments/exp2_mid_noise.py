# experiments/exp2_mid_noise.py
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

def run_sensitivity_analysis():
    """
    Experiment 2: Sub-leader (Foundry) Yield Sensitivity Analysis.
    Evaluates the optimal response of the Fabless leader under varying levels
    of yield volatility (sigma_m) at the foundry stage.
    """
    print("[INFO] Starting Experiment 2: Foundry yield volatility sensitivity analysis\n")
    
    recorder = ResultRecorder(experiment_name="exp2_mid_sensitivity")
    
    scenarios = {
        "Mature_Process": 0.01,
        "Current_Process": 0.05,
        "Advanced_RampUp": 0.15 
    }
    
    leader = FablessLeader()
    middle = FoundryMiddle()
    follower = OsatFollower()
    
    epochs = 200
    batch_size = 2000
    
    for scenario_name, volatility in scenarios.items():
        cfg.Y_m_volatility = volatility
        simulator = WienerNoiseSimulator(seed=2026)
        
        Q = torch.tensor(800.0, requires_grad=True)
        optimizer = torch.optim.Adam([Q], lr=5.0)
        
        for epoch in range(epochs):
            optimizer.zero_grad()
            current_tau = max(0.1, 100.0 * (1.0 - epoch / epochs))
            
            demand = simulator.simulate_market_demand(batch_size)
            yield_m = simulator.simulate_foundry_yield(batch_size)
            yield_b = simulator.simulate_osat_yield(batch_size)
            Q_batch = Q.expand(batch_size)
            Cap_m_tensor = torch.tensor(cfg.Cap_m).expand(batch_size)
            
            A_optimal = KacSmoother.kac_min(Q_batch, Cap_m_tensor, current_tau)
            wafers_to_osat = A_optimal * yield_m
            _, final_output = follower.get_optimal_reaction(wafers_to_osat, yield_b)
            
            loss = -(torch.mean(leader.P_chip * KacSmoother.kac_min(demand, final_output, current_tau) 
                     - leader.C_foundry * Q_batch 
                     - leader.C_penalty * KacSmoother.kac_relu(demand - final_output, current_tau)))
            loss.backward()
            optimizer.step()
            with torch.no_grad(): Q.clamp_(min=0.0)
                
        final_profit = -loss.item()
        recorder.add_row({
            "Scenario": scenario_name,
            "Yield_Sigma": volatility,
            "Optimal_Q": round(Q.item(), 2),
            "Expected_Profit": round(final_profit, 0),
            "P_chip": cfg.P_chip,
            "C_foundry": cfg.C_foundry,
            "Cap_m": cfg.Cap_m
        })
        print(f"[SUCCESS] Scenario evaluated: {scenario_name} | Optimal Q*: {Q.item():.1f}")

    recorder.save()

if __name__ == "__main__":
    run_sensitivity_analysis()