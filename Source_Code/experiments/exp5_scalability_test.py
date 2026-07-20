# experiments/exp5_scalability_test.py
import sys
import time
import torch
import numpy as np
import cma
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

from src.config import cfg
from src.noise_sim import WienerNoiseSimulator
from src.models.leader import FablessLeader
from src.models.follower import OsatFollower
from src.models.smooth_kac import KacSmoother
from src.utils.recorder import ResultRecorder

def raw_expected_profit_multi_dim(Q_array, demand, yield_m, yield_b, leader, batch_size, D):
    Q_batch = torch.tensor(Q_array, dtype=torch.float32).unsqueeze(0).expand(batch_size, D)
    Cap_m_tensor = torch.tensor(cfg.Cap_m, dtype=torch.float32).expand(batch_size, D)
    
    A_true = torch.min(Q_batch, Cap_m_tensor)
    wafers_to_osat = A_true * yield_m.unsqueeze(1)
    final_output = wafers_to_osat * yield_b.unsqueeze(1) 
    
    manufacturing_cost = leader.C_foundry * Q_batch
    actual_sales = torch.min(demand.unsqueeze(1).expand(batch_size, D), final_output)
    revenue = leader.P_chip * actual_sales
    shortage = torch.nn.functional.relu(demand.unsqueeze(1).expand(batch_size, D) - final_output)
    penalty = leader.C_penalty * shortage
    
    profit_matrix = revenue - manufacturing_cost - penalty
    return torch.mean(torch.sum(profit_matrix, dim=1)).item()

def run_scalability_test():
    print("[INFO] Starting Experiment 5: Scalability Test up to D=50 (Curse of Dimensionality)\n")
    recorder = ResultRecorder(experiment_name="exp5_scalability")
    
    batch_size = 2000
    simulator = WienerNoiseSimulator(seed=2026)
    leader = FablessLeader()
    
    demand = simulator.simulate_market_demand(batch_size)
    yield_m = simulator.simulate_foundry_yield(batch_size)
    yield_b = simulator.simulate_osat_yield(batch_size)
    
    dimensions = [1, 10, 50]
    
    for D in dimensions:
        print(f"--- Testing Dimension D = {D} ---")
        
        # ---------------------------------------------------------
        # 1. CMA-ES Benchmark (Modified: Using Penalty to Avoid 1D Bounds Issue)
        # ---------------------------------------------------------
        start_time = time.time()
        def cma_objective_multi(x):
            x_clipped = np.clip(x, 0, cfg.Cap_m)
            penalty = np.sum((np.array(x) - x_clipped)**2) * 100000.0
            return -raw_expected_profit_multi_dim(x_clipped, demand, yield_m, yield_b, leader, batch_size, D) + penalty
        
        # Removed 'bounds' parameter, using the custom penalty defined above instead
        res_cma = cma.fmin(cma_objective_multi, x0=[500.0]*D, sigma0=100.0, 
                           options={'verbose': -9, 'maxiter': 100, 'seed': 2026})
        
        time_cma = time.time() - start_time
        q_cma_val = np.clip(res_cma[0], 0, cfg.Cap_m)
        profit_cma = raw_expected_profit_multi_dim(q_cma_val, demand, yield_m, yield_b, leader, batch_size, D)
        print(f"[SUCCESS] CMA-ES Completed | Profit: {profit_cma:,.0f} | Time: {time_cma:.2f}s")
        
        # ---------------------------------------------------------
        # 2. Proposed FKAO-Engine
        # ---------------------------------------------------------
        start_time = time.time()
        Q_pt = torch.tensor([500.0] * D, requires_grad=True)
        optimizer = torch.optim.Adam([Q_pt], lr=10.0)
        epochs = 150
        
        for epoch in range(epochs):
            optimizer.zero_grad()
            current_tau = max(0.1, 100.0 * (1.0 - epoch / epochs))
            
            Q_batch = Q_pt.unsqueeze(0).expand(batch_size, D)
            Cap_m_tensor = torch.tensor(cfg.Cap_m).expand(batch_size, D)
            
            A_optimal = KacSmoother.kac_min(Q_batch, Cap_m_tensor, current_tau)
            wafers_to_osat = A_optimal * yield_m.unsqueeze(1)
            final_output = wafers_to_osat * yield_b.unsqueeze(1)
            
            revenue = leader.P_chip * KacSmoother.kac_min(demand.unsqueeze(1).expand(batch_size, D), final_output, current_tau)
            mfg_cost = leader.C_foundry * Q_batch
            penalty_term = leader.C_penalty * KacSmoother.kac_relu(demand.unsqueeze(1).expand(batch_size, D) - final_output, current_tau)
            
            profit_matrix = revenue - mfg_cost - penalty_term
            expected_total_profit = torch.mean(torch.sum(profit_matrix, dim=1))
            loss = -expected_total_profit
            
            loss.backward()
            optimizer.step()
            with torch.no_grad(): Q_pt.clamp_(min=0.0)
                
        time_pt = time.time() - start_time
        profit_pt = raw_expected_profit_multi_dim(Q_pt.detach().numpy(), demand, yield_m, yield_b, leader, batch_size, D)
        print(f"[SUCCESS] PyTorch Completed | Profit: {profit_pt:,.0f} | Time: {time_pt:.2f}s\n")
        
        recorder.add_row({
            "Dimension_D": D,
            "CMA-ES_Profit": round(profit_cma, 0),
            "CMA-ES_Time": round(time_cma, 2),
            "PyTorch_Profit": round(profit_pt, 0),
            "PyTorch_Time": round(time_pt, 2),
            "Profit_Gap_Percent": round((profit_pt - profit_cma) / profit_pt * 100, 2)
        })

    recorder.save()

if __name__ == "__main__":
    run_scalability_test()