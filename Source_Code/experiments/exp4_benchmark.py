# experiments/exp4_benchmark.py
import sys
import time
import torch
import numpy as np
import cma
from pathlib import Path
from scipy.optimize import minimize

sys.path.append(str(Path(__file__).parent.parent))

from src.config import cfg
from src.noise_sim import WienerNoiseSimulator
from src.models.leader import FablessLeader
from src.models.follower import OsatFollower
from src.models.smooth_kac import KacSmoother
from src.utils.recorder import ResultRecorder

def raw_expected_profit(Q_val, demand, yield_m, yield_b, leader, follower, batch_size):
    Q_batch = torch.tensor(Q_val, dtype=torch.float32).expand(batch_size)
    Cap_m_tensor = torch.tensor(cfg.Cap_m, dtype=torch.float32).expand(batch_size)
    A_true = torch.min(Q_batch, Cap_m_tensor)
    wafers_to_osat = A_true * yield_m
    _, final_output = follower.get_optimal_reaction(wafers_to_osat, yield_b)
    
    manufacturing_cost = leader.C_foundry * Q_batch
    actual_sales = torch.min(demand, final_output)
    revenue = leader.P_chip * actual_sales
    shortage = torch.nn.functional.relu(demand - final_output)
    penalty = leader.C_penalty * shortage
    return torch.mean(revenue - manufacturing_cost - penalty).item()

def run_benchmark():
    print("[INFO] Starting Experiment 4: Efficiency Benchmark vs Nelder-Mead and CMA-ES (D=1)")
    recorder = ResultRecorder(experiment_name="exp4_benchmark")
    
    batch_size = 2000
    simulator = WienerNoiseSimulator(seed=2026)
    leader = FablessLeader()
    follower = OsatFollower()
    
    demand = simulator.simulate_market_demand(batch_size)
    yield_m = simulator.simulate_foundry_yield(batch_size)
    yield_b = simulator.simulate_osat_yield(batch_size)

    # ---------------------------------------------------------
    # 1. Nelder-Mead Benchmark (Replaced GA for mathematical rigor)
    # ---------------------------------------------------------
    print("\n[Baseline 1] Nelder-Mead optimizing...")
    start_time = time.time()
    def nm_objective(x):
        # Penalty approach to keep Nelder-Mead within bounds
        x_clipped = np.clip(x, 0, cfg.Cap_m * 1.5)
        penalty = np.sum((np.array(x) - x_clipped)**2) * 100000.0
        return -raw_expected_profit(x_clipped[0], demand, yield_m, yield_b, leader, follower, batch_size) + penalty
    
    res_nm = minimize(nm_objective, x0=[500.0], method='Nelder-Mead', options={'maxiter': 100, 'xatol': 1e-3})
    time_nm = time.time() - start_time
    q_nm_val = np.clip(res_nm.x, 0, cfg.Cap_m * 1.5)[0]
    profit_nm = raw_expected_profit(q_nm_val, demand, yield_m, yield_b, leader, follower, batch_size)
    print(f"[SUCCESS] Nelder-Mead Completed | Q*: {q_nm_val:.1f} | Profit: {profit_nm:,.0f} | Time: {time_nm:.2f}s")
    
    recorder.add_row({
        "Algorithm": "Nelder-Mead",
        "Optimal_Q": round(q_nm_val, 2),
        "Expected_Profit": round(profit_nm, 0),
        "Runtime_sec": round(time_nm, 3)
    })

    # ---------------------------------------------------------
    # 2. CMA-ES Benchmark 
    # ---------------------------------------------------------
    print("\n[Baseline 2] CMA-ES optimizing...")
    start_time = time.time()
    def cma_objective(x):
        x_clipped = np.clip(x, 0, cfg.Cap_m * 1.5)
        penalty = np.sum((np.array(x) - x_clipped)**2) * 100000.0
        return -raw_expected_profit(x_clipped[0], demand, yield_m, yield_b, leader, follower, batch_size) + penalty
    
    res_cma = cma.fmin(cma_objective, x0=[500.0], sigma0=100.0, options={'verbose': -9, 'seed': 2026})
    time_cma = time.time() - start_time
    q_cma_val = np.clip(res_cma[0], 0, cfg.Cap_m * 1.5)[0]
    profit_cma = raw_expected_profit(q_cma_val, demand, yield_m, yield_b, leader, follower, batch_size)
    print(f"[SUCCESS] CMA-ES Completed | Q*: {q_cma_val:.1f} | Profit: {profit_cma:,.0f} | Time: {time_cma:.2f}s")

    recorder.add_row({
        "Algorithm": "CMA-ES",
        "Optimal_Q": round(q_cma_val, 2),
        "Expected_Profit": round(profit_cma, 0),
        "Runtime_sec": round(time_cma, 3)
    })

    # ---------------------------------------------------------
    # 3. Proposed Feynman-Kac Autograd Engine (PyTorch)
    # ---------------------------------------------------------
    print("\n[Proposed] PyTorch Feynman-Kac Autograd Engine optimizing...")
    start_time = time.time()
    Q_pt = torch.tensor(500.0, requires_grad=True)
    optimizer = torch.optim.Adam([Q_pt], lr=10.0)
    epochs = 200
    
    for epoch in range(epochs):
        optimizer.zero_grad()
        current_tau = max(0.1, 100.0 * (1.0 - epoch / epochs))
        
        Q_batch = Q_pt.expand(batch_size)
        Cap_m_tensor = torch.tensor(cfg.Cap_m).expand(batch_size)
        A_optimal = KacSmoother.kac_min(Q_batch, Cap_m_tensor, current_tau)
        wafers_to_osat = A_optimal * yield_m
        _, final_output = follower.get_optimal_reaction(wafers_to_osat, yield_b)
        
        loss = -(torch.mean(leader.P_chip * KacSmoother.kac_min(demand, final_output, current_tau) 
                 - leader.C_foundry * Q_batch 
                 - leader.C_penalty * KacSmoother.kac_relu(demand - final_output, current_tau)))
        loss.backward()
        optimizer.step()
        with torch.no_grad(): Q_pt.clamp_(min=0.0)
            
    time_pt = time.time() - start_time
    q_pt_val = Q_pt.item()
    profit_pt = raw_expected_profit(q_pt_val, demand, yield_m, yield_b, leader, follower, batch_size)
    
    print(f"[SUCCESS] PyTorch Completed | Q*: {q_pt_val:.1f} | Profit: {profit_pt:,.0f} | Time: {time_pt:.2f}s\n")
    
    recorder.add_row({
        "Algorithm": "Proposed FKAO-Engine",
        "Optimal_Q": round(q_pt_val, 2),
        "Expected_Profit": round(profit_pt, 0),
        "Runtime_sec": round(time_pt, 3)
    })
    recorder.save()

    print("-" * 65)
    print("[SUMMARY] Efficiency Benchmark (Saved to CSV)")
    print("-" * 65)
    print(f"Nelder-Mead Time: {time_nm:.2f}s | CMA-ES Time: {time_cma:.2f}s | Kac-PyTorch Time: {time_pt:.2f}s")

if __name__ == "__main__":
    run_benchmark()