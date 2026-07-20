# experiments/exp6_exact_milp.py
import sys
import time
import torch
import gurobipy as gp
from gurobipy import GRB
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

from src.config import cfg
from src.noise_sim import WienerNoiseSimulator
from src.models.leader import FablessLeader
from src.models.follower import OsatFollower
from src.models.smooth_kac import KacSmoother
from src.utils.recorder import ResultRecorder

def run_exact_milp_benchmark():
    """
    Experiment 6: Optimality Verification via MILP Ground Truth.
    Formulates a Big-M model solved by Gurobi to determine the absolute global
    optimum on a reduced subset (N=50) to verify the Feynman-Kac approximation error.
    """
    print("[INFO] Starting Experiment 6: Absolute Optimality Verification (Gurobi vs. PyTorch)\n")
    recorder = ResultRecorder(experiment_name="exp6_exact_milp")
    
    # Reduce Sample Average Approximation (SAA) size to 50 for MILP tractability
    batch_size = 50 
    simulator = WienerNoiseSimulator(seed=2026)
    leader = FablessLeader()
    follower = OsatFollower()
    
    # Pre-generate standard samples
    demand = simulator.simulate_market_demand(batch_size)
    yield_m = simulator.simulate_foundry_yield(batch_size)
    yield_b = simulator.simulate_osat_yield(batch_size)
    
    d_np = demand.numpy()
    ym_np = yield_m.numpy()
    yb_np = yield_b.numpy()
    
    # --- Baseline: Exact MILP Ground Truth (Gurobi) ---
    print("[Gurobi] Formulating and solving the exact Big-M MILP model...")
    start_time = time.time()
    
    model = gp.Model("Semiconductor_SAA")
    model.setParam('OutputFlag', 0) 
    
    Q_var = model.addVar(lb=0, ub=2000, vtype=GRB.CONTINUOUS, name="Q")
    profit_vars = []
    M = 10000.0 
    
    for i in range(batch_size):
        A_i = model.addVar(lb=0, vtype=GRB.CONTINUOUS, name=f"A_{i}")
        Sales_i = model.addVar(lb=0, vtype=GRB.CONTINUOUS, name=f"Sales_{i}")
        Shortage_i = model.addVar(lb=0, vtype=GRB.CONTINUOUS, name=f"Shortage_{i}")
        
        # Binary variables for truncation operators
        zm_i = model.addVar(vtype=GRB.BINARY, name=f"zm_{i}") 
        zs_i = model.addVar(vtype=GRB.BINARY, name=f"zs_{i}") 
        
        # Foundry Capacity Limit: A_i = min(Q_var, Cap_m)
        model.addConstr(A_i <= Q_var)
        model.addConstr(A_i <= cfg.Cap_m)
        model.addConstr(A_i >= Q_var - M * (1 - zm_i))
        model.addConstr(A_i >= cfg.Cap_m - M * zm_i)
        
        # Physical yield transition
        Out_i = A_i * ym_np[i] * yb_np[i] 
        
        # Sales Fulfillment: Sales_i = min(d_np[i], Out_i)
        model.addConstr(Sales_i <= d_np[i])
        model.addConstr(Sales_i <= Out_i)
        model.addConstr(Sales_i >= d_np[i] - M * (1 - zs_i))
        model.addConstr(Sales_i >= Out_i - M * zs_i)
        
        # Shortage Penalty: Shortage_i = max(0, d_np[i] - Out_i)
        model.addConstr(Shortage_i >= 0)
        model.addConstr(Shortage_i >= d_np[i] - Out_i)
        
        profit_i = leader.P_chip * Sales_i - leader.C_foundry * Q_var - leader.C_penalty * Shortage_i
        profit_vars.append(profit_i)
    
    # Objective: Maximize expected profit over SAA
    obj = gp.quicksum(profit_vars) / batch_size
    model.setObjective(obj, GRB.MAXIMIZE)
    model.optimize()
    
    time_gurobi = time.time() - start_time
    q_gurobi = Q_var.X
    profit_gurobi = model.ObjVal
    print(f"[SUCCESS] Gurobi Extracted Ground Truth | Q*: {q_gurobi:.1f} | Exact Profit: {profit_gurobi:,.0f} | Time: {time_gurobi:.2f}s\n")

    # --- Proposed: Feynman-Kac PyTorch Smoothing ---
    print("[Proposed] PyTorch Feynman-Kac optimizing...")
    start_time = time.time()
    
    Q_pt = torch.tensor(800.0, requires_grad=True)
    optimizer = torch.optim.Adam([Q_pt], lr=5.0)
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
    
    # Evaluate PyTorch solution in exact non-smooth conditions
    Q_val = Q_pt.item()
    Q_batch_eval = torch.tensor(Q_val, dtype=torch.float32).expand(batch_size)
    Cap_m_tensor_eval = torch.tensor(cfg.Cap_m, dtype=torch.float32).expand(batch_size)
    
    A_true = torch.min(Q_batch_eval, Cap_m_tensor_eval)
    wafers_to_osat = A_true * yield_m
    final_output = wafers_to_osat * yield_b
    actual_sales = torch.min(demand, final_output)
    shortage = torch.nn.functional.relu(demand - final_output)
    
    profit_pt_true = torch.mean(leader.P_chip * actual_sales - leader.C_foundry * Q_batch_eval - leader.C_penalty * shortage).item()
    
    print(f"[SUCCESS] PyTorch Evaluated | Q*: {Q_val:.1f} | Verified Profit: {profit_pt_true:,.0f} | Time: {time_pt:.2f}s\n")

    # Optimality Gap Evaluation
    gap = abs(profit_gurobi - profit_pt_true) / profit_gurobi * 100
    
    recorder.add_row({"Algorithm": "Gurobi MILP (Ground Truth)", "Optimal_Q": round(q_gurobi, 2), "Expected_Profit": round(profit_gurobi, 0), "Runtime_Sec": round(time_gurobi, 3), "Gap_Pct": 0.0})
    recorder.add_row({"Algorithm": "Proposed Kac-PyTorch", "Optimal_Q": round(Q_val, 2), "Expected_Profit": round(profit_pt_true, 0), "Runtime_Sec": round(time_pt, 3), "Gap_Pct": round(gap, 4)})
    recorder.save()
    
    print("-" * 65)
    print(f"[SUMMARY] Optimality Gap: {gap:.4f}%")

if __name__ == "__main__":
    run_exact_milp_benchmark()