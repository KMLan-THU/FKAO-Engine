================================================================================
Source Code: A Tensor-Parallelized Differentiable Solver for Stochastic 
Hierarchical Optimization
================================================================================

This directory contains the official implementation for the paper "A Tensor-Parallelized 
Differentiable Solver for Stochastic Hierarchical Optimization: Resolving Non-smooth 
Singularities via Path-Integral Smoothing", submitted to Mathematical Programming Computation (MPC).

--------------------------------------------------------------------------------
1. SYSTEM REQUIREMENTS & INSTALLATION
--------------------------------------------------------------------------------
This project is developed and tested in a Python 3.10+ environment.

Step 1: Install the required dependencies using the provided requirements.txt:
    pip install -r requirements.txt

Step 2: Gurobi License Requirement
    Please note that Experiment 6 (exp6_exact_milp.py) utilizes the exact Big-M 
    Mixed-Integer Linear Programming (MILP) model as a ground truth benchmark. 
    Executing this specific experiment requires an active Gurobi Optimizer 
    license. All other experiments run entirely on open-source libraries.

--------------------------------------------------------------------------------
2. DIRECTORY STRUCTURE
--------------------------------------------------------------------------------
* src/ : Contains the core algorithmic logic and physics simulations.
  - config.py : Global economic and network parameters calibrated to the modern 
                semiconductor industry.
  - noise_sim.py : Wiener process and stochastic noise generators utilizing the 
                   re-parameterization trick.
  - models/ : Implementations of the tri-level Stackelberg game actors (Leader, 
              Middle, Follower) and the core smooth_kac.py (Feynman-Kac 
              thermodynamic smoothing kernels).

* experiments/ : Contains the standalone numerical experiments presented in the 
                 manuscript.

* results/ : An automatically generated directory to store CSV logs and exported 
             figures upon execution.

--------------------------------------------------------------------------------
3. HOW TO RUN THE NUMERICAL EXPERIMENTS
--------------------------------------------------------------------------------
You can replicate the findings presented in the manuscript by executing the 
scripts in the experiments/ directory from the root folder.

Example 1: To visualize the convergence and landscape smoothing (Experiment 1)
    python experiments/exp1_top_noise.py

Example 2: To run the high-dimensional scalability test (Experiment 5)
    python experiments/exp5_scalability_test.py

Example 3: To generate the profit landscape figure
    python experiments/plot_landscape.py

All generated output data (CSVs) and plots will be automatically saved to the 
results/ folder.