# src/models/smooth_kac.py
import torch

class KacSmoother:
    """
    Implements the thermodynamic smoothing kernels derived from the Feynman-Kac formula.
    Transforms C^1-discontinuous operators into infinitely differentiable manifolds.
    """
    
    @staticmethod
    def kac_max(x: torch.Tensor, y: torch.Tensor, tau: float) -> torch.Tensor:
        """
        Feynman-Kac smoothed Maximum operator (generalized Softmax).
        
        :param tau: Thermodynamic temperature parameter. 
                    Large tau -> highly smoothed; tau -> 0 -> exact absolute max.
        """
        # Mathematical formulation: tau * ln( exp(x/tau) + exp(y/tau) )
        # Implemented using PyTorch's logsumexp to prevent numerical instability/overflow.
        stacked = torch.stack([x / tau, y / tau], dim=0)
        return tau * torch.logsumexp(stacked, dim=0)

    @staticmethod
    def kac_min(x: torch.Tensor, y: torch.Tensor, tau: float) -> torch.Tensor:
        """
        Feynman-Kac smoothed Minimum operator (generalized Softmin).
        """
        # Mathematical formulation: -tau * ln( exp(-x/tau) + exp(-y/tau) )
        stacked = torch.stack([-x / tau, -y / tau], dim=0)
        return -tau * torch.logsumexp(stacked, dim=0)
        
    @staticmethod
    def kac_relu(x: torch.Tensor, tau: float) -> torch.Tensor:
        """
        Feynman-Kac smoothed ReLU operator (used for shortage penalty: max(0, x)).
        Also known as a parameterized Softplus function.
        """
        zero_tensor = torch.zeros_like(x)
        return KacSmoother.kac_max(x, zero_tensor, tau)