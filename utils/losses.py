"""
Loss functions for GNN-MoE.

Total loss = L_task + λ_aux * L_aux

Where:
  - L_task: standard cross-entropy classification loss
  - L_aux: auxiliary load-balancing loss that encourages
    uniform expert utilization (similar to Switch Transformer)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List


class LoadBalancingLoss(nn.Module):
    """
    Auxiliary loss for expert load balancing.

    Encourages each expert to receive roughly equal routing weight,
    preventing expert collapse (where one expert dominates).

    L_aux = Ne * Σ_i (f_i * P_i)

    Where:
      f_i = fraction of tokens assigned to expert i
      P_i = mean routing probability for expert i

    This is the standard formulation from Switch Transformer (Fedus et al., 2021).
    """

    def __init__(self, num_experts: int = 4):
        super().__init__()
        self.num_experts = num_experts

    def forward(self, routing_logits: torch.Tensor) -> torch.Tensor:
        """
        Compute load balancing loss from routing logits.

        Args:
            routing_logits: [B, N, Ne] raw routing scores (before softmax)

        Returns:
            loss: scalar auxiliary loss
        """
        # Routing probabilities
        routing_probs = F.softmax(routing_logits, dim=-1)  # [B, N, Ne]

        # f_i: fraction of tokens where expert i has highest probability
        # (hard assignment for counting)
        expert_assignments = routing_probs.argmax(dim=-1)  # [B, N]
        # One-hot: [B, N, Ne]
        expert_mask = F.one_hot(expert_assignments, self.num_experts).float()

        # Mean fraction across batch and tokens
        f = expert_mask.mean(dim=[0, 1])  # [Ne]

        # P_i: mean routing probability per expert
        P = routing_probs.mean(dim=[0, 1])  # [Ne]

        # Load balancing loss
        loss = self.num_experts * (f * P).sum()

        return loss


class GNNMoELoss(nn.Module):
    """
    Combined loss for GNN-MoE training.

    L_total = L_task + λ_aux * L_aux

    L_aux is computed across all GNN-MoE layers and averaged.
    """

    def __init__(self, num_experts: int = 4, lambda_aux: float = 0.01):
        super().__init__()
        self.task_loss = nn.CrossEntropyLoss()
        self.aux_loss = LoadBalancingLoss(num_experts)
        self.lambda_aux = lambda_aux

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        all_routing_logits: List[torch.Tensor],
    ) -> dict:
        """
        Compute total loss.

        Args:
            logits: [B, C] predicted class logits
            targets: [B] ground truth labels
            all_routing_logits: list of [B, N, Ne] from each GNN-MoE layer

        Returns:
            dict with:
                - total_loss: combined loss for backprop
                - task_loss: cross-entropy only
                - aux_loss: load-balancing only
        """
        # Task loss
        l_task = self.task_loss(logits, targets)

        # Auxiliary loss (averaged across all MoE layers)
        if len(all_routing_logits) > 0:
            aux_losses = [self.aux_loss(rl) for rl in all_routing_logits]
            l_aux = sum(aux_losses) / len(aux_losses)
        else:
            l_aux = torch.tensor(0.0, device=logits.device)

        # Total
        total = l_task + self.lambda_aux * l_aux

        return {
            "total_loss": total,
            "task_loss": l_task.detach(),
            "aux_loss": l_aux.detach(),
        }