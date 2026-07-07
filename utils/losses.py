"""
Loss functions for GNN-MoE (Sec. 3.3 of the paper).

Eq. 10:  L_total = L_task + λ_aux · L_aux

Where:
  - L_task: standard cross-entropy classification loss
  - L_aux (Eq. 11): soft load-balancing loss over the routing matrix,
        L_aux = (Ne / N_T²) · Σ_i (Σ_s P_s,i)²,   P_s,i = G(X)_s,i
    i.e. it is computed on the ACTUAL routing probabilities used to mix the
    experts (after gating noise and temperature, Eq. 8), not on raw logits.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List


class LoadBalancingLoss(nn.Module):
    """
    Auxiliary loss for expert load balancing (Eq. 11).

    Encourages each expert to receive roughly equal routing weight,
    preventing expert collapse (where one expert dominates).

    Uses the soft routing load from the paper instead of Switch-style hard
    argmax assignments:

        L_aux = Ne * Σ_i mean_tokens(P_i)²  ==  (Ne / N_T²) Σ_i (Σ_s P_s,i)²

    Uniform routing gives 1.0; collapsed routing approaches Ne.
    """

    def __init__(self, num_experts: int = 4, exclude_cls: bool = True):
        super().__init__()
        self.num_experts = num_experts
        self.exclude_cls = exclude_cls

    def forward(
        self,
        routing: torch.Tensor,
        *,
        input_is_probs: bool = True,
    ) -> torch.Tensor:
        """
        Compute load balancing loss from the routing matrix.

        Args:
            routing: [B, N, Ne] routing probabilities G(X) (default), or raw
                scores when input_is_probs=False (softmaxed internally).
            input_is_probs: set False only when `routing` holds raw logits.

        Returns:
            loss: scalar auxiliary loss
        """
        if routing.shape[-1] != self.num_experts:
            raise ValueError(
                f"Expected last dim {self.num_experts}, got {routing.shape[-1]}"
            )

        routing_probs = routing if input_is_probs else F.softmax(routing, dim=-1)

        # Eq. 9 sets the class-token row to the mean of the patch rows, so the
        # per-expert mean over (CLS + patches) equals the mean over patches
        # alone — dropping the CLS row leaves the loss value unchanged while
        # keeping the statistics purely about patch routing.
        if self.exclude_cls and routing_probs.shape[1] > 1:
            routing_probs = routing_probs[:, 1:, :]

        mean_prob = routing_probs.mean(dim=(0, 1))
        return self.num_experts * mean_prob.pow(2).sum()


class GNNMoELoss(nn.Module):
    """
    Combined loss for GNN-MoE training (Eq. 10).

    L_total = L_task + λ_aux * L_aux

    L_aux is computed on the routing matrices G(X) of all GNN-MoE layers
    and averaged across layers.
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
        all_routing_weights: List[torch.Tensor],
    ) -> dict:
        """
        Compute total loss.

        Args:
            logits: [B, C] predicted class logits
            targets: [B] ground truth labels
            all_routing_weights: list of [B, N, Ne] routing matrices G(X)
                (post-softmax probabilities) from each GNN-MoE layer

        Returns:
            dict with:
                - total_loss: combined loss for backprop
                - task_loss: cross-entropy only
                - aux_loss: load-balancing only
        """
        # Task loss
        l_task = self.task_loss(logits, targets)

        # Auxiliary loss (averaged across all MoE layers)
        if len(all_routing_weights) > 0:
            aux_losses = [
                self.aux_loss(rw, input_is_probs=True)
                for rw in all_routing_weights
            ]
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
