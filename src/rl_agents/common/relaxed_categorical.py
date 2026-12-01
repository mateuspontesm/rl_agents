import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import RelaxedOneHotCategorical
from torch.distributions.utils import clamp_probs


class STRelaxedOneHotCategorical(RelaxedOneHotCategorical):
    """
    Wrapper for Straight-through RelaxedOneHotCategorical.
    """

    def rsample(self, sample_shape=torch.Size()):
        shape = self._extended_shape(sample_shape)
        uniforms = clamp_probs(
            torch.rand(shape, dtype=self.logits.dtype, device=self.logits.device)
        )
        gumbels = -((-(uniforms.log())).log())
        scores = (self.logits + gumbels) / self.temperature
        y_soft = F.softmax(scores, dim=-1)
        y_hard = F.one_hot(y_soft.argmax(dim=-1), num_classes=self.logits.shape[-1])
        y_out = y_soft + (y_hard - y_soft).detach()
        return y_out

    def log_prob(self, value):
        return -(-value * F.log_softmax(self.logits, -1)).sum(dim=-1)


class SoftOneHotCategorical(RelaxedOneHotCategorical):
    """
    Wrapper for RelaxedOneHotCategorical.
    """

    def log_prob(self, value):
        return -(-value * F.log_softmax(self.logits, -1)).sum(dim=-1)
