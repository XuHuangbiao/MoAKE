import torch
from torch import nn
from models.triplet_loss import HardTripletLoss
import torch.nn.functional as F
import numpy as np
from timm.loss import LabelSmoothingCrossEntropy, SoftTargetCrossEntropy


class MoAKELoss(nn.Module):
    def __init__(self, args):
        super(MoAKELoss, self).__init__()
        self.mse_loss = nn.MSELoss()
        # self.mse_loss = nn.L1Loss()
        self.triplet_loss = HardTripletLoss(margin=args.margin, hardest=True)
        self.ce_loss = LabelSmoothingCrossEntropy(smoothing=0.1).cuda()
        self.alpha = args.alpha
        self.alpha_ce = args.alpha_ce
        self.alpha_mse = args.alpha_mse

    def forward(self, score, label, aux_score, grade_representations, aux_grade_representations, route_loss):
        # grade_representations (b, n, c)
        if grade_representations is not None:
            device = grade_representations.device
            b, n, c = grade_representations.shape
            flat_feat = grade_representations.view(-1, c)  # (bn, c)
            la = torch.arange(n, device=device).repeat(b)

            t_loss = self.triplet_loss(flat_feat, la)
            # t_loss = pair_diversity_loss(feat)
            if aux_grade_representations is not None:
                device = aux_grade_representations.device
                b, n, c = aux_grade_representations.shape
                flat_feat2 = aux_grade_representations.view(-1, c)  # (bn, c)
                la2 = torch.arange(n, device=device).repeat(b)

                t_loss += self.triplet_loss(flat_feat2, la2)
        else:
            self.alpha = 0
            t_loss = 0
        if route_loss is None:
            route_loss = 0
        score_loss = self.mse_loss(score, label) + self.mse_loss(aux_score, label)
        total_loss = self.alpha_mse * score_loss + self.alpha * t_loss + self.alpha_ce * route_loss
        return total_loss, score_loss, t_loss, route_loss
