from torch import nn
import torch
import torch.nn.functional as F
import numpy as np
import copy
from models.transformer import Transformer
from timm.loss import LabelSmoothingCrossEntropy


class MLP(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.0):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


def weights_init(m):
    classname = m.__class__.__name__
    if 'Conv' in classname or 'Linear' in classname:
        try:
            nn.init.xavier_uniform_(m.weight)
            m.bias.data.fill_(0)
        except AttributeError:
            pass


class InterSegmentLocalRelation(nn.Module):
    def __init__(self, in_dim, hidden_dim, kernel_list):
        super().__init__()
        self.convs = nn.ModuleList([
            nn.Conv1d(in_dim, hidden_dim, kernel_size=k, padding=k//2) for k in kernel_list
        ])
        self.gate = nn.Sequential(
            nn.Conv1d(in_dim, hidden_dim, kernel_size=1),
            nn.ReLU(),
            nn.Conv1d(hidden_dim, len(kernel_list), kernel_size=1),
        )

    def forward(self, x):
        g = F.softmax(self.gate(x), dim=1)  # (B, 3, T)
        out = sum(conv(x) * g[:, i:i+1, :] for i, conv in enumerate(self.convs))
        return out


class SharedAdapter(nn.Module):
    def __init__(self, hidden_dim, bottleneck_dim=64):
        super().__init__()
        self.down = nn.Linear(hidden_dim, bottleneck_dim)
        self.act = nn.ReLU()
        self.up = nn.Linear(bottleneck_dim, hidden_dim)
        self.layernorm = nn.LayerNorm(hidden_dim)

    def forward(self, x):
        return self.layernorm(self.up(self.act(self.down(x))) + x)


class MoAKE(nn.Module):
    def __init__(self, in_dim, hidden_dim, n_head, n_encoder, n_decoder, n_query, dropout, config):
        super(MoAKE, self).__init__()
        self.hidden_dim = hidden_dim
        self.clip_num = config.clip_num

        self.action_expert_projections = nn.ModuleList([self._build_proj(in_dim, hidden_dim) for _ in range(3)])
        self.aiisrm_inter_segment_local = nn.ModuleList([
            InterSegmentLocalRelation(self.clip_num, self.clip_num, [1, 3, 5]) for _ in range(3)
        ])
        self.aiisrm_inter_segment_global = nn.ModuleList([
            self._build_Transformer(hidden_dim, n_head, n_encoder, n_decoder, dropout).encoder for _ in range(3)
        ])
        self.aiisrm_intra_segment_global = nn.ModuleList([
            self._build_Transformer(self.clip_num, n_head, n_encoder, n_decoder, dropout).encoder for _ in range(3)
        ])

        self.soft_router = MLP(in_dim, hidden_dim, 3)

        self.temporal_context_encoders = nn.ModuleList([
            self._build_Transformer(hidden_dim, n_head, n_encoder, n_decoder, dropout).encoder for _ in range(3)
        ])
        self.segment_aware_temporal_aggregation = nn.ModuleList([
            self._build_Transformer(hidden_dim, n_head, n_encoder, n_decoder, dropout).decoder for _ in range(3)
        ])
        self.grade_aware_decoder = self._build_Transformer(hidden_dim, n_head, n_encoder, n_decoder, dropout).decoder

        self.route_loss_fn = LabelSmoothingCrossEntropy(smoothing=config.smooth).cuda()
        self.grade_values = torch.linspace(0, 1, n_query, requires_grad=False).cuda()
        self.segment_aware_prototypes = nn.ModuleList([nn.Embedding(self.clip_num, hidden_dim) for _ in range(3)])
        self.grade_queries = nn.Embedding(n_query, hidden_dim)
        self.grade_regressor = nn.Linear(hidden_dim, n_query)
        self.shared_adapter = SharedAdapter(hidden_dim)

    def _build_Transformer(self, hidden_dim, n_head, n_encoder, n_decoder, dropout):
        return Transformer(
            d_model=hidden_dim,
            nhead=n_head,
            num_encoder_layers=n_encoder,
            num_decoder_layers=n_decoder,
            dim_feedforward=3 * hidden_dim,
            batch_first=True,
            dropout=dropout
        )

    def _build_proj(self, in_dim, out_dim):
        return nn.Sequential(
            nn.Conv1d(in_channels=in_dim, out_channels=in_dim // 2, kernel_size=1),
            nn.BatchNorm1d(in_dim // 2),
            nn.ReLU(),
            nn.Conv1d(in_channels=in_dim // 2, out_channels=out_dim, kernel_size=1),
            nn.BatchNorm1d(out_dim)
        )

    def forward(self, x, data_id=None):
        # x (b, t, c)
        b, t, c = x.shape
        router_weight = F.softmax(self.soft_router(x), dim=-1).mean(1, keepdim=True)

        projected_features = [
            proj(x.permute(0, 2, 1)).transpose(1, 2) for proj in self.action_expert_projections
        ]
        shared_features = [
            self.shared_adapter(encoder(features))
            for encoder, features in zip(self.temporal_context_encoders, projected_features)
        ]
        segment_prototypes = [
            prototype.weight.unsqueeze(0).repeat(b, 1, 1) for prototype in self.segment_aware_prototypes
        ]
        segment_features = [
            sata(prototypes, features)
            for sata, prototypes, features in zip(
                self.segment_aware_temporal_aggregation, segment_prototypes, shared_features
            )
        ]

        inter_local_features = [
            branch(features) for branch, features in zip(self.aiisrm_inter_segment_local, segment_features)
        ]
        inter_global_features = [
            branch(features) for branch, features in zip(self.aiisrm_inter_segment_global, segment_features)
        ]
        intra_global_features = [
            branch(features.transpose(1, 2)).transpose(1, 2)
            for branch, features in zip(self.aiisrm_intra_segment_global, segment_features)
        ]
        expert_features = [
            segment + inter_local + inter_global + intra_global
            for segment, inter_local, inter_global, intra_global in zip(
                segment_features, inter_local_features, inter_global_features, intra_global_features
            )
        ]

        stacked_expert_features = torch.cat([feature.unsqueeze(-2) for feature in expert_features], dim=-2)
        mixed_feature = (
            stacked_expert_features * router_weight.unsqueeze(-1).repeat(1, self.clip_num, 1, self.hidden_dim)
        ).sum(dim=2)
        
        grade_queries = self.grade_queries.weight.unsqueeze(0).repeat(b, 1, 1)
        grade_representations = self.grade_aware_decoder(grade_queries, mixed_feature)
        grade_logits = torch.diagonal(self.grade_regressor(grade_representations), dim1=-2, dim2=-1)
        grade_weights = torch.sigmoid(grade_logits)
        grade_weights = grade_weights / torch.sum(grade_weights, dim=1, keepdim=True)
        score = torch.sum(self.grade_values.unsqueeze(0).repeat(b, 1) * grade_weights, dim=1)

        if self.training:
            projected_feature = self.action_expert_projections[data_id](x.transpose(1, 2)).transpose(1, 2)
            expert_shared_feature = self.shared_adapter(self.temporal_context_encoders[data_id](projected_feature))
            expert_prototypes = self.segment_aware_prototypes[data_id].weight.unsqueeze(0).repeat(b, 1, 1)
            expert_segment_feature = self.segment_aware_temporal_aggregation[data_id](
                expert_prototypes, expert_shared_feature
            )

            inter_local_feature = self.aiisrm_inter_segment_local[data_id](expert_segment_feature)
            inter_global_feature = self.aiisrm_inter_segment_global[data_id](expert_segment_feature)
            intra_global_feature = self.aiisrm_intra_segment_global[data_id](
                expert_segment_feature.transpose(1, 2)
            ).transpose(1, 2)
            expert_feature = (
                expert_segment_feature + inter_local_feature + inter_global_feature + intra_global_feature
            )
            aux_grade_representations = self.grade_aware_decoder(grade_queries, expert_feature)
            aux_grade_logits = torch.diagonal(self.grade_regressor(aux_grade_representations), dim1=-2, dim2=-1)
            aux_grade_weights = torch.sigmoid(aux_grade_logits)
            aux_grade_weights = aux_grade_weights / torch.sum(aux_grade_weights, dim=1, keepdim=True)
            aux_score = torch.sum(self.grade_values.unsqueeze(0).repeat(b, 1) * aux_grade_weights, dim=1)

            flat_weight = router_weight.view(-1, router_weight.shape[-1])
            tar = (torch.ones(flat_weight.shape[0], dtype=torch.int64) * data_id).cuda()
            route_loss = self.route_loss_fn(flat_weight, tar)
        else:
            route_loss = 0
            aux_score = None
            aux_grade_representations = None

        return {
            'score': score,
            'aux_score': aux_score,
            'grade_representations': grade_representations,
            'aux_grade_representations': aux_grade_representations,
            'route_loss': route_loss
        }
