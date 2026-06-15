import copy
from typing import Optional

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class SpatialSpectralUnionIntersectionNetwork(nn.Module):
    """Spatial-spectral interaction module used by SUIT.

    The module follows the paper's two-step design:
      1. Build spatial-wise template-search interactions for each band.
      2. Fuse band-wise interactions with shared and specific spectral terms.
    """

    def __init__(self, d_model=256, nhead=8, num_layers=4, dim_feedforward=2048,
                 dropout=0.1, activation="relu"):
        super().__init__()
        interaction_layer = SpatialInteractionLayer(
            d_model, nhead, dim_feedforward, dropout, activation)
        self.spatial_interaction = nn.ModuleList(
            [_get_clones(interaction_layer, num_layers) for _ in range(1)][0])
        self.sce = ContextEnhancer(d_model, nhead, dim_feedforward, dropout, activation)
        self.scf = ContextFusion(d_model, nhead, dim_feedforward, dropout, activation)
        self.output_norm = nn.LayerNorm(d_model)

        self.d_model = d_model
        self.nhead = nhead
        self._reset_parameters()

    def _reset_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, src_temp, mask_temp, src_search, mask_search, pos_temp, pos_search):
        if src_temp.ndim != 5 or src_search.ndim != 5:
            raise ValueError("SUIT interaction expects [B, C, Bands, H, W] features.")

        band_features = []
        num_bands = min(src_temp.shape[2], src_search.shape[2])
        for band_id in range(num_bands):
            temp_band = src_temp[:, :, band_id].flatten(2).permute(2, 0, 1)
            search_band = src_search[:, :, band_id].flatten(2).permute(2, 0, 1)
            temp_pos = pos_temp.flatten(2).permute(2, 0, 1)
            search_pos = pos_search.flatten(2).permute(2, 0, 1)
            temp_mask = mask_temp.flatten(1)
            search_mask = mask_search.flatten(1)

            for layer in self.spatial_interaction:
                temp_band, search_band = layer(
                    temp_band, search_band,
                    src1_key_padding_mask=temp_mask,
                    src2_key_padding_mask=search_mask,
                    pos_src1=temp_pos,
                    pos_src2=search_pos,
                )
            band_features.append(search_band)

        fused = self._spectral_union_intersection(band_features)
        fused = self.output_norm(fused)
        return fused.unsqueeze(0).transpose(1, 2)

    def _spectral_union_intersection(self, band_features):
        if len(band_features) == 1:
            return self.sce(band_features[0])

        shared = band_features[0]
        for band_feature in band_features[1:]:
            shared = self.scf(shared, band_feature)

        fused_terms = []
        for i, band_feature in enumerate(band_features):
            intersections = [
                self.scf(band_feature, other)
                for j, other in enumerate(band_features) if j != i
            ]
            band_shared = torch.stack(intersections, dim=0).sum(dim=0)
            band_specific = self.sce(band_feature) - self.sce(band_shared)
            fused_terms.append(shared + band_specific + band_feature)

        return self.sce(torch.stack(fused_terms, dim=0).sum(dim=0))


class ContextEnhancer(nn.Module):
    def __init__(self, d_model, nhead, dim_feedforward=2048, dropout=0.1,
                 activation="relu"):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.activation = _get_activation_fn(activation)

    def forward(self, x, pos: Optional[Tensor] = None, key_padding_mask: Optional[Tensor] = None):
        q = k = x if pos is None else x + pos
        x2 = self.self_attn(q, k, value=x, key_padding_mask=key_padding_mask)[0]
        x = self.norm1(x + self.dropout1(x2))
        x2 = self.linear2(self.dropout(self.activation(self.linear1(x))))
        return self.norm2(x + self.dropout2(x2))


class ContextFusion(nn.Module):
    def __init__(self, d_model, nhead, dim_feedforward=2048, dropout=0.1,
                 activation="relu"):
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.activation = _get_activation_fn(activation)

    def forward(self, x, y, pos_x: Optional[Tensor] = None, pos_y: Optional[Tensor] = None,
                y_key_padding_mask: Optional[Tensor] = None):
        q = x if pos_x is None else x + pos_x
        k = y if pos_y is None else y + pos_y
        x2 = self.cross_attn(q, k, value=y, key_padding_mask=y_key_padding_mask)[0]
        x = self.norm1(x + self.dropout1(x2))
        x2 = self.linear2(self.dropout(self.activation(self.linear1(x))))
        return self.norm2(x + self.dropout2(x2))


class SpatialInteractionLayer(nn.Module):
    def __init__(self, d_model, nhead, dim_feedforward=2048, dropout=0.1,
                 activation="relu"):
        super().__init__()
        self.sce1 = ContextEnhancer(d_model, nhead, dim_feedforward, dropout, activation)
        self.sce2 = ContextEnhancer(d_model, nhead, dim_feedforward, dropout, activation)
        self.scf1 = ContextFusion(d_model, nhead, dim_feedforward, dropout, activation)
        self.scf2 = ContextFusion(d_model, nhead, dim_feedforward, dropout, activation)

    def forward(self, src1, src2,
                src1_key_padding_mask: Optional[Tensor] = None,
                src2_key_padding_mask: Optional[Tensor] = None,
                pos_src1: Optional[Tensor] = None,
                pos_src2: Optional[Tensor] = None):
        src1 = self.sce1(src1, pos_src1, src1_key_padding_mask)
        src2 = self.sce2(src2, pos_src2, src2_key_padding_mask)
        out1 = self.scf1(src1, src2, pos_src1, pos_src2, src2_key_padding_mask)
        out2 = self.scf2(src2, src1, pos_src2, pos_src1, src1_key_padding_mask)
        return out1, out2


def build_union_intersection_network(settings):
    return SpatialSpectralUnionIntersectionNetwork(
        d_model=settings.hidden_dim,
        dropout=settings.dropout,
        nhead=settings.nheads,
        dim_feedforward=settings.dim_feedforward,
        num_layers=settings.featurefusion_layers,
    )


def _get_clones(module, num_layers):
    return nn.ModuleList([copy.deepcopy(module) for _ in range(num_layers)])


def _get_activation_fn(activation):
    if activation == "relu":
        return F.relu
    if activation == "gelu":
        return F.gelu
    if activation == "glu":
        return F.glu
    raise RuntimeError(f"activation should be relu/gelu/glu, not {activation}.")
