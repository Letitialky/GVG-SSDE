import numpy as np
import torch
import torch.nn as nn
from torch.nn import LayerNorm
from torch.nn import functional as F
import math
import warnings
from typing import Optional

from ssde.models.heads.tgqs_kd_detr_head.transformer import (
    DetrTransformer,
    DetrTransformerDecoder,
    DetrTransformerEncoder,
    MultiheadAttention,
    FFN,
)
from ssde.layers.position_embedding import (
    PositionEmbeddingSine,
    PositionEmbeddingSine1D,
)
from mmcv.cnn import ConvModule
from ssde.layers.mlp import MLP



class Vis_Attr_Query_Enhance(nn.Module):
    def __init__(self, num_queries, hidden_channels):
        super().__init__()
        self.num_queries = num_queries
        self.hidden_channels = hidden_channels
        self.attr_num = num_queries

        learnable_attr_vectors = torch.empty(self.attr_num, self.hidden_channels)
        nn.init.normal_(learnable_attr_vectors, mean=0, std=0.02)
        self.attr_tokens = nn.Parameter(learnable_attr_vectors)

        self.vis_attr_extract = ModulateTransformerDecoder(
            embed_dim=hidden_channels,
            num_heads=8,
            attn_dropout=0.1,
            feedforward_dim=512,
            ffn_dropout=0.1,
            num_layers=1,
            post_norm=True,
            batch_first=True,
        )

        self.text_guided_query_generation_transformer = DetrTransformerDecoder(
            embed_dim=hidden_channels,
            num_heads=8,
            attn_dropout=0.1,
            feedforward_dim=512,
            ffn_dropout=0.1,
            num_layers=1,
            return_intermediate=False,
            post_norm=True,
            batch_first=True,
        )

        self.position_embedding_1d = PositionEmbeddingSine1D(
            num_pos_feats=hidden_channels // 2,
            temperature=10000,
            normalize=True,
        )

        self.visual_attr_net = nn.Sequential(
            nn.Linear(self.hidden_channels, self.hidden_channels),
            nn.ReLU(inplace=True),
            nn.Linear(self.hidden_channels, self.hidden_channels),
        )
        self.query_embed = nn.Embedding(num_queries, hidden_channels)

        self.mlp = MLP(hidden_channels * 2, hidden_channels, hidden_channels, 3)

    def forward(self, img_feat_input, text_feat, text_padding_mask, img_masks, pos_embed, spatial_modulate):
        query_embed_input = self.query_embed.weight.unsqueeze(0).repeat(text_feat.shape[0], 1, 1)
        attr_tokens = self.attr_tokens.unsqueeze(0).repeat(img_feat_input.shape[0], 1, 1)

        vis_attr, vis_token_attention = self.vis_attr_extract(
            query=attr_tokens,
            key=img_feat_input,
            value=img_feat_input,
            key_pos=pos_embed,
            key_padding_mask=img_masks.flatten(1).bool(),
            spatial_modulate=spatial_modulate,
            training=True,
        )
        vis_attr_tokens = self.visual_attr_net(vis_attr[0])
        # vis_attr_tokens = vis_attr[0]

        target = torch.zeros_like(query_embed_input)
        text_pos_embed = self.position_embedding_1d(text_feat).unsqueeze(0).repeat(text_feat.shape[0], 1, 1).cuda()
        query_embed, _ = self.text_guided_query_generation_transformer(
            query=target,
            key=text_feat,
            value=text_feat,
            key_pos=text_pos_embed,
            query_pos=query_embed_input,
            key_padding_mask=text_padding_mask.flatten(1).bool(),
        )

        text_feat_filter = torch.cat(
            list(
                map(
                    lambda feat, mask: torch.max(feat[mask, :], dim=0, keepdim=True)[0],
                    text_feat,
                    (1 - text_padding_mask).bool(),
                )
            )
        ).unsqueeze(1).repeat(1, self.num_queries, 1)  ##4,1,256

        query_embed = query_embed[0] + text_feat_filter

        query_final = self.mlp(torch.concat((vis_attr_tokens, query_embed), dim=-1))  ##{1,10,256}
        return query_final

class Spatial_Modulator(nn.Module):
    def __init__(self, num_queries, hidden_channels, scale_flat=400):
        super().__init__()
        self.hidden_channels = hidden_channels
        self.scale_flat = scale_flat
        self.num_queries = num_queries

        self.coarse_spatial = MultiheadAttention(
            embed_dim=hidden_channels,
            num_heads=8,
            batch_first=True,
        )

        spatial_modulator = torch.empty(num_queries,scale_flat)
        nn.init.normal_(spatial_modulator, mean=0, std=0.02)
        self.spatial_modulator = nn.Parameter(spatial_modulator)

        # self.spatial_modulator = nn.Embedding(self.num_queries, scale_flat)
        # self.token_score = nn.Linear(hidden_channels, 1)

        self.spatial_encode = nn.Conv2d(num_queries, num_queries, 1, bias=False)


    def atten_max_pool(self, atten, text_mask):
        text_mask = 1-text_mask
        atten_max_pool = torch.cat(
            list(
                map(
                    lambda feat, mask: torch.max(feat[mask, :], dim=0, keepdim=True)[0],
                    atten,
                    text_mask.bool(),
                )
            )
        )
        return atten_max_pool

    def atten_mean_pool(self, atten, text_mask):
        text_mask = 1 - text_mask
        mask = text_mask.bool()  # (B, T)
        mask_expanded = mask.unsqueeze(-1).expand_as(atten)
        masked_atten = atten * mask_expanded
        token_counts = mask.sum(dim=1).clamp(min=1)
        mean_pool = masked_atten.sum(dim=1) / token_counts.unsqueeze(-1)

        return mean_pool

    def min_max_normalization(self, attn_map):
        attn_min = attn_map.amin(dim=-1, keepdim=True)  # (b, n, 1, 1)
        attn_max = attn_map.amax(dim=-1, keepdim=True)  # (b, n, 1, 1)
        attn_norm = (attn_map - attn_min) / (attn_max - attn_min + 1e-6)
        return attn_norm

    def forward(self, simmap, img_masks):
        sim_spatial = simmap.flatten(2)
        spatial_modulator = self.spatial_modulator.unsqueeze(0).repeat(img_masks.shape[0], 1, 1)
        grounding_spatial = torch.softmax(spatial_modulator * sim_spatial, dim=-1)
        grounding_spatial = grounding_spatial.reshape(-1, self.num_queries, img_masks.shape[-1], img_masks.shape[-1])

        return sim_spatial, grounding_spatial



from .transformers.utils import FFN, TransformerLayerSequence
from typing import List
import copy

class BaseTransformerLayer(nn.Module):
    # TODO: add more tutorials about BaseTransformerLayer

    def __init__(
        self,
        attn_self: List[nn.Module],
        attn_cross: List[nn.Module],
        ffn: nn.Module,
        norm: nn.Module,
        operation_order: tuple = None,
    ):
        super(BaseTransformerLayer, self).__init__()
        assert set(operation_order).issubset({"self_attn", "norm", "cross_attn", "ffn"})

        # count attention nums
        num_attn = operation_order.count("self_attn") + operation_order.count("cross_attn")

        if isinstance(attn_self, nn.Module) and isinstance(attn_cross, nn.Module):
            attn = [copy.deepcopy(attn_self),copy.deepcopy(attn_cross)]

        self.num_attn = num_attn
        self.operation_order = operation_order
        self.pre_norm = operation_order[0] == "norm"
        self.attentions = nn.ModuleList()
        index = 0
        for operation_name in operation_order:
            # if operation_name in ["self_attn", "cross_attn"]:
            if operation_name == "self_attn":
                self.attentions.append(attn[index])
                index += 1
            if operation_name == "cross_attn":
                self.attentions.append(attn[index])
                index += 1

        self.embed_dim = self.attentions[0].embed_dim

        # count ffn nums
        self.ffns = nn.ModuleList()
        num_ffns = operation_order.count("ffn")
        for _ in range(num_ffns):
            self.ffns.append(copy.deepcopy(ffn))

        # count norm nums
        self.norms = nn.ModuleList()
        num_norms = operation_order.count("norm")
        for _ in range(num_norms):
            self.norms.append(copy.deepcopy(norm))

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor = None,
        value: torch.Tensor = None,
        query_pos: torch.Tensor = None,
        key_pos: torch.Tensor = None,
        attn_masks: List[torch.Tensor] = None,
        query_key_padding_mask: torch.Tensor = None,
        key_padding_mask: torch.Tensor = None,
        spatial_modulate = None,
        training =False,
        **kwargs,
    ):
        """Forward function for `BaseTransformerLayer`.

        **kwargs contains the specific arguments of attentions.

        Args:
            query (torch.Tensor): Query embeddings with shape
                `(num_query, bs, embed_dim)` or `(bs, num_query, embed_dim)`
                which should be specified follows the attention module used in
                `BaseTransformerLayer`.
            key (torch.Tensor): Key embeddings used in `Attention`.
            value (torch.Tensor): Value embeddings with the same shape as `key`.
            query_pos (torch.Tensor): The position embedding for `query`.
                Default: None.
            key_pos (torch.Tensor): The position embedding for `key`.
                Default: None.
            attn_masks (List[Tensor] | None): A list of 2D ByteTensor used
                in calculation the corresponding attention. The length of
                `attn_masks` should be equal to the number of `attention` in
                `operation_order`. Default: None.
            query_key_padding_mask (torch.Tensor): ByteTensor for `query`, with
                shape `(bs, num_query)`. Only used in `self_attn` layer.
                Defaults to None.
            key_padding_mask (torch.Tensor): ByteTensor for `key`, with
                shape `(bs, num_key)`. Default: None.
        """
        norm_index = 0
        attn_index = 0
        ffn_index = 0
        identity = query
        if attn_masks is None:
            attn_masks = [None for _ in range(self.num_attn)]
        elif isinstance(attn_masks, torch.Tensor):
            # attn_masks = [copy.deepcopy(attn_masks) for _ in range(self.num_attn)]
            attn_masks = [None, attn_masks.detach().clone()]
            warnings.warn(f"Use same attn_mask in all attentions in " f"{self.__class__.__name__} ")
        else:
            assert len(attn_masks) == self.num_attn, (
                f"The length of "
                f"attn_masks {len(attn_masks)} must be equal "
                f"to the number of attention in "
                f"operation_order {self.num_attn}"
            )

        for layer in self.operation_order:
            if layer == "self_attn":
                temp_key = temp_value = query
                query, decoder_attn_map = self.attentions[attn_index](
                    query,
                    temp_key,
                    temp_value,
                    identity if self.pre_norm else None,
                    query_pos=query_pos,
                    key_pos=query_pos,
                    attn_mask=attn_masks[attn_index],
                    key_padding_mask=query_key_padding_mask,
                    **kwargs,
                )
                attn_index += 1
                identity = query

            elif layer == "norm":
                query = self.norms[norm_index](query)
                norm_index += 1

            elif layer == "cross_attn":
                query, decoder_attn_map = self.attentions[attn_index](
                    query,
                    key,
                    value,
                    identity if self.pre_norm else None,
                    query_pos=query_pos,
                    key_pos=key_pos,
                    attn_mask=attn_masks[attn_index],
                    key_padding_mask=key_padding_mask,
                    spatial_modulate=spatial_modulate,
                    training = training,
                    **kwargs,
                )
                attn_map = decoder_attn_map
                attn_index += 1
                identity = query

            elif layer == "ffn":
                query = self.ffns[ffn_index](query, identity if self.pre_norm else None)
                ffn_index += 1

        return query, attn_map


class ModulateTransformerDecoder(TransformerLayerSequence):
    def __init__(
            self,
            embed_dim: int = 256,
            num_heads: int = 8,
            attn_dropout: float = 0.1,
            feedforward_dim: int = 2048,
            ffn_dropout: float = 0.1,
            num_layers: int = 6,
            post_norm: bool = True,
            batch_first: bool = False,
    ):
        super(ModulateTransformerDecoder, self).__init__(
            transformer_layers=BaseTransformerLayer(

                attn_self=MultiheadAttention(
                    embed_dim=embed_dim,
                    num_heads=num_heads,
                    attn_drop=attn_dropout,
                    batch_first=batch_first,
                ),
                attn_cross=MultiheadAttention_custom(
                    embed_dim=embed_dim,
                    num_heads=num_heads,
                    attn_drop=attn_dropout,
                    batch_first=batch_first,
                ),
                ffn=FFN(
                    embed_dim=embed_dim,
                    feedforward_dim=feedforward_dim,
                    ffn_drop=ffn_dropout,
                ),
                norm=nn.LayerNorm(
                    normalized_shape=embed_dim,
                ),
                operation_order=("self_attn", "norm", "cross_attn", "norm", "ffn", "norm"),
            ),
            num_layers=num_layers,
        )

        self.embed_dim = self.layers[0].embed_dim
        self.num_heads = num_heads

        if post_norm:
            self.post_norm_layer = nn.LayerNorm(self.embed_dim)
        else:
            self.post_norm_layer = None

    def forward(
            self,
            query,
            key,
            value,
            query_pos=None,
            key_pos=None,
            attn_masks=None,
            query_key_padding_mask=None,
            key_padding_mask=None,
            spatial_modulate=None,
            training=False,
            **kwargs,
    ):

        spatial_modulate = spatial_modulate.flatten(2).unsqueeze(1).repeat(1, self.num_heads, 1, 1).view(query.shape[0]*self.num_heads, spatial_modulate.shape[1], key.shape[1])
        for layer in self.layers:
            query, attn_map = layer(
                query,
                key,
                value,
                query_pos=query_pos,
                key_pos=key_pos,
                attn_masks=attn_masks,
                query_key_padding_mask=query_key_padding_mask,
                key_padding_mask=key_padding_mask,
                spatial_modulate =spatial_modulate,
                training=training,
                **kwargs,
            )

        if self.post_norm_layer is not None:
            query = self.post_norm_layer(query)[None]
        return query, [attn_map]


import torch
import torch.nn as nn
from torch.nn import functional as F
import math


class MultiheadAttention_custom(nn.Module):

    def __init__(
            self,
            embed_dim: int,
            num_heads: int,
            attn_drop: float = 0.0,
            proj_drop: float = 0.0,
            batch_first: bool = False,
            **kwargs,
    ):
        super(MultiheadAttention_custom, self).__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.batch_first = batch_first

        self.attn = MultiheadAttention_Bias(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=attn_drop,
        )

        self.proj_drop = nn.Dropout(proj_drop)

    def forward(
            self,
            query: torch.Tensor,
            key: Optional[torch.Tensor] = None,
            value: Optional[torch.Tensor] = None,
            identity: Optional[torch.Tensor] = None,
            query_pos: Optional[torch.Tensor] = None,
            key_pos: Optional[torch.Tensor] = None,
            attn_mask: Optional[torch.Tensor] = None,
            key_padding_mask: Optional[torch.Tensor] = None,
            spatial_modulate=None,
            training=False,
            **kwargs,
    ) -> torch.Tensor:
        if key is None:
            key = query
        if value is None:
            value = key
        if identity is None:
            identity = query
        if key_pos is None:
            if query_pos is not None:
                # use query_pos if key_pos is not available
                if query_pos.shape == key.shape:
                    key_pos = query_pos
                else:
                    warnings.warn(
                        f"position encoding of key is" f"missing in {self.__class__.__name__}."
                    )
        if query_pos is not None:
            query = query + query_pos
        if key_pos is not None:
            key = key + key_pos

        out, decoder_attn_map = self.attn(
            query=query,
            key=key,
            value=value,
            attn_mask=attn_mask,
            key_padding_mask=key_padding_mask,
            spatial_modulate = spatial_modulate,
            training=training,
        )

        return identity + self.proj_drop(out), decoder_attn_map


import torch
import torch.nn as nn
import torch.nn.functional as F

class MultiheadAttention_Bias(nn.Module):
    """
    完全自实现多头注意力，可加入 attention bias
    输入:
        query: (B, Lq, D)
        key:   (B, Lk, D)
        value: (B, Lk, D)
        atten_bias: (B, H, Lq, Lk) 或 None
    输出:
        out: (B, Lq, D)
        attn: (B, H, Lq, Lk)
    """

    def __init__(self, embed_dim=256, num_heads=8, dropout=0.0):
        super().__init__()
        assert embed_dim % num_heads == 0, "embed_dim 必须能整除 num_heads"

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.dropout = dropout

        # Linear projections for Q, K, V (B,L,D) -> (B,L,D)
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)

        # Output projection
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.average_attn_weights=True

    def forward(self, query, key, value, key_padding_mask=None, attn_mask=None, spatial_modulate=None, training=False):
        query, key, value = (x.transpose(1, 0) for x in (query, key, value))

        key_padding_mask = F._canonical_mask(
            mask=key_padding_mask,
            mask_name="key_padding_mask",
            other_type=F._none_or_dtype(attn_mask),
            other_name="attn_mask",
            target_type=query.dtype
        )

        attn_mask = F._canonical_mask(
            mask=attn_mask,
            mask_name="attn_mask",
            other_type=None,
            other_name="",
            target_type=query.dtype,
            check_other=False,
        )

        tgt_len, bsz, embed_dim = query.shape
        src_len, _, _ = key.shape

        # ===== 1. Linear projection =====
        # B,L,D -> B,L,D
        Q = self.q_proj(query)
        K = self.k_proj(key)
        V = self.v_proj(value)

        # ===== 2. Split heads =====
        # B,L,D -> B,H,L,Dh -> B,H,Dh,L (for Q), B,H,L,Dh(for K,V)
        Q = Q.view(tgt_len, bsz * self.num_heads, self.head_dim).transpose(0, 1)
        K = K.view(K.shape[0], bsz * self.num_heads, self.head_dim).transpose(0, 1)
        V = V.view(V.shape[0], bsz * self.num_heads, self.head_dim).transpose(0, 1)
        src_len = K.size(1)
        if key_padding_mask is not None:
            assert key_padding_mask.shape == (bsz, src_len), \
                f"expecting key_padding_mask shape of {(bsz, src_len)}, but got {key_padding_mask.shape}"
            key_padding_mask = key_padding_mask.view(bsz, 1, 1, src_len). \
                expand(-1, self.num_heads, -1, -1).reshape(bsz * self.num_heads, 1, src_len)
            if attn_mask is None:
                attn_mask = key_padding_mask
            else:
                attn_mask = attn_mask + key_padding_mask

        # ===== 3. Scaled Dot-Product Attention =====
        # attn_scores: (B,H,Lq,Lk)
        B, Nt, E = Q.shape
        q_scaled = Q / math.sqrt(E)

        if attn_mask is not None:
            attn_output_weights = torch.baddbmm(attn_mask, q_scaled, K.transpose(-2, -1))
        else:
            attn_output_weights = torch.bmm(q_scaled, K.transpose(-2, -1))
        attn_output_weights = F.softmax(attn_output_weights, dim=-1)

        if spatial_modulate is not None:
            # ensure compatible shape
            atten_bias = spatial_modulate.to(attn_output_weights.device)
            attn_output_weights = attn_output_weights + atten_bias
            # attn_output_weights = torch.cat([attn_output_weights[:, :-1, :] + atten_bias, attn_output_weights[:,-1,:].unsqueeze(1)], dim=1)

        if not training:
            dropout_p = 0.0
        else:
            dropout_p = self.dropout

        attn_output_weights = F.dropout(attn_output_weights, p=dropout_p)

        attn_output = torch.bmm(attn_output_weights, V)

        attn_output = attn_output.transpose(0, 1).contiguous().view(tgt_len * bsz, embed_dim)
        attn_output = self.out_proj(attn_output)
        attn_output = attn_output.view(tgt_len, bsz, attn_output.size(1)).transpose(1,0)

        # optionally average attention weights over heads
        attn_output_weights = attn_output_weights.view(bsz, self.num_heads, tgt_len, src_len)
        if self.average_attn_weights:
            attn_output_weights = attn_output_weights.mean(dim=1)

        return attn_output, attn_output_weights


class Count_keypoint_density_proj(nn.Module):
    def __init__(self, hidden_channels,norm_cfg=dict(type="LN2d", requires_grad=True),conv_cfg=None,
        act_cfg=None):
        super(Count_keypoint_density_proj, self).__init__()
        self.attn_weight = nn.Parameter(torch.ones(1, 1, 20, 20))
        self.attn_bias = nn.Parameter(torch.zeros(1, 1, 20, 20))

        in_channels = [hidden_channels+1,hidden_channels,hidden_channels//2]
        out_channels = [hidden_channels,hidden_channels//2,hidden_channels//4]

        self.proj_conv = nn.ModuleList()
        for i in range(len(in_channels)):
            l_conv = ConvModule(
                in_channels[i], out_channels[i], 1, conv_cfg=conv_cfg, norm_cfg=norm_cfg, act_cfg=act_cfg, inplace=False
            )
            self.proj_conv.append(l_conv)
        # self.decode_out = nn.Conv2d(out_channels[-1], 1, kernel_size=1)
        self.decode_out = nn.Sequential(
            nn.Conv2d(out_channels[-1], out_channels[-1], kernel_size=1),
            nn.GroupNorm(8, out_channels[-1]),
            nn.GELU(),
            nn.Conv2d(out_channels[-1], 1, kernel_size=1),
        )

    def forward(self, img_feat, simmap):
        B, _, H, W = simmap.shape
        affine_simmap = self.attn_weight.expand(B, -1, -1, -1) * simmap + self.attn_bias.expand(B, -1, -1,-1)  ##4,1,20,20
        x = torch.cat([img_feat, affine_simmap], dim=1)  # 4,257,20,20
        for i, lateral_conv in enumerate(self.proj_conv):
            x = lateral_conv(x)
        out = self.decode_out(x)
        return x, out

