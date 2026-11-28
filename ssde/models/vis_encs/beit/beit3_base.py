# Copyright (c) 2022 Microsoft
# Licensed under The MIT License [see LICENSE for details]

import torch
import torch.nn as nn

# from torchscale.architecture.encoder import Encoder
from .multiway_encoder import Encoder
from torchscale.component.embedding import (
    PositionalEmbedding,
    TextEmbedding,
    VisionEmbedding,
)
from torchscale.component.multiway_network import MutliwayEmbedding


class BEiT3(nn.Module):
    def __init__(self, args, **kwargs):
        super().__init__()
        self.args = args
        assert args.multiway
        assert args.vocab_size > 0
        assert not args.share_encoder_input_output_embed
        self.text_embed = TextEmbedding(args.vocab_size, args.encoder_embed_dim)
        self.vision_embed = VisionEmbedding(
            args.img_size,
            args.patch_size,
            args.in_chans,
            args.encoder_embed_dim,
            contain_mask_token=True,
            prepend_cls_token=True,
        )
        # being consistent with Fairseq, which starts from 2 for position embedding
        embed_positions = MutliwayEmbedding(
            modules=[
                PositionalEmbedding(self.vision_embed.num_position_embeddings() + 2, args.encoder_embed_dim),
                PositionalEmbedding(args.max_source_positions, args.encoder_embed_dim),
            ],
            dim=1,
        )
        self.encoder = Encoder( ##goto instancevg/models/vis_encs/beit/multiway_encoder.py line262
            args,
            embed_tokens=None,
            embed_positions=embed_positions,
            output_projection=None,
            is_encoder_decoder=False,
        )

        # self.text_cls_token = nn.Parameter(torch.zeros(1, 1, args.encoder_embed_dim))

    def forward(
        self,
        textual_tokens=None, ##expression的token {Tensor:(1,50)}
        visual_tokens=None, ##{Tensor(1,3,320,320)}
        text_padding_position=None, ##{Tensor(1,50)}
        # noun_text_attention_mask=None,
        attn_mask=None,
        vision_masked_position=None,
        incremental_state=None,
        positions=None,
    ):
        assert textual_tokens is not None or visual_tokens is not None

        if textual_tokens is None:
            x = self.vision_embed(visual_tokens, vision_masked_position)
            encoder_padding_mask = None
            multiway_split_position = -1
        elif visual_tokens is None:
            x = self.text_embed(textual_tokens)
            encoder_padding_mask = text_padding_position
            multiway_split_position = 0
        else:
            x1 = self.vision_embed(visual_tokens, vision_masked_position) ##{Tensor(1,401,768)}  {4,401,1024}
            multiway_split_position = x1.size(1)##401
            x2 = self.text_embed(textual_tokens) ##{Tensor(1,50,768)}  {4,20,1024}
            x = torch.cat([x1, x2], dim=1)##{Tensor(1,451,768)}  {4,421,1024}

            if text_padding_position is not None:
                encoder_padding_mask = torch.cat(
                    [
                        torch.zeros(x1.shape[:-1]).to(x1.device).bool(), ##{1,401}
                        text_padding_position,
                    ],
                    dim=1,
                )##{Tensor(1,451)} {1,421}因为x是图像和文本拼接，制作图像和文本拼接的mask，其中图像部分不需要mask全为0,文本部分有token为0,没token位置为1
            else:
                encoder_padding_mask = None

        encoder_out = self.encoder( ##goto torchscale.py line127
            src_tokens=None,
            encoder_padding_mask=encoder_padding_mask, ##{4,421}
            attn_mask=attn_mask,##none
            return_all_hiddens=False,
            token_embeddings=x,  ##{4,421}
            multiway_split_position=multiway_split_position,##401
            incremental_state=incremental_state,##none
            positions=positions,##none
            text_atten_mask = text_padding_position,
        ) ##dict_keys(['encoder_out', 'encoder_embedding', 'encoder_padding_mask', 'encoder_states', 'l_aux'])  {Tensor(1,451,768)},{Tensor(1,451,768)},{Tensor(1,451)},{list:0)},{list:12:None}
        encoder_out["multiway_split_position"] = multiway_split_position

        return encoder_out
