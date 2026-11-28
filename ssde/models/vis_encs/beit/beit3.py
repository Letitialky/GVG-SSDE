# --------------------------------------------------------
# Image as a Foreign Language: BEiT Pretraining for Vision and Vision-Language Tasks (https://arxiv.org/abs/2208.10442)
# Github source: https://github.com/microsoft/unilm/tree/master/beit3
# Copyright (c) 2023 Microsoft
# Licensed under The MIT License [see LICENSE for details]
# --------------------------------------------------------'

import torch
import torch.nn as nn
from .modeling_utils import BEiT3Wrapper, _get_base_config, _get_large_config
from ssde.models import VIS_ENCODERS
from .utils import load_state_dict


class Pooler(nn.Module):
    def __init__(self, input_features, output_features, norm_layer):
        super().__init__()
        self.norm = norm_layer(input_features)
        self.dense = nn.Linear(input_features, output_features)
        self.activation = nn.Tanh()

    def forward(self, x):
        cls_rep = x[:, 0, :]
        cls_rep = self.norm(cls_rep)
        pooled_output = self.dense(cls_rep)
        pooled_output = self.activation(pooled_output)
        return pooled_output


@VIS_ENCODERS.register_module()
class BEIT3(BEiT3Wrapper):
    def __init__(
        self,
        img_size=384,
        patch_size=32,
        vit_type="base",
        drop_path_rate=0.1,
        vocab_size=64010,
        norm_layer=nn.LayerNorm,
        freeze_layer=-1,
        vision_embed_proj_interpolate=False,
        pretrain="",
        num_queries=1,
        hidden_channels=256,
    ):
        if vit_type == "base":
            args = _get_base_config(
                img_size=img_size,
                patch_size=patch_size,
                drop_path_rate=drop_path_rate,
                vocab_size=vocab_size,
            )
        elif vit_type == "large":
            args = _get_large_config(
                img_size=img_size,
                patch_size=patch_size,
                rop_path_rate=drop_path_rate,
                vocab_size=vocab_size,
            )
        else:
            raise TypeError("please select the <vit_type> from ['base','large']")

        args.num_queries = num_queries
        args.hidden_channels = hidden_channels

        super(BEIT3, self).__init__(args=args) ##goto instancevg/models/vis_encs/beit/modeling_utils.py line75
        embed_dim = args.encoder_embed_dim ##1024
        # self.pooler = Pooler(
        #     input_features=embed_dim,
        #     output_features=embed_dim,
        #     norm_layer=norm_layer,
        # )
        # self.pooler.apply(self._init_weights)
        self.hidden_size = embed_dim
        self.vision_embed_proj_interpolate = vision_embed_proj_interpolate ##fasle
        # load pretrain checkpoint
        if isinstance(pretrain, str):
            self.load_model_and_may_interpolate(pretrain) ##goto line95
        # freeze the encoder
        if freeze_layer >= 0:
            self.frozen_stages = (
                freeze_layer if freeze_layer <= len(self.beit3.encoder.layers) else len(self.beit3.encoder.layers)
            )
            self._freeze_stages()



    def _freeze_stages(self):
        if self.frozen_stages >= 0:
            # self.beit3.text_embed.eval()
            # self.beit3.vision_embed.eval()
            # for param in self.beit3.text_embed.parameters():
            #     param.requires_grad = False
            # for param in self.beit3.vision_embed.parameters():
            #     param.requires_grad = False
            for i in range(1, self.frozen_stages + 1):
                m = self.beit3.encoder.layers[i - 1]
                m.eval()
                for param in m.parameters():
                    param.requires_grad = False

    def load_model_and_may_interpolate(self, ckpt_path, model_key="model|module", model_prefix=""):
        if ckpt_path.startswith("https"):
            checkpoint = torch.hub.load_state_dict_from_url(ckpt_path, map_location="cpu", check_hash=True)
        else:
            checkpoint = torch.load(ckpt_path, map_location="cpu")

        print("Load ckpt from %s" % ckpt_path)
        checkpoint_model = None
        for model_key in model_key.split("|"):
            if model_key in checkpoint:
                checkpoint_model = checkpoint[model_key]
                print("Load state_dict by model_key = %s" % model_key)
                break

        if checkpoint_model is None:
            checkpoint_model = checkpoint

        state_dict = self.state_dict()
        for k in ["head.weight", "head.bias"]:
            if k in checkpoint_model and checkpoint_model[k].shape != state_dict[k].shape:
                print(f"Removing key {k} from pretrained checkpoint")
                del checkpoint_model[k]

        # interpolate position embedding
        for pos_embed_key in (
            "vision_pos_embed",
            "pos_embed",
            "beit3.encoder.embed_positions.A.weight",
        ):
            if pos_embed_key in checkpoint_model:
                pos_embed_checkpoint = checkpoint_model[pos_embed_key]
                embedding_size = pos_embed_checkpoint.shape[-1] ##1024
                if pos_embed_key == "beit3.encoder.embed_positions.A.weight":
                    # being consistent with Fairseq, which starts from 2 for position embedding
                    torchscale_model = True
                    num_patches = self.beit3.vision_embed.num_patches ##400
                    num_extra_tokens = self.beit3.vision_embed.num_position_embeddings() + 2 - num_patches ##401+2-400=3
                else:
                    torchscale_model = False
                    num_patches = self.patch_embed.num_patches
                    num_extra_tokens = getattr(self, pos_embed_key).shape[-2] - num_patches
                # height (== width) for the checkpoint position embedding
                orig_size = int((pos_embed_checkpoint.shape[-2] - num_extra_tokens) ** 0.5) ##(199-3)开根=14
                # height (== width) for the new position embedding
                new_size = int(num_patches**0.5)##400开根20
                # class_token and dist_token are kept unchanged
                if orig_size != new_size:
                    print("Position interpolate from %dx%d to %dx%d" % (orig_size, orig_size, new_size, new_size))
                    if torchscale_model:
                        extra_tokens = pos_embed_checkpoint[:num_extra_tokens].unsqueeze(0)##{3,1024}-->{1,3,1024}
                        # only the position tokens are interpolated
                        pos_tokens = pos_embed_checkpoint[num_extra_tokens:] ##前3个token是cls和开始、结束标记，后面的是14x14的位置编码
                    else:
                        extra_tokens = pos_embed_checkpoint[:, :num_extra_tokens]
                        # only the position tokens are interpolated
                        pos_tokens = pos_embed_checkpoint[:, num_extra_tokens:]
                    pos_tokens = (
                        pos_tokens.reshape(-1, orig_size, orig_size, embedding_size).permute(0, 3, 1, 2).float()
                    ) ##{Tensor(1,1024,14,14}
                    pos_tokens = torch.nn.functional.interpolate(
                        pos_tokens,
                        size=(new_size, new_size), ##20
                        mode="bicubic",
                        align_corners=False,
                    ) ##因为设置的patchsize为16,需要原先预训练权重中的位置编码插值得到新编码 {Tensor(1,1024,20,20}
                    pos_tokens = pos_tokens.permute(0, 2, 3, 1).flatten(1, 2) ##{Tensor(1,400,1024)}
                    new_pos_embed = torch.cat((extra_tokens, pos_tokens), dim=1) ##{1,403,1024}
                    if torchscale_model:
                        new_pos_embed = new_pos_embed.squeeze(0) ##{403,1024}
                    checkpoint_model[pos_embed_key] = new_pos_embed

        if (
            checkpoint_model["beit3.vision_embed.proj.weight"].shape != self.beit3.vision_embed.proj.weight.shape
        ) and self.vision_embed_proj_interpolate:
            vision_embed_proj_weight = checkpoint_model["beit3.vision_embed.proj.weight"]
            new_size = self.beit3.vision_embed.proj.weight.shape[-2:]
            vision_embed_proj_weight = torch.nn.functional.interpolate(
                vision_embed_proj_weight.float(),
                size=new_size,
                mode="bicubic",
                align_corners=False,
            )
            checkpoint_model["beit3.vision_embed.proj.weight"] = vision_embed_proj_weight

        load_state_dict(self, checkpoint_model, prefix=model_prefix) ##goto instancevg/models/vis_encs/beit/utils.py  修改位置编码的预训练权重

    def forward(self, image, question, padding_mask, **kwargs): ##image:{tensor(1,3,320,320)},question:{Tensor:(1,50)}(expression的token表示)，pad_mask:{Tensor(1,50)}
        outputs = self.beit3(
            textual_tokens=question,
            visual_tokens=image,
            text_padding_position=padding_mask,
        ) ##goto /home/lky2025/lkyexp/InstanceVG-main/instancevg/models/vis_encs/beit/beit3_base.py
        x = outputs["encoder_out"] ##{Tensor(1,451,768)}  {4,421,1024}
        mme_hid_feature = outputs["multi_features"]
        cls_feat, img_feat, text_feat = x[:, 0], x[:, 1: -question.shape[-1]], x[:, -question.shape[ -1]:]  ##从第二维划分，第1个到倒数前50个是图像特征，最后50个是文本特征   {4.1024} {4,400,1024} {4,20,1024}
        return img_feat, text_feat, cls_feat, mme_hid_feature   ##{Tensor(1,400,768)},{Tensor(1,50,768)},{Tensor(1,768)}
        # return img_feat, text_feat, img_cls_feat, txt_cls_feat, mme_hid_feature   ##{Tensor(1,400,768)},{Tensor(1,50,768)},{Tensor(1,768)}
