import torch
from torch import nn
from torch.nn import functional as F
import torch
from ssde.core.criterion.criterion import SetCriterion
from ssde.core.matcher import HungarianMatcher
from ssde.layers.box_ops import box_cxcywh_to_xyxy, box_xyxy_to_cxcywh
from ssde.layers.mlp import MLP
from ssde.layers.position_embedding import (
    PositionEmbeddingSine,
    PositionEmbeddingSine1D,
)
from ssde.models import HEADS
import pycocotools.mask as maskUtils
import numpy as np
from scipy.ndimage import label

from ssde.models.heads.transformers.deformable_transformer import (
    DeformableDetrTransformer,
    DeformableDetrTransformerDecoder,
    inverse_sigmoid,
)
from .modules import BoxSegAttention, BoxSegPooler, SegBranch, BoxBranch, QueryAugment
from .unet_head import SimpleFPN, SimpleDecoding, UnetDecoder,SimpleFPN_multi
from .projection import Projector
from ssde.models.losses.segloss import refer_ce_loss, part_seg_loss, seg_loss

import cv2
from ssde.models.heads.module import (Spatial_Modulator, ModulateTransformerDecoder, Count_keypoint_density_proj,
                                      Vis_Attr_Query_Enhance)


class DETRLoss(nn.Module):
    def __init__(
        self,
        criterion={"loss_class": 1.0, "loss_bbox": 5.0, "loss_giou": 2.0},
        matcher={"cost_class": 1.0, "cost_bbox": 5.0, "cost_giou": 2.0},
        aux_loss=True,
        num_classes=1,
    ):
        super(DETRLoss, self).__init__()
        self.aux_loss = aux_loss
        self.matcher = HungarianMatcher(
            cost_class=matcher["cost_class"],
            cost_bbox=matcher["cost_bbox"],
            cost_giou=matcher["cost_giou"],
            cost_class_type="ce_cost",
        )
        self.criterion = SetCriterion(
            num_classes=num_classes,
            matcher=self.matcher,
            weight_dict={
                "loss_class": criterion["loss_class"],
                "loss_bbox": criterion["loss_bbox"],
                "loss_giou": criterion["loss_giou"],
            },
            loss_class_type="ce_loss",
            eos_coef=0.1,
        )

    def _set_aux_loss(self, outputs_class, outputs_coord):
        # this is a workaround to make torchscript happy, as torchscript
        # doesn't support dictionary with non-homogeneous values, such
        # as a dict having both a Tensor and a list.
        return [
            {
                "pred_logits": a,
                "pred_boxes": b,
            }
            for a, b in zip(outputs_class[:-1], outputs_coord[:-1])
        ]

    def forward(self, output_class, output_coord, targets):
        output = {
            "pred_logits": output_class[-1],
            "pred_boxes": output_coord[-1],
        }
        if self.aux_loss:
            output["aux_outputs"] = self._set_aux_loss(output_class, output_coord)
        loss_dict, indices = self.criterion(output, targets, return_indices=True)
        weight_dict = self.criterion.weight_dict # {'loss_bbox': 5.0, 'loss_class': 1.0, 'loss_giou': 2.0}
        for k in loss_dict.keys():
            if k in weight_dict:
                loss_dict[k] *= weight_dict[k]
        return loss_dict, indices


@HEADS.register_module()
class UniGRefDeformableHead(nn.Module):
    def __init__(
        self,
        input_channels=768,
        hidden_channels=256,
        loss_weight={"mask": 1.0, "bbox": 0.025, "cons": 0.0},
        num_queries=10,
        detr_loss={},
    ):
        super(UniGRefDeformableHead, self).__init__()
        self.patch_size = 16
        self.num_queries=num_queries
        self.seg_branch = SegBranch(hidden_channels, upsample_rate=1)
        if "aux" in loss_weight["mask"]:
            self.seg_branch_aux_list = nn.ModuleList(
                [SegBranch(hidden_channels // 4 * (2**i), upsample_rate=1) for i in range(4)]
            )
        self.nt_embed = MLP(
            input_dim=hidden_channels,
            hidden_dim=hidden_channels,
            output_dim=2,
            num_layers=3,
        )

        self.class_embed = nn.Linear(hidden_channels, 1 + 1)
        self.bbox_embed = MLP(
            input_dim=hidden_channels,
            hidden_dim=hidden_channels,
            output_dim=4,
            num_layers=3,
        )

        self.mask_embed = MLP(input_dim=hidden_channels, hidden_dim=hidden_channels, output_dim=hidden_channels, num_layers=3)

        self.count_embed = MLP(
            input_dim=hidden_channels,
            hidden_dim=hidden_channels,
            output_dim=4,
            num_layers=3,
        )

        self.loss_weight = loss_weight

        self.lan_embedding = nn.Linear(input_channels, hidden_channels, bias=False)
        self.img_embedding = nn.Conv2d(input_channels, hidden_channels, kernel_size=1, bias=False)

        self.query_embed = nn.Embedding(self.num_queries, hidden_channels)

        self.mme_mid_1_embedding = nn.Conv2d(input_channels, hidden_channels, kernel_size=1, bias=False)
        self.mme_mid_2_embedding = nn.Conv2d(input_channels, hidden_channels, kernel_size=1, bias=False)

        # self.neck = SimpleFPN(
        self.neck = SimpleFPN_multi(
            backbone_channel=hidden_channels,
            in_channels=[
                hidden_channels // 4,
                hidden_channels // 2,
                hidden_channels,
                hidden_channels,
            ],
            out_channels=[
                hidden_channels,
                hidden_channels,
                hidden_channels,
                hidden_channels,
            ],
            num_outs=4,
        )
        self.unet_decoder = UnetDecoder(hidden_channels, 1)

        self.proj_pixel_level_cons = Projector(
            word_dim=hidden_channels,
            in_dim=hidden_channels,
            hidden_dim=hidden_channels // 2,
            kernel_size=1,
        )
        self.detrloss = DETRLoss(
            aux_loss=True,
            criterion=detr_loss["criterion"],
            matcher=detr_loss["matcher"],
            num_classes=1,
        )
        self.decoder_transformer = DeformableDetrTransformer(
            encoder=None,
            decoder=DeformableDetrTransformerDecoder(
                embed_dim=256,
                num_heads=8,
                feedforward_dim=1024,
                attn_dropout=0.1,
                ffn_dropout=0.1,
                num_layers=3,
                return_intermediate=True,
                num_feature_levels=4,
            ),
            only_decoder=True,
        )
        nn.init.constant_(self.bbox_embed.layers[-1].bias.data[2:], -2.0)
        num_pred = self.decoder_transformer.decoder.num_layers ##3
        self.class_embed = nn.ModuleList([self.class_embed for _ in range(num_pred)])
        self.bbox_embed = nn.ModuleList([self.bbox_embed for _ in range(num_pred)])

        self.position_embedding = PositionEmbeddingSine(
            num_pos_feats=hidden_channels // 2,
            temperature=10000,
            normalize=True,
        )

        self.query_generation = Vis_Attr_Query_Enhance(num_queries, hidden_channels)

        self.spatial_modulate = Spatial_Modulator(num_queries, hidden_channels, scale_flat=400)

        self.simmap_decode = nn.Conv2d(1, 1, kernel_size=1)


        self.Count_keypoint_density_proj = Count_keypoint_density_proj(hidden_channels)

        self.query_pos = nn.Embedding(num_queries, hidden_channels)

    def prepare_targets(self, targets, mask_parts, img_metas):
        new_targets = []
        is_empty = []
        #count = []
        for target_bbox, mask_part, img_meta in zip(targets, mask_parts, img_metas):
            h, w = img_meta["img_shape"][:2]
            image_size_xyxy = torch.as_tensor([w, h, w, h], dtype=torch.float, device=target_bbox.device)
            if img_meta["empty"]:
                target_bbox = torch.zeros((0, 4), device=target_bbox.device)
            else:
                target_bbox = target_bbox.reshape(-1, 4)
            gt_classes = torch.zeros(target_bbox.shape[0], device=target_bbox.device).long()
            is_empty.append(int(img_meta["empty"]))
            gt_boxes = target_bbox.float() / image_size_xyxy
            gt_boxes = box_xyxy_to_cxcywh(gt_boxes)
            new_targets.append({"labels": gt_classes, "boxes": gt_boxes, "masks": mask_part})
        is_empty = torch.tensor(is_empty, device=target_bbox.device).long()

        return new_targets, is_empty


    def x_mask_pos_enc(self, x, img_shape):
        batch_size = x.size(0)
        input_img_h, input_img_w = img_shape
        x_mask = x.new_ones((batch_size, input_img_h, input_img_w))
        for img_id in range(batch_size):
            img_h, img_w = img_shape
            x_mask[img_id, :img_h, :img_w] = 0

        x_mask = F.interpolate(x_mask.unsqueeze(1), size=x.size()[-2:]).to(torch.bool).squeeze(1)
        x_pos_embeds = self.position_embedding(x_mask)
        return x_mask, x_pos_embeds



    def atten_mean_pool(self, atten, text_mask):
        text_mask = 1 - text_mask
        mask = text_mask.bool()
        mask_expanded = mask.unsqueeze(-1).expand_as(atten)
        masked_atten = atten * mask_expanded

        token_counts = mask.sum(dim=1).clamp(min=1)
        mean_pool = masked_atten.sum(dim=1) / token_counts.unsqueeze(-1)
        return mean_pool


    def img_lan_sim_mean_point(self, image_features, text_features, text_mask):
        image_features = image_features.clone()
        text_features = text_features.clone()
        img_lan_sim = text_features @ image_features.transpose(2, 1)

        img_lan_sim_pool = self.atten_mean_pool(img_lan_sim, text_mask).reshape(-1, 20, 20).unsqueeze(1)

        simmap = self.simmap_decode(img_lan_sim_pool)

        return img_lan_sim_pool, simmap


    def forward_train(self, x, mme_hid_feature, targets, lan_feat=None, lan_mask=None, img=None):
        device = x.device
        extra_dict = {}
        target_mask = torch.from_numpy(
            np.concatenate([maskUtils.decode(target)[None] for target in targets["mask"]])
        ).to(device)
        target_mask_parts = []
        for mask_part in targets["mask_parts"]:
            if not mask_part:
                mask_list = np.zeros((0, img.shape[2], img.shape[3]), dtype=np.uint8)
            else:
                mask_list = np.concatenate([maskUtils.decode(single_mask)[None] for single_mask in mask_part])
            target_mask_parts.append(mask_list)
        img_metas = targets["img_metas"]

        target_count_density = torch.from_numpy(
            np.concatenate([target for target in targets["keypoint"]])
        ).to(device)

        B, _, H, W = img.shape
        mme_hid_feats = [x[:, 1: -lan_mask.shape[-1]] for x in mme_hid_feature]
        mme_hid_feat = [i.transpose(-1, -2).reshape(B, -1, H // self.patch_size, W // self.patch_size) for i in
                        mme_hid_feats]

        # all feats embedding to hidden_channels
        mme_mid_1_feat = self.mme_mid_1_embedding(mme_hid_feat[0])
        mme_mid_2_feat = self.mme_mid_2_embedding(mme_hid_feat[1])
        img_feat = self.img_embedding(x)
        lan_feat = self.lan_embedding(lan_feat)

        # ! neck
        x_c1, x_c2, x_c3, x_c4 = self.neck(mme_mid_1_feat, mme_mid_2_feat, img_feat)
        multi_level_feats = [x_c1, x_c2, x_c3, x_c4]
        multi_level_masks = []
        multi_level_position_embeddings = []
        for feat in [x_c1, x_c2, x_c3, x_c4]:
            img_masks, pos_embed = self.x_mask_pos_enc(feat, feat.shape[-2:])
            multi_level_masks.append(img_masks.to(torch.bool))
            multi_level_position_embeddings.append(pos_embed)

        #base_query
        # query = self.query_embed.weight.unsqueeze(0).repeat(img_feat.shape[0], 1, 1)

        #query_attribute
        img_feat_input = img_feat.flatten(2).permute(0, 2, 1)
        img_masks, pos_embed = self.x_mask_pos_enc(img_feat, img_feat.shape[-2:])
        pos_embed = pos_embed.flatten(2).permute(0, 2, 1)

        #spatial
        sim_map, simmap_decode = self.img_lan_sim_mean_point(img_feat_input, lan_feat, lan_mask)
        coarse_spatial, spatial_modulate = self.spatial_modulate(simmap_decode, img_masks)
        query = self.query_generation(img_feat_input, lan_feat, lan_mask, img_masks, pos_embed, spatial_modulate)

        #key_point_map
        keypoint_map, keypoint_map_decode = self.Count_keypoint_density_proj(img_feat, simmap_decode)  # 4,1,20,20

        # ! decoder
        (
            inter_states,
            init_reference,
            inter_references,
            enc_outputs_class,
            enc_outputs_coord_unact,
        ) = self.decoder_transformer(
            multi_level_feats,
            multi_level_masks,
            multi_level_position_embeddings,
            query,
            self.query_pos.weight.unsqueeze(0).repeat(lan_feat.shape[0], 1, 1),
        )  # (B, N, C)

        # Calculate output coordinates and classes.
        outputs_classes = []
        outputs_coords = []
        for lvl in range(inter_states.shape[0]): ##0-2
            if lvl == 0:
                reference = init_reference
            else:
                reference = inter_references[lvl - 1]
            # reference = reference_point
            reference = inverse_sigmoid(reference)
            outputs_class = self.class_embed[lvl](inter_states[lvl])
            tmp = self.bbox_embed[lvl](inter_states[lvl])
            if reference.shape[-1] == 4:
                tmp += reference
            else:
                assert reference.shape[-1] == 2
                tmp[..., :2] += reference
            outputs_coord = tmp.sigmoid()
            outputs_classes.append(outputs_class)
            outputs_coords.append(outputs_coord)
        outputs_class = torch.stack(outputs_classes)
        # tensor shape: [num_decoder_layers, bs, num_query, num_classes]
        outputs_coord = torch.stack(outputs_coords)
        # tensor shape: [num_decoder_layers, bs, num_query, 4]
        outputs_mask_embed = self.mask_embed(inter_states[-1])

        # ! segmentaton branch
        pred_mask = self.unet_decoder(x_c4, x_c3, x_c2, x_c1)  # (B, C, H, W)
        all_mask = torch.einsum("bqc,bchw->bqhw", outputs_mask_embed, pred_mask)  # (B, N, H, W)
        pred_seg = self.seg_branch(pred_mask)  # (B, 1, H, W)
        nt_label = self.nt_embed(pred_mask.flatten(2).transpose(1, 2)).mean(1)  # (B, 2)

        all_mask = F.interpolate(all_mask, size=img.shape[-2:], mode="bilinear", align_corners=True)
        pred_seg = F.interpolate(pred_seg, size=img.shape[-2:], mode="bilinear", align_corners=True)

        # prepare the target fot detection
        target_gt, is_empty = self.prepare_targets(targets["bbox"], target_mask_parts, img_metas)
        # ! detr loss
        det_loss_dict, indices = self.detrloss(outputs_class, outputs_coord, target_gt)
        loss_det = sum(det_loss_dict.values()) * self.loss_weight["bbox"]
        # ! part seg loss
        loss_part_mask = part_seg_loss(all_mask, target_mask_parts, indices, self.loss_weight["mask"])
        # ! seg loss
        loss_mask = seg_loss(pred_seg, target_mask, self.loss_weight["mask"])
        loss_mask_nt = (
                refer_ce_loss(nt_label, is_empty, torch.FloatTensor([0.9, 1.1]).to(nt_label))
                * self.loss_weight["mask"]["nt"]
        )
        # ! coarse-stage seg loss
        attn_map_target = F.interpolate(target_mask.unsqueeze(1), size=img_feat.shape[-2:], mode="nearest")

        loss_attnmapmask = (
                seg_loss(simmap_decode, attn_map_target.squeeze(1), self.loss_weight["mask"]) * 0.1
        )

        gt_count_density = F.interpolate(target_count_density.unsqueeze(1), size=keypoint_map.shape[-2:],
                                         mode="nearest")
        loss_count_density = (
                seg_loss(keypoint_map_decode, gt_count_density.squeeze(1), self.loss_weight["mask"]) * 0.1
        )

        # ! aux loss
        aux_loss = torch.zeros(1, device=loss_mask.device)
        if "aux" in self.loss_weight["mask"]:
            for ind, x_ in enumerate([x_c1, x_c2, x_c3]):
                x_ = self.seg_branch_aux_list[ind](x_)
                x_pred = F.interpolate(x_, size=img.shape[-2:], mode="bilinear", align_corners=True)
                aux_loss += seg_loss(x_pred, target_mask, self.loss_weight["mask"]) * self.loss_weight["mask"]["aux"]

        loss_dict = {
            "loss_mask": loss_part_mask + loss_mask + aux_loss + loss_attnmapmask + loss_count_density,
            "loss_det": loss_det,
            "loss_label_nt": loss_mask_nt,
        }
        pred_dict = {
            "pred_mask": all_mask.detach(),
            "pred_global_mask": pred_seg.detach(),
            "pred_class": outputs_class[-1].detach(),
            "pred_bbox": outputs_coord[-1].detach(),
            "nt_label": nt_label.detach(),
        }
        return loss_dict, pred_dict, extra_dict

    def forward_test(self, x, mme_hid_feature, lan_feat=None, lan_mask=None, img=None, filename=None, expression=None, targets=None, sampleid=None):
        # all feats embedding to hidden_channels
        extra_dict = {}

        B, _, H, W = img.shape
        mme_hid_feats = [x[:, 1: -lan_mask.shape[-1]] for x in mme_hid_feature]
        mme_hid_feat = [i.transpose(-1, -2).reshape(B, -1, H // self.patch_size, W // self.patch_size) for i in
                        mme_hid_feats]

        mme_mid_1_feat = self.mme_mid_1_embedding(mme_hid_feat[0])
        mme_mid_2_feat = self.mme_mid_2_embedding(mme_hid_feat[1])

        img_feat = self.img_embedding(x)
        lan_feat = self.lan_embedding(lan_feat)

        # ! neck
        x_c1, x_c2, x_c3, x_c4 = self.neck(mme_mid_1_feat, mme_mid_2_feat, img_feat)
        multi_level_feats = [x_c1, x_c2, x_c3, x_c4]
        multi_level_masks = []
        multi_level_position_embeddings = []
        for feat in [x_c1, x_c2, x_c3, x_c4]:
            img_masks, pos_embed = self.x_mask_pos_enc(feat, feat.shape[-2:])
            multi_level_masks.append(img_masks.to(torch.bool))
            multi_level_position_embeddings.append(pos_embed)

        # base_query
        # query = self.query_embed.weight.unsqueeze(0).repeat(img_feat.shape[0], 1, 1)

        # query_attr
        img_feat_input = img_feat.flatten(2).permute(0, 2, 1)
        img_masks, pos_embed = self.x_mask_pos_enc(img_feat, img_feat.shape[-2:])
        pos_embed = pos_embed.flatten(2).permute(0, 2, 1)

        ##spatial
        sim_map, simmap_decode = self.img_lan_sim_mean_point(img_feat_input, lan_feat, lan_mask)
        coarse_spatial, spatial_modulate = self.spatial_modulate(simmap_decode, img_masks)
        query = self.query_generation(img_feat_input, lan_feat, lan_mask, img_masks, pos_embed, spatial_modulate)

        # key_point_map
        keypoint_map, keypoint_map_decode = self.Count_keypoint_density_proj(img_feat, simmap_decode)

        # ! decoder
        (
            inter_states,
            init_reference,
            inter_references,
            enc_outputs_class,
            enc_outputs_coord_unact,
        ) = self.decoder_transformer(
            multi_level_feats,
            multi_level_masks,
            multi_level_position_embeddings,
            query,
            self.query_pos.weight.unsqueeze(0).repeat(lan_feat.shape[0], 1, 1),
        )  # (B, N, C)

        # extra_dict["img_selected_points"] = init_reference

        # Calculate output coordinates and classes.
        outputs_classes = []
        outputs_coords = []
        for lvl in range(inter_states.shape[0]):
            if lvl == 0:
                reference = init_reference
            else:
                reference = inter_references[lvl - 1]
            # reference = reference_point
            reference = inverse_sigmoid(reference)
            outputs_class = self.class_embed[lvl](inter_states[lvl])
            tmp = self.bbox_embed[lvl](inter_states[lvl])
            if reference.shape[-1] == 4:
                tmp += reference
            else:
                assert reference.shape[-1] == 2
                tmp[..., :2] += reference
            outputs_coord = tmp.sigmoid()
            outputs_classes.append(outputs_class)
            outputs_coords.append(outputs_coord)
        outputs_class = torch.stack(outputs_classes)
        # tensor shape: [num_decoder_layers, bs, num_query, num_classes]
        outputs_coord = torch.stack(outputs_coords)
        # tensor shape: [num_decoder_layers, bs, num_query, 4]
        outputs_mask_embed = self.mask_embed(inter_states[-1])

        # ! segmentaton branch
        pred_mask = self.unet_decoder(x_c4, x_c3, x_c2, x_c1)  # (B, C, H, W)
        all_mask = torch.einsum("bqc,bchw->bqhw", outputs_mask_embed, pred_mask)  # (B, N, H, W)
        pred_seg = self.seg_branch(pred_mask)  # (B, 1, H, W)
        nt_label = self.nt_embed(pred_mask.flatten(2).transpose(1, 2)).mean(1)  # (B, 2)

        all_mask = F.interpolate(all_mask, size=img.shape[-2:], mode="bilinear", align_corners=True)
        pred_seg = F.interpolate(pred_seg, size=img.shape[-2:], mode="bilinear", align_corners=True)

        pred_dict = {
            "pred_mask": all_mask.detach(),
            "pred_global_mask": pred_seg.detach(),
            "pred_class": outputs_class[-1].detach(),
            "pred_bbox": outputs_coord[-1].detach(),
            "nt_label": nt_label.detach(),
        }

        lan_feat_pooler = torch.cat(
            list(
                map(
                    lambda feat, mask: torch.max(feat[mask, :], dim=0, keepdim=True)[0],
                    lan_feat,
                    (1 - lan_mask).bool(),
                )
            )
        )
        return pred_dict, extra_dict
