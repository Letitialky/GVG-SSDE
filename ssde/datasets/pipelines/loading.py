import re
import copy
import mmcv
import numpy
import torch
import os.path as osp
from mmdet.core import BitmapMasks
import pycocotools.mask as maskUtils
from transformers import BertTokenizer
import numpy as np
from ..builder import PIPELINES
from transformers import XLMRobertaTokenizer
import cv2
from copy import deepcopy


from scipy.ndimage import label

def clean_string(expression):
    return (
        re.sub(r"([.,'!?\"()*#:;])", "", expression.lower())
        .replace("-", " ")
        .replace("/", " ")
    )


@PIPELINES.register_module()
class LoadImageAnnotationsFromFile(object):
    """Load an image, referring expression, gt_bbox, gt_mask from file.

    Added or updated keys are "filename", "img", "img_shape",
    "ori_shape" (same as `img_shape`), "pad_shape" (same as `img_shape`),
    "scale_factor" (1.0) and "img_norm_cfg" (means=0 and stds=1).

    Args:
        to_float32 (bool): Whether to convert the loaded image to a float32
            numpy array. If set to False, the loaded image is an uint8 array.
            Defaults to False.
        color_type (str): The flag argument for :func:`mmcv.imfrombytes`.
            Defaults to 'color'.
        file_client_args (dict): Arguments to instantiate a FileClient.
            See :class:`mmcv.fileio.FileClient` for details.
            Defaults to ``dict(backend='disk')``.
    """

    def __init__(
        self,
        dataset="RefCOCOUNC",
        color_type="color",
        backend=None,
        file_client_cfg=dict(backend="disk"),
        max_token=15,
        with_bbox=False,
        with_mask=False,
        use_token_type="default",  # bert, copus
    ):
        self.color_type = color_type
        self.backend = backend
        self.file_client_cfg = file_client_cfg.copy()
        self.file_client = None
        self.max_token = max_token
        assert with_bbox or with_mask
        self.with_bbox = with_bbox
        self.with_mask = with_mask
        assert dataset in [
            "GRefCOCO",
            "RefCOCOUNC",
            "RefCOCOGoogle",
            "RefCOCOgUMD",
            "RefCOCOgGoogle",
            "RefCOCOPlusUNC",
            "ReferItGameBerkeley",
            "Flickr30k",
            "Mixed",
            "MixedSeg",
        ]
        self.dataset = dataset
        self.use_token_type = use_token_type
        if use_token_type == "bert":
            self.tokenizer = BertTokenizer.from_pretrained(
                "bert-base-uncased", do_lower_case="uncased"
            )
        elif use_token_type == "beit3":
            self.tokenizer = XLMRobertaTokenizer("pretrain_weights/beit3.spm")
            self.bos_token_id = self.tokenizer.bos_token_id
            self.eos_token_id = self.tokenizer.eos_token_id
            self.pad_token_id = self.tokenizer.pad_token_id

    def _load_img(self, results):
        if self.file_client is None:
            self.file_client = mmcv.FileClient(**self.file_client_cfg)

        if "ReferItGame" in self.dataset or "Flickr30k" in self.dataset:
            filepath = osp.join(
                results["imgsfile"], "%d.jpg" % results["ann"]["image_id"]
            )
        elif "RefCOCO" in self.dataset or "MixedSeg"==self.dataset:
            filepath = osp.join(
                results["imgsfile"],
                "COCO_train2014_%012d.jpg" % results["ann"]["image_id"],
            )
        elif "Mixed" == self.dataset:
            data_source = results["ann"]["data_source"]
            img_name = "COCO_train2014_%012d.jpg" if "coco" in data_source else "%d.jpg"
            img_name = img_name % results["ann"]["image_id"]
            filepath = osp.join(results["imgsfile"][data_source], img_name)
        img_bytes = self.file_client.get(filepath)
        img = mmcv.imfrombytes(img_bytes, flag=self.color_type, backend=self.backend)

        results["filename"] = filepath
        results["img"] = img
        results["img_shape"] = img.shape  # (h, w, 3), rgb default
        results["ori_shape"] = img.shape
        return results

    def _load_expression(self, results):
        expressions = results["ann"]["expressions"]
        # choice always the same if 'val'/'test'/'testA'/'testB'
        self.random_ind = np.random.choice(list(range(len(expressions))))
        expression = expressions[self.random_ind]
        expression = clean_string(expression)

        ref_expr_inds = torch.zeros(self.max_token, dtype=torch.long)
        for idx, word in enumerate(expression.split()):
            if word in results["token2idx"]:
                ref_expr_inds[idx] = results["token2idx"][word]
            else:
                ref_expr_inds[idx] = results["token2idx"]["UNK"]
            if idx + 1 == self.max_token:
                break

        results["ref_expr_inds"] = ref_expr_inds
        results["expression"] = expression
        results["max_token"] = self.max_token
        return results

    def _load_expression_tokenize(self, results):
        expressions = results["ann"]["expressions"]
        # choice always the same if 'val'/'test'/'testA'/'testB'
        self.random_ind = np.random.choice(list(range(len(expressions))))
        expression = expressions[self.random_ind]
        expression = clean_string(expression)

        encodding = self.tokenizer(
            expression,
            padding="max_length",
            truncation=True,
            max_length=self.max_token,
            return_special_tokens_mask=True,
        )
        word_id = encodding.data["input_ids"]
        word_mask = encodding.data["attention_mask"]

        results["ref_expr_inds"] = word_id
        results["text_attention_mask"] = word_mask
        results["expression"] = expression
        results["max_token"] = self.max_token
        return results
    
    def _load_expression_tokenize_beit3(self, results):
        expressions = results["ann"]["expressions"]
        # choice always the same if 'val'/'test'/'testA'/'testB'
        self.random_ind = np.random.choice(list(range(len(expressions))))
        expression = expressions[self.random_ind]
        expression = clean_string(expression)
        
        tokens = self.tokenizer.tokenize(expression)
        tokens = self.tokenizer.convert_tokens_to_ids(tokens)

        if len(tokens) == 0:
            raise RuntimeError("The text segment should contains at least one tokens!")

        if len(tokens) > self.max_token - 2:
            tokens = tokens[:self.max_token - 2]

        tokens = [self.bos_token_id] + tokens[:] + [self.eos_token_id]
        num_tokens = len(tokens)
        padding_mask = [0] * num_tokens + [1] * (self.max_token - num_tokens)
        ref_expr_inds = tokens + [self.pad_token_id] * (self.max_token - num_tokens)
    
        results["ref_expr_inds"] = np.array(ref_expr_inds, dtype=int)
        results["text_attention_mask"] = np.array(padding_mask, dtype=int)
        results["expression"] = expression
        results["max_token"] = self.max_token
        return results

    def _load_expression_copus(self, results):
        expressions = results["ann"]["expressions"]
        # choice always the same if 'val'/'test'/'testA'/'testB'
        self.random_ind = np.random.choice(list(range(len(expressions))))
        expression = expressions[self.random_ind]
        expression = clean_string(expression)

        word_id = self.corpus.tokenize(
            expression,
            self.max_token,
        )
        word_mask = np.array(word_id > 0, dtype=int)

        results["ref_expr_inds"] = word_id
        results["text_attention_mask"] = word_mask
        results["expression"] = expression
        results["max_token"] = self.max_token
        return results

    def _load_bbox(self, results):
        if self.with_bbox:
            gt_bbox = copy.deepcopy(results["ann"]["bbox"])
            gt_bbox[2] = gt_bbox[0] + gt_bbox[2]
            gt_bbox[3] = gt_bbox[1] + gt_bbox[3]
            gt_bbox = numpy.array(gt_bbox, dtype=numpy.float64)  # x1, y1, x2, y2
            h, w = results["ori_shape"][:2]
            gt_bbox[0::2] = numpy.clip(gt_bbox[0::2], 0, w - 1)
            gt_bbox[1::2] = numpy.clip(gt_bbox[1::2], 0, h - 1)
            results["gt_bbox"] = gt_bbox
        results["with_bbox"] = self.with_bbox
        return results
    
    def _load_bboxes(self, results):
        if self.with_bbox:
            gt_bboxes = copy.deepcopy(results["ann"]["bbox"][self.random_ind])
            gt_bbox_list = []
            for gt_bbox in gt_bboxes:
                gt_bbox[2] = gt_bbox[0] + gt_bbox[2]
                gt_bbox[3] = gt_bbox[1] + gt_bbox[3]
                gt_bbox = numpy.array(gt_bbox, dtype=numpy.float64)  # x1, y1, x2, y2
                h, w = results["ori_shape"][:2]
                gt_bbox[0::2] = numpy.clip(gt_bbox[0::2], 0, w - 1)
                gt_bbox[1::2] = numpy.clip(gt_bbox[1::2], 0, h - 1)
                gt_bbox_list.append(gt_bbox)
            results["gt_bbox"] = gt_bbox_list
        results["target"] = copy.deepcopy(results["ann"]["annotations"][self.random_ind])
        results["with_bbox"] = self.with_bbox
        return results

    def _load_mask(self, results):
        if self.with_mask:
            mask = results["ann"]["mask"]
            h, w = results["ori_shape"][:2]

            is_crowd = 0
            if isinstance(mask, list):  # polygon
                rles = maskUtils.frPyObjects(mask, h, w)
                if len(rles) > 1:
                    is_crowd = 1
                # sometimes there are multiple binary map (corresponding to multiple segs)
                rle = maskUtils.merge(rles)
            else:
                rle = mask
            mask = maskUtils.decode(rle)
            mask = BitmapMasks(mask[None], h, w)
            results["gt_ori_mask"] = deepcopy(rle)
            results["gt_mask"] = mask
            results["gt_mask_rle"] = rle  # {'size':, 'counts'}
            results["is_crowd"] = is_crowd

        results["with_mask"] = self.with_mask
        return results

    def __call__(self, results):
        results = self._load_img(results)
        if self.use_token_type=="bert":
            results = self._load_expression_tokenize(results)
        elif self.use_token_type=="copus":
            results = self._load_expression_copus(results)
        elif self.use_token_type=="beit3":
            results = self._load_expression_tokenize_beit3(results)
        else:
            results = self._load_expression(results)
        
        if self.dataset == "GRefCOCO":
            results = self._load_bboxes(results)
        else:
            results = self._load_bbox(results)
        results = self._load_mask(results)
        return results

    def __repr__(self):
        repr_str = (
            f"{self.__class__.__name__}("
            f"to_float32={self.to_float32}, "
            f"color_type='{self.color_type}', "
            f"file_client_args={self.file_client_cfg}, "
            f"max_token={self.max_token}, "
            f"with_bbox={self.with_bbox}, "
            f"with_mask={self.with_mask})"
        )
        return repr_str


@PIPELINES.register_module()
class LoadImageAnnotationsFromFileGRES(object):
    """Load an image, referring expression, gt_bbox, gt_mask from file.

    Added or updated keys are "filename", "img", "img_shape",
    "ori_shape" (same as `img_shape`), "pad_shape" (same as `img_shape`),
    "scale_factor" (1.0) and "img_norm_cfg" (means=0 and stds=1).

    Args:
        to_float32 (bool): Whether to convert the loaded image to a float32
            numpy array. If set to False, the loaded image is an uint8 array.
            Defaults to False.
        color_type (str): The flag argument for :func:`mmcv.imfrombytes`.
            Defaults to 'color'.
        file_client_args (dict): Arguments to instantiate a FileClient.
            See :class:`mmcv.fileio.FileClient` for details.
            Defaults to ``dict(backend='disk')``.
    """

    def __init__(
        self,
        dataset="GRefCOCO",
        color_type="color",
        backend=None,
        file_client_cfg=dict(backend="disk"),
        max_token=15,
        with_bbox=False,
        with_mask=False,
        use_token_type="default",  # bert, copus
        beit3_token_path = '',
    ):
        self.color_type = color_type
        self.backend = backend
        self.file_client_cfg = file_client_cfg.copy()
        self.file_client = None
        self.max_token = max_token
        assert with_bbox or with_mask
        self.with_bbox = with_bbox
        self.with_mask = with_mask
        assert dataset in [
            "GRefCOCO",
            "RefZOM",
            "RRefCOCO"
        ]
        self.dataset = dataset
        self.use_token_type = use_token_type
        if use_token_type == "bert":
            self.tokenizer = BertTokenizer.from_pretrained(
                "bert-base-uncased", do_lower_case="uncased"
            )
        elif use_token_type == "beit3":
            self.tokenizer = XLMRobertaTokenizer(beit3_token_path)
            self.bos_token_id = self.tokenizer.bos_token_id
            self.eos_token_id = self.tokenizer.eos_token_id
            self.pad_token_id = self.tokenizer.pad_token_id

    def _load_img(self, results):
        if self.file_client is None:
            self.file_client = mmcv.FileClient(**self.file_client_cfg)
        
        if self.dataset=="GRefCOCO":
            image_id = results["ann"]["image_id"]
            img_name = "COCO_train2014_%012d.jpg" % image_id
        elif self.dataset == "RefZOM":
            img_name = results["ann"]["file_name"]
            results['imgsfile'] = results["imgsfile"].replace('trainval2014','train2014') if img_name.split('_')[1] == 'train2014' else results["imgsfile"].replace('trainval2014','val2014')

        else:
            img_name = results["ann"]["file_name"]
        filepath = osp.join(results["imgsfile"], img_name)
        
        img_bytes = self.file_client.get(filepath)
        img = mmcv.imfrombytes(img_bytes, flag=self.color_type, backend=self.backend)

        results["filename"] = filepath
        results["img"] = img
        results["img_shape"] = img.shape  # (h, w, 3), rgb default
        results["ori_shape"] = img.shape
        return results
    
    def _load_expression_tokenize_beit3(self, results):
        expressions = results["ann"]["expressions"]["raw"]
        # expressions = results["ann"]["expressions"][0]
        # choice always the same if 'val'/'test'/'testA'/'testB'
        if isinstance(expressions, list):
            self.random_ind = np.random.choice(list(range(len(expressions))))
            expression = expressions[self.random_ind]
        else:
            expression = expressions
        expression = clean_string(expression)
        
        tokens = self.tokenizer.tokenize(expression)
        tokenized_words = tokens
        tokens = self.tokenizer.convert_tokens_to_ids(tokens)

        if len(tokens) == 0:
            raise RuntimeError("The text segment should contains at least one tokens!")

        if len(tokens) > self.max_token - 2:
            tokens = tokens[:self.max_token - 2]

        tokens = [self.bos_token_id] + tokens[:] + [self.eos_token_id]
        num_tokens = len(tokens)
        padding_mask = [0] * num_tokens + [1] * (self.max_token - num_tokens)
        ref_expr_inds = tokens + [self.pad_token_id] * (self.max_token - num_tokens)
    
        results["ref_expr_inds"] = np.array(ref_expr_inds, dtype=int)
        results["tokenized_words"] = tokenized_words
        results["text_attention_mask"] = np.array(padding_mask, dtype=int)
        results["expression"] = expression
        results["max_token"] = self.max_token
        return results

    def _load_bbox(self, results):
        if self.with_bbox:
            gt_bbox = copy.deepcopy(results["ann"]["bbox"])
            gt_bbox[2] = gt_bbox[0] + gt_bbox[2]
            gt_bbox[3] = gt_bbox[1] + gt_bbox[3]
            gt_bbox = numpy.array(gt_bbox, dtype=numpy.float64)  # x1, y1, x2, y2
            h, w = results["ori_shape"][:2]
            gt_bbox[0::2] = numpy.clip(gt_bbox[0::2], 0, w - 1)
            gt_bbox[1::2] = numpy.clip(gt_bbox[1::2], 0, h - 1)
            results["gt_bbox"] = gt_bbox
        results["with_bbox"] = self.with_bbox
        return results

    def _load_mask(self, results):
        if self.with_mask:
            mask = results["ann"]["mask"]
            h, w = results["ori_shape"][:2]

            is_crowd = 0
            if isinstance(mask, list):  # polygon
                rles = maskUtils.frPyObjects(mask, h, w)
                if len(rles) > 1:
                    is_crowd = 1
                # sometimes there are multiple binary map (corresponding to multiple segs)
                rle = maskUtils.merge(rles)
            else:
                rle = mask
            mask = maskUtils.decode(rle)
            mask = BitmapMasks(mask[None], h, w)
            results["gt_ori_mask"] = deepcopy(rle)
            results["gt_mask"] = mask
            results["gt_mask_rle"] = rle  # {'size':, 'counts'}
            results["is_crowd"] = is_crowd

        results["with_mask"] = self.with_mask
        return results
    
    def _load_bboxes(self, results):
        if self.with_bbox:
            gt_bboxes = copy.deepcopy([anns.get("bbox",[]) for anns in results["ann"]["annotations"]])
            # gt_bboxes = copy.deepcopy(results["ann"]["bbox"][0])
            gt_bbox_list = []
            for gt_bbox in gt_bboxes:
                if gt_bbox is None:
                    break
                gt_bbox[2] = gt_bbox[0] + gt_bbox[2]
                gt_bbox[3] = gt_bbox[1] + gt_bbox[3]
                gt_bbox = numpy.array(gt_bbox, dtype=numpy.float64)  # x1, y1, x2, y2
                h, w = results["ori_shape"][:2]
                gt_bbox[0::2] = numpy.clip(gt_bbox[0::2], 0, w - 1)
                gt_bbox[1::2] = numpy.clip(gt_bbox[1::2], 0, h - 1)
                gt_bbox_list.append(gt_bbox)
            results["gt_bbox"] = gt_bbox_list
        results["target"] = copy.deepcopy([anns.get("bbox",[]) for anns in results["ann"]["annotations"]])
        results["with_bbox"] = self.with_bbox
        return results
    
    def _load_masks(self, results):
        if self.with_mask:
            mask = []
            gt_mask = copy.deepcopy([anns.get("segmentation", None) for anns in results["ann"]["annotations"]])
            for m in gt_mask:
                if m is None:
                    break
                mask.extend(m)
            h, w = results["ori_shape"][:2]
            results["empty"] = True
            if not mask:
                mask = np.zeros((h, w), dtype=np.uint8)
                rle = maskUtils.encode(np.asfortranarray(mask))
            else:
                if isinstance(mask, list):  # polygon
                    rles = maskUtils.frPyObjects(mask, h, w)
                    # sometimes there are multiple binary map (corresponding to multiple segs)
                    rle = maskUtils.merge(rles)
                else:
                    rle = mask
                results["empty"] = False
            mask = maskUtils.decode(rle) 
            mask = BitmapMasks(mask[None], h, w)
            results["gt_ori_mask"] = deepcopy(rle)
            results["gt_mask"] = mask
            results["gt_mask_rle"] = rle  # {'size':, 'counts'}

        results["with_mask"] = self.with_mask
        return results
    
    def _load_masks_parts(self, results):
        if self.with_mask:
            is_crowd = 0
            masks = []
            gt_mask = copy.deepcopy([anns.get("segmentation", None) for anns in results["ann"]["annotations"]])
            for m in gt_mask:
                if not m:
                    break
                masks.append(m)
            h, w = results["ori_shape"][:2]
            mask_parts = []
            for mask in masks:
                if isinstance(mask, list):
                    rles = maskUtils.frPyObjects(mask, h, w)
                    if len(rles) > 1:
                        is_crowd = 1
                    rle = maskUtils.merge(rles)
                    mask_parts.append(rle)
                else:
                    rle = mask
                    mask_parts.append(rle)
            gt_mask_parts = []
            for mask_part in mask_parts:
                mask_part = maskUtils.decode(mask_part)
                mask_part = BitmapMasks(mask_part[None], h, w)
                gt_mask_parts.append(mask_part)
            gt_mask_parts_rle = [maskUtils.encode(numpy.asfortranarray(part.masks[0])) for part in gt_mask_parts]
            results["gt_mask_parts"] = gt_mask_parts
            results["is_crowd"] = is_crowd
            results["gt_mask_parts_rle"] = gt_mask_parts_rle
        return results


    def component_centers_from_map(self, mask):
        """
        mask: ndarray(H, W)
        return: List[(cx, cy)]
        """
        labeled, num = label(mask)
        centers = []

        for i in range(1, num + 1):
            component = (labeled == i)
            ys, xs = np.where(component)
            if len(xs) == 0:
                continue
            cy = ys.mean()
            cx = xs.mean()
            centers.append((cx, cy))

        return centers, labeled, num

    def closest_component_center(self, mask):
        """
        mask: ndarray(H, W)
        return: (cx, cy) / None
        """

        if np.sum(mask) == 0:
            return None

        ys_all, xs_all = np.where(mask)
        cy_all = ys_all.mean()
        cx_all = xs_all.mean()
        global_center = np.array([cx_all, cy_all])
        centers, labeled, num = self.component_centers_from_map(mask)
        if len(centers) == 0:
            return None
        best_center = None
        min_dist = float("inf")

        for center in centers:
            cx, cy = center
            dist = np.linalg.norm(
                np.array([cx, cy]) - global_center
            )

            if dist < min_dist:
                min_dist = dist
                best_center = center

        return best_center

    def largest_component_center(self, mask):
        """
        mask: ndarray(h, w),
        (cx, cy)
        """
        labeled, num = label(mask)
        if num == 0:
            return None

        max_area = 0
        best_label = None
        for i in range(1, num + 1):
            area = np.sum(labeled == i)
            if area > max_area:
                max_area = area
                best_label = i

        component = (labeled == best_label)
        ys, xs = np.where(component)
        cy = ys.mean()
        cx = xs.mean()
        return (cx, cy)

    def draw_gaussian(self, heatmap, center, sigma=6):
        """
        heatmap: ndarray(H, W)
        center: (cx, cy)
        """
        H, W = heatmap.shape
        cx, cy = center
        radius = int(3 * sigma)

        x0 = max(0, int(cx - radius))
        y0 = max(0, int(cy - radius))
        x1 = min(W, int(cx + radius + 1))
        y1 = min(H, int(cy + radius + 1))

        xs = np.arange(x0, x1)
        ys = np.arange(y0, y1)
        ys, xs = np.meshgrid(ys, xs, indexing='ij')

        gaussian = np.exp(-((xs - cx) ** 2 + (ys - cy) ** 2) / (2 * sigma ** 2))
        heatmap[y0:y1, x0:x1] = np.maximum(heatmap[y0:y1, x0:x1], gaussian)
        return heatmap

    def build_density_heatmap(self, mask_list, image_size, sigma=6):
        """
        mask_list: List[ndarray(h, w)
        image_size: (H, W)
        """
        H, W = image_size
        heatmap = np.zeros((H, W), dtype=np.float32)

        for mask in mask_list:
            mask = np.squeeze(mask.masks, 0)
            center = self.largest_component_center(mask)
            if center is not None:
                heatmap = self.draw_gaussian(heatmap, center, sigma=sigma)

        # for mask in mask_list:
        #     mask = np.squeeze(mask.masks, 0)
        #     center = self.closest_component_center(mask)
        #     if center is not None:
        #         heatmap = self.draw_gaussian(
        #             heatmap,
        #             center,
        #             sigma=sigma
        #         )

        # for mask in mask_list:
        #     mask = np.squeeze(mask.masks, 0)
        #     centers = self.component_centers_from_map(mask)
        #     for center in centers:
        #         heatmap =  self.draw_gaussian(
        #             heatmap, center=center, sigma=sigma
        #         )

        return heatmap

    def _load_instance_keypoint_density_map(self, results):
        mask_parts = results["gt_mask_parts"]
        h, w = results["ori_shape"][:2]
        # h, w = 320, 320
        heatmap = self.build_density_heatmap(
            mask_list=mask_parts,
            image_size=(h, w)
        )
        heatmap = BitmapMasks(heatmap[None], h, w)
        results["gt_keypoint_density_map"] = heatmap
        return results


    def __call__(self, results):
        if self.dataset=="RRefCOCO":
            results["ann"] = np.random.choice(results["ann"], 1)[0]
        results = self._load_img(results)
        if self.use_token_type=="beit3":
            results = self._load_expression_tokenize_beit3(results)
        else:
            results = self._load_expression(results)
        results = self._load_bboxes(results)
        results = self._load_masks(results)
        results = self._load_masks_parts(results)
        results = self._load_instance_keypoint_density_map(results)
        return results

    def __repr__(self):
        repr_str = (
            f"{self.__class__.__name__}("
            f"to_float32={self.to_float32}, "
            f"color_type='{self.color_type}', "
            f"file_client_args={self.file_client_cfg}, "
            f"max_token={self.max_token}, "
            f"with_bbox={self.with_bbox}, "
            f"with_mask={self.with_mask})"
        )
        return repr_str

    
@PIPELINES.register_module()
class LoadImageAnnotationsFromFile_TO(object):
    """Load an image, referring expression, gt_bbox, gt_mask from file.

    Added or updated keys are "filename", "img", "img_shape",
    "ori_shape" (same as `img_shape`), "pad_shape" (same as `img_shape`),
    "scale_factor" (1.0) and "img_norm_cfg" (means=0 and stds=1).

    Args:
        to_float32 (bool): Whether to convert the loaded image to a float32
            numpy array. If set to False, the loaded image is an uint8 array.
            Defaults to False.
        color_type (str): The flag argument for :func:`mmcv.imfrombytes`.
            Defaults to 'color'.
        file_client_args (dict): Arguments to instantiate a FileClient.
            See :class:`mmcv.fileio.FileClient` for details.
            Defaults to ``dict(backend='disk')``.
    """

    def __init__(
        self,
        dataset="RefCOCOUNC",
        color_type="color",
        backend=None,
        file_client_cfg=dict(backend="disk"), ##{'backend': 'disk'}
        max_token=15, # max_token:20
        with_bbox=False,
        with_mask=False,
        use_token_type="default",  # bert, copus
        beit3_token_path='',
    ):
        self.color_type = color_type ##'color'
        self.backend = backend
        self.file_client_cfg = file_client_cfg.copy()
        self.file_client = None
        self.max_token = max_token
        assert with_bbox or with_mask
        self.with_bbox = with_bbox ##true
        self.with_mask = with_mask #true
        assert dataset in [
            "RefCOCOUNC",
            "RefCOCOgUMD",
            "RefCOCOgGoogle",
            "RefCOCOPlusUNC",
            "ReferItGameBerkeley",
            "Flickr30k",
            "Mixed",
            "MixedSeg",
        ]
        self.dataset = dataset #str
        self.use_token_type = use_token_type
        if use_token_type == "bert":
            self.tokenizer = BertTokenizer.from_pretrained("bert-base-uncased", do_lower_case="uncased")
        elif use_token_type == "beit3":
            self.tokenizer = XLMRobertaTokenizer(beit3_token_path)
            self.bos_token_id = self.tokenizer.bos_token_id ##0
            self.eos_token_id = self.tokenizer.eos_token_id ##2
            self.pad_token_id = self.tokenizer.pad_token_id ##1

    def _load_img(self, results):
        if self.file_client is None:
            self.file_client = mmcv.FileClient(**self.file_client_cfg)

        if "ReferItGame" in self.dataset or "Flickr30k" in self.dataset:
            filepath = osp.join(results["imgsfile"], "%d.jpg" % results["ann"]["image_id"])
        elif "RefCOCO" in self.dataset or "MixedSeg" == self.dataset:
            filepath = osp.join(
                results["imgsfile"],
                "COCO_train2014_%012d.jpg" % results["ann"]["image_id"],
            )
        elif "Mixed" == self.dataset:
            data_source = results["ann"]["data_source"]
            img_name = "COCO_train2014_%012d.jpg" if "coco" in data_source else "%d.jpg"
            img_name = img_name % results["ann"]["image_id"]
            filepath = osp.join(results["imgsfile"][data_source], img_name)
        img_bytes = self.file_client.get(filepath)
        img = mmcv.imfrombytes(img_bytes, flag=self.color_type, backend=self.backend)

        results["filename"] = filepath
        results["img"] = img
        results["img_shape"] = img.shape  # (h, w, 3), rgb default
        results["ori_shape"] = img.shape
        return results

    def _load_expression(self, results):
        expressions = results["ann"]["expressions"]
        # choice always the same if 'val'/'test'/'testA'/'testB'
        self.random_ind = np.random.choice(list(range(len(expressions))))
        expression = expressions[self.random_ind]
        expression = clean_string(expression)

        ref_expr_inds = torch.zeros(self.max_token, dtype=torch.long)
        for idx, word in enumerate(expression.split()):
            if word in results["token2idx"]:
                ref_expr_inds[idx] = results["token2idx"][word]
            else:
                ref_expr_inds[idx] = results["token2idx"]["UNK"]
            if idx + 1 == self.max_token:
                break

        results["ref_expr_inds"] = ref_expr_inds
        results["expression"] = expression
        results["max_token"] = self.max_token
        return results

    def _load_expression_tokenize_beit3(self, results):
        expressions = results["ann"]["expressions"]
        # choice always the same if 'val'/'test'/'testA'/'testB'
        self.random_ind = np.random.choice(list(range(len(expressions))))
        expression = expressions[self.random_ind]
        expression = clean_string(expression)

        tokens = self.tokenizer.tokenize(expression)
        tokens = self.tokenizer.convert_tokens_to_ids(tokens)

        if len(tokens) == 0:
            raise RuntimeError("The text segment should contains at least one tokens!")

        if len(tokens) > self.max_token - 2:
            tokens = tokens[: self.max_token - 2]

        tokens = [self.bos_token_id] + tokens[:] + [self.eos_token_id]
        num_tokens = len(tokens)
        padding_mask = [0] * num_tokens + [1] * (self.max_token - num_tokens)
        ref_expr_inds = tokens + [self.pad_token_id] * (self.max_token - num_tokens)

        results["ref_expr_inds"] = np.array(ref_expr_inds, dtype=int)
        results["text_attention_mask"] = np.array(padding_mask, dtype=int)
        results["expression"] = expression
        results["max_token"] = self.max_token
        return results
    
    def _load_bbox(self, results):
        if self.with_bbox:
            gt_bbox = copy.deepcopy(results["ann"]["bbox"])
            gt_bbox[2] = gt_bbox[0] + gt_bbox[2]
            gt_bbox[3] = gt_bbox[1] + gt_bbox[3]
            gt_bbox = numpy.array(gt_bbox, dtype=numpy.float64)  # x1, y1, x2, y2
            h, w = results["ori_shape"][:2]
            gt_bbox[0::2] = numpy.clip(gt_bbox[0::2], 0, w - 1)
            gt_bbox[1::2] = numpy.clip(gt_bbox[1::2], 0, h - 1)
            results["gt_bbox"] = gt_bbox
        results["target"] = copy.deepcopy(results["ann"]["bbox"])
        results["with_bbox"] = self.with_bbox
        return results

    def _load_mask(self, results):
        if self.with_mask:
            mask = copy.deepcopy(results["ann"]["mask"])
            h, w = results["ori_shape"][:2]
            results["empty"] = True
            if not mask:
                mask = np.zeros((h, w), dtype=np.uint8)
                rle = maskUtils.encode(np.asfortranarray(mask))
            else:
                if isinstance(mask, list):  # polygon
                    rles = maskUtils.frPyObjects(mask, h, w)
                    # sometimes there are multiple binary map (corresponding to multiple segs)
                    rle = maskUtils.merge(rles)
                else:
                    rle = mask
                results["empty"] = False
            mask = maskUtils.decode(rle)
            mask = BitmapMasks(mask[None], h, w)
            results["gt_ori_mask"] = deepcopy(rle)
            results["gt_mask"] = mask
            results["gt_mask_rle"] = rle  # {'size':, 'counts'}

        results["with_mask"] = self.with_mask
        return results

    def _load_masks_parts(self, results):
        if self.with_mask:
            is_crowd = 0
            mask = copy.deepcopy(results["ann"]["mask"])
            h, w = results["ori_shape"][:2]
            mask_parts = []
            if isinstance(mask, list):
                rles = maskUtils.frPyObjects(mask, h, w)
                if len(rles) > 1:
                    is_crowd = 1
                rle = maskUtils.merge(rles)
                mask_parts.append(rle)
            else:
                rle = mask
                mask_parts.append(rle)
            gt_mask_parts = []
            for mask_part in mask_parts:
                mask_part = maskUtils.decode(mask_part)
                mask_part = BitmapMasks(mask_part[None], h, w)
                gt_mask_parts.append(mask_part)
            gt_mask_parts_rle = [maskUtils.encode(numpy.asfortranarray(part.masks[0])) for part in gt_mask_parts]
            results["gt_mask_parts"] = gt_mask_parts
            results["is_crowd"] = is_crowd
            results["gt_mask_parts_rle"] = gt_mask_parts_rle
        return results


    def component_centers_from_map(self,mask):
        """
        mask: ndarray(H, W)
        return: List[(cx, cy)]
        """
        labeled, num = label(mask)
        centers = []

        for i in range(1, num + 1):
            component = (labeled == i)
            ys, xs = np.where(component)
            if len(xs) == 0:
                continue
            cy = ys.mean()
            cx = xs.mean()
            centers.append((cx, cy))

        return centers

    def largest_component_center(self, mask):
        """
        mask: ndarray(h, w)
        (cx, cy)
        """
        labeled, num = label(mask)
        if num == 0:
            return None

        max_area = 0
        best_label = None
        for i in range(1, num + 1):
            area = np.sum(labeled == i)
            if area > max_area:
                max_area = area
                best_label = i

        component = (labeled == best_label)
        ys, xs = np.where(component)
        cy = ys.mean()
        cx = xs.mean()
        return (cx, cy)

    def draw_gaussian(self, heatmap, center, sigma=6):
        """
        heatmap: ndarray(H, W)
        center: (cx, cy)
        """
        H, W = heatmap.shape
        cx, cy = center
        radius = int(3 * sigma)

        x0 = max(0, int(cx - radius))
        y0 = max(0, int(cy - radius))
        x1 = min(W, int(cx + radius + 1))
        y1 = min(H, int(cy + radius + 1))

        xs = np.arange(x0, x1)
        ys = np.arange(y0, y1)
        ys, xs = np.meshgrid(ys, xs, indexing='ij')

        gaussian = np.exp(-((xs - cx) ** 2 + (ys - cy) ** 2) / (2 * sigma ** 2))
        heatmap[y0:y1, x0:x1] = np.maximum(heatmap[y0:y1, x0:x1], gaussian)
        return heatmap

    def build_density_heatmap(self, mask_list, image_size, sigma=6):
        """
        mask_list: List[ndarray(h, w)]
        image_size: (H, W)
        """
        H, W = image_size
        heatmap = np.zeros((H, W), dtype=np.float32)

        for mask in mask_list:
            mask = np.squeeze(mask.masks, 0)
            center = self.largest_component_center(mask)
            if center is not None:
                heatmap = self.draw_gaussian(heatmap, center, sigma=sigma)

        # for mask in mask_list:
        #     mask = np.squeeze(mask.masks, 0)
        #     centers = self.component_centers_from_map(mask)
        #     for center in centers:
        #         heatmap =  self.draw_gaussian(
        #             heatmap, center=center, sigma=sigma
        #         )

        return heatmap

    def _load_instance_keypoint_density_map(self, results):
        mask_parts = results["gt_mask_parts"]
        h, w = results["ori_shape"][:2]
        heatmap = self.build_density_heatmap(
            mask_list=mask_parts,
            image_size=(h, w)
        )
        heatmap = BitmapMasks(heatmap[None], h, w)
        results["gt_keypoint_density_map"] = heatmap
        return results


    def __call__(self, results):
        results = self._load_img(results)
        results = self._load_expression_tokenize_beit3(results)
        results = self._load_bbox(results)
        results = self._load_mask(results)
        results = self._load_masks_parts(results)
        results = self._load_instance_keypoint_density_map(results)
        return results

    def __repr__(self):
        repr_str = (
            f"{self.__class__.__name__}("
            f"to_float32={self.to_float32}, "
            f"color_type='{self.color_type}', "
            f"file_client_args={self.file_client_cfg}, "
            f"max_token={self.max_token}, "
            f"with_bbox={self.with_bbox}, "
            f"with_mask={self.with_mask})"
        )
        return repr_str