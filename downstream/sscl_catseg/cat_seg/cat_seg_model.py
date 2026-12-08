# Copyright (c) Facebook, Inc. and its affiliates.
from typing import Tuple, List

import torch
from torch import nn
from torch.nn import functional as F

from detectron2.config import configurable
from detectron2.modeling import META_ARCH_REGISTRY, build_sem_seg_head
from detectron2.modeling.backbone import Backbone
from detectron2.modeling.postprocessing import sem_seg_postprocess
from detectron2.structures import ImageList

from einops import rearrange


@META_ARCH_REGISTRY.register()
class CATSeg(nn.Module):
    @configurable
    def __init__(
        self,
        *,
        backbone: Backbone,
        sem_seg_head: nn.Module,
        size_divisibility: int,
        pixel_mean: Tuple[float],
        pixel_std: Tuple[float],
        clip_pixel_mean: Tuple[float],
        clip_pixel_std: Tuple[float],
        train_class_json: str,
        test_class_json: str,
        sliding_window: bool,
        clip_finetune: str,
        backbone_multiplier: float,
        clip_pretrained: str,
        dense_mode: str = "qq",
        clip_resolution: Tuple[int, int] = (384, 384),
        sliding_kernel: int = 384,
        sliding_overlap: float = 0.333,
        sliding_out_res: List[int] = [640, 640],
        bf16_autocast: bool = True,
    ):
        super().__init__()
        self.backbone = backbone
        self.sem_seg_head = sem_seg_head
        if size_divisibility < 0:
            size_divisibility = self.backbone.size_divisibility
        self.size_divisibility = size_divisibility

        self.register_buffer("pixel_mean", torch.Tensor(pixel_mean).view(-1, 1, 1), False)
        self.register_buffer("pixel_std", torch.Tensor(pixel_std).view(-1, 1, 1), False)
        self.register_buffer("clip_pixel_mean", torch.Tensor(clip_pixel_mean).view(-1, 1, 1), False)
        self.register_buffer("clip_pixel_std", torch.Tensor(clip_pixel_std).view(-1, 1, 1), False)

        self.train_class_json = train_class_json
        self.test_class_json = test_class_json
        self.clip_finetune = clip_finetune
        self.sliding_window = sliding_window
        self.dense_mode = dense_mode
        self.bf16_autocast = bool(bf16_autocast)

        is_vitb = clip_pretrained in ("ViT-B/16", "EVA02-CLIP-B-16")
        self.patch_size = 16 if is_vitb else 14
        if clip_resolution is not None and len(clip_resolution) == 2:
            self.clip_resolution = (int(clip_resolution[0]), int(clip_resolution[1]))
        else:
            self.clip_resolution = (384, 384) if is_vitb else (336, 336)

        self.sliding_kernel = int(sliding_kernel)
        self.sliding_overlap = float(sliding_overlap)
        self.sliding_out_res = [int(sliding_out_res[0]), int(sliding_out_res[1])]

        self.proj_dim = 768 if is_vitb else 1024
        self.upsample1 = nn.ConvTranspose2d(self.proj_dim, 256, kernel_size=2, stride=2)
        self.upsample2 = nn.ConvTranspose2d(self.proj_dim, 128, kernel_size=4, stride=4)
        self.layer_indexes = [3, 7] if is_vitb else [7, 15]
        self.layers = []
        self.clip_name = clip_pretrained
        self.frozen_backbone(clip_finetune)
        for l in self.layer_indexes:
            if "eva" in self.clip_name.lower():
                self.sem_seg_head.predictor.clip_model.visual.blocks[l].register_forward_hook(
                    lambda m, _, o: self.layers.append(o)
                )
            else:
                self.sem_seg_head.predictor.clip_model.visual.transformer.resblocks[l].register_forward_hook(
                    lambda m, _, o: self.layers.append(o)
                )

    @classmethod
    def from_config(cls, cfg):
        backbone = None
        sem_seg_head = build_sem_seg_head(cfg, None)
        return {
            "backbone": backbone,
            "sem_seg_head": sem_seg_head,
            "size_divisibility": cfg.MODEL.MASK_FORMER.SIZE_DIVISIBILITY,
            "pixel_mean": cfg.MODEL.PIXEL_MEAN,
            "pixel_std": cfg.MODEL.PIXEL_STD,
            "clip_pixel_mean": cfg.MODEL.CLIP_PIXEL_MEAN,
            "clip_pixel_std": cfg.MODEL.CLIP_PIXEL_STD,
            "train_class_json": cfg.MODEL.SEM_SEG_HEAD.TRAIN_CLASS_JSON,
            "test_class_json": cfg.MODEL.SEM_SEG_HEAD.TEST_CLASS_JSON,
            "sliding_window": cfg.TEST.SLIDING_WINDOW,
            "clip_finetune": cfg.MODEL.SEM_SEG_HEAD.CLIP_FINETUNE,
            "backbone_multiplier": cfg.SOLVER.BACKBONE_MULTIPLIER,
            "clip_pretrained": cfg.MODEL.SEM_SEG_HEAD.CLIP_PRETRAINED,
            "dense_mode": cfg.MODEL.SEM_SEG_HEAD.DENSE_MODE,
            "clip_resolution": tuple(cfg.MODEL.SEM_SEG_HEAD.CLIP_RESOLUTION),
            "sliding_kernel": cfg.TEST.SLIDING_KERNEL,
            "sliding_overlap": cfg.TEST.SLIDING_OVERLAP,
            "sliding_out_res": list(cfg.TEST.SLIDING_OUT_RES),
            "bf16_autocast": cfg.SOLVER.BF16_AUTOCAST,
        }

    @property
    def device(self):
        return self.pixel_mean.device

    def _encode_clip_and_pyramid(self, clip_images_resized: torch.Tensor):
        feat_h = clip_images_resized.shape[-2] // self.patch_size
        self.layers = []
        if "eva" in self.clip_name.lower():
            clip_features = self.sem_seg_head.predictor.clip_model.encode_dense(
                clip_images_resized,
                normalize=True,
                keep_shape=False,
                mode=self.dense_mode,
            )
            if isinstance(clip_features, (tuple, list)):
                clip_features = clip_features[0]
            image_features = clip_features
            res4 = rearrange(self.layers[0][:, 1:, :], "B (H W) C -> B C H W", H=feat_h)
            res5 = rearrange(self.layers[1][:, 1:, :], "B (H W) C -> B C H W", H=feat_h)
        else:
            clip_features = self.sem_seg_head.predictor.clip_model.encode_image(clip_images_resized, dense=True)
            image_features = clip_features[:, 1:, :]
            res4 = rearrange(self.layers[0][1:, :, :], "(H W) B C -> B C H W", H=feat_h)
            res5 = rearrange(self.layers[1][1:, :, :], "(H W) B C -> B C H W", H=feat_h)

        res3 = rearrange(image_features, "B (H W) C -> B C H W", H=feat_h)
        res4 = self.upsample1(res4)
        res5 = self.upsample2(res5)
        features = {"res5": res5, "res4": res4, "res3": res3}
        return self.sem_seg_head(clip_features, features)

    def forward(self, batched_inputs):
        if not self.training and self.sliding_window:
            return self.inference_sliding_window(batched_inputs)

        images = [x["image"].to(self.device) for x in batched_inputs]
        clip_images = [(x - self.clip_pixel_mean) / self.clip_pixel_std for x in images]
        clip_images = ImageList.from_tensors(clip_images, self.size_divisibility)
        clip_images_resized = F.interpolate(
            clip_images.tensor, size=self.clip_resolution, mode="bilinear", align_corners=False
        )

        use_bf16 = self.bf16_autocast and clip_images_resized.is_cuda
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
            outputs = self._encode_clip_and_pyramid(clip_images_resized)

        outputs = outputs.float()
        if self.training:
            targets = torch.stack([x["sem_seg"].to(self.device) for x in batched_inputs], dim=0)
            outputs = F.interpolate(
                outputs, size=(targets.shape[-2], targets.shape[-1]), mode="bilinear", align_corners=False
            )
            num_classes = outputs.shape[1]
            mask = targets != self.sem_seg_head.ignore_value
            outputs = outputs.permute(0, 2, 3, 1)
            _targets = torch.zeros(outputs.shape, device=self.device, dtype=outputs.dtype)
            _onehot = F.one_hot(targets[mask], num_classes=num_classes).to(dtype=outputs.dtype)
            _targets[mask] = _onehot
            loss = F.binary_cross_entropy_with_logits(outputs, _targets)
            return {"loss_sem_seg": loss}
        else:
            outputs = outputs.sigmoid()
            image_size = clip_images.image_sizes[0]
            height = batched_inputs[0].get("height", image_size[0])
            width = batched_inputs[0].get("width", image_size[1])
            output = sem_seg_postprocess(outputs[0], image_size, height, width)
            return [{"sem_seg": output}]

    @torch.no_grad()
    def inference_sliding_window(self, batched_inputs):
        kernel = self.sliding_kernel
        overlap = self.sliding_overlap
        out_res = self.sliding_out_res
        images = [x["image"].to(self.device, dtype=torch.float32) for x in batched_inputs]
        stride = max(1, int(kernel * (1 - overlap)))
        unfold = nn.Unfold(kernel_size=kernel, stride=stride)
        fold = nn.Fold(out_res, kernel_size=kernel, stride=stride)
        image = F.interpolate(images[0].unsqueeze(0), size=out_res, mode="bilinear", align_corners=False).squeeze(0)
        patches = rearrange(unfold(image), "(C H W) L -> L C H W", C=3, H=kernel)
        global_image = F.interpolate(images[0].unsqueeze(0), size=(kernel, kernel), mode="bilinear", align_corners=False)
        batch_img = torch.cat((patches, global_image), dim=0)

        clip_images = (batch_img - self.clip_pixel_mean) / self.clip_pixel_std
        clip_images = F.interpolate(clip_images, size=self.clip_resolution, mode="bilinear", align_corners=False)

        use_bf16 = self.bf16_autocast and clip_images.is_cuda
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
            outputs = self._encode_clip_and_pyramid(clip_images)

        outputs = F.interpolate(outputs.float(), size=kernel, mode="bilinear", align_corners=False).sigmoid()
        global_output = F.interpolate(outputs[-1:], size=out_res, mode="bilinear", align_corners=False)
        patch_outputs = outputs[:-1]
        norm_map = fold(unfold(torch.ones([1, 1] + out_res, device=self.device)))
        stitched = fold(patch_outputs.flatten(2).permute(1, 2, 0).reshape(1, -1, patch_outputs.shape[0])) / norm_map.clamp_min(1e-6)
        merged = (stitched + global_output) / 2.0
        height = batched_inputs[0].get("height", out_res[0])
        width = batched_inputs[0].get("width", out_res[1])
        output = sem_seg_postprocess(merged[0], out_res, height, width)
        return [{"sem_seg": output}]

    def frozen_backbone(self, clip_finetune):
        if "eva" in self.clip_name.lower():
            for name, params in self.sem_seg_head.predictor.clip_model.named_parameters():
                if "visual.blocks" in name:
                    if clip_finetune == "freeze":
                        params.requires_grad = False
                    elif clip_finetune == "attention":
                        params.requires_grad = ("attn" in name) and ("q_proj" in name or "v_proj" in name)
                    elif clip_finetune == "full":
                        params.requires_grad = True
                    else:
                        params.requires_grad = False
                elif "text.transformer" in name:
                    if clip_finetune == "freeze":
                        params.requires_grad = False
                    else:
                        params.requires_grad = ("resblocks" in name) and ("in_proj_weight" in name)
                else:
                    params.requires_grad = False
        else:
            for name, params in self.sem_seg_head.predictor.clip_model.named_parameters():
                if "transformer" in name:
                    if clip_finetune == "prompt":
                        params.requires_grad = "prompt" in name
                    elif clip_finetune == "attention":
                        if "attn" in name:
                            params.requires_grad = "q_proj" in name or "v_proj" in name
                        elif "position" in name:
                            params.requires_grad = True
                        else:
                            params.requires_grad = False
                    elif clip_finetune == "full":
                        params.requires_grad = True
                    else:
                        params.requires_grad = False
                else:
                    params.requires_grad = False
