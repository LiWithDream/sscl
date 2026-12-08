import os
from functools import partial
import torch
from torch import nn
from torch.nn import functional as F

os.environ.setdefault("RoPE", "1")
import open_clip
from mmdet.models.builder import BACKBONES
from mmcv.runner import BaseModule
from mmcv.utils.logging import print_log
from mmcv.cnn import build_norm_layer


@BACKBONES.register_module()
class EvaCLIPViT(BaseModule):
    def __init__(
        self,
        model_name,
        pretrained,
        out_indices=[3, 5, 7, 11],
        norm_cfg=None,
        fpn_last_mode="csa",
        vlm_dense_mode="csa",
        bf16_autocast=True,
        vlm_pre_norm=True,
    ):
        super().__init__()
        self.vit_layers = out_indices
        self.model_name = model_name
        self.pretrained = pretrained
        self.fpn_last_mode = fpn_last_mode
        self.vlm_dense_mode = vlm_dense_mode
        self.bf16_autocast = bool(bf16_autocast)
        self.vlm_pre_norm = bool(vlm_pre_norm)

        clip_model = open_clip.create_model(
            model_name,
            pretrained="eva",
            cache_dir=pretrained,
            device="cpu",
        )
        self.embed_dim = clip_model.embed_dim
        self.width = width = clip_model.visual.embed_dim
        self.patch_size = clip_model.visual.patch_embed.patch_size[0]
        self.interpolate1 = nn.Sequential(
            nn.ConvTranspose2d(width, width, kernel_size=2, stride=2),
            build_norm_layer(norm_cfg, width)[1] if norm_cfg else nn.Identity(),
            nn.GELU(),
            nn.ConvTranspose2d(width, width, kernel_size=2, stride=2),
        )
        self.interpolate2 = nn.Sequential(
            nn.ConvTranspose2d(width, width, kernel_size=2, stride=2),
        )
        self.interpolate3 = nn.Identity()
        self.interpolate4 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.visual = clip_model.visual
        for param in self.visual.parameters():
            param.requires_grad = False

    def init_weights(self):
        clip_model = open_clip.create_model(
            self.model_name,
            pretrained="eva",
            cache_dir=self.pretrained,
            device="cpu",
        )
        # Filter dynamically resized rope buffers if shapes differ, matching all learned params strictly
        src_sd = clip_model.visual.state_dict()
        cur_sd = self.visual.state_dict()
        filtered = {
            k: (v if k in cur_sd and cur_sd[k].shape == v.shape else cur_sd[k])
            for k, v in src_sd.items()
        }
        print_log(self.visual.load_state_dict(filtered, strict=True))
        for param in self.visual.parameters():
            param.requires_grad = False

    def train(self, mode=True):
        self.training = mode
        self.visual.train(False)
        self.interpolate1.train(mode)
        self.interpolate2.train(mode)
        self.interpolate3.train(mode)
        self.interpolate4.train(mode)
        return self

    @staticmethod
    def _run_last_block(blk, x_in, mode_name: str, rel_pos_bias=None):
        if mode_name in ("without_attn", "maskclip", "only_v"):
            return blk.forward_without_attn(x_in)
        if mode_name == "vanilla":
            return blk(x_in, rel_pos_bias=rel_pos_bias)
        out = blk.forward_without_rcffn(x_in, mode_name)
        return out[0] if isinstance(out, (tuple, list)) else out

    def forward(self, x):
        visual = self.visual
        orig_dtype = x.dtype
        bs, _, h_px, w_px = x.shape
        h = h_px // visual.patch_embed.patch_size[0]
        w = w_px // visual.patch_embed.patch_size[1]

        use_bf16 = self.bf16_autocast and x.is_cuda
        with torch.no_grad():
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
                tok = visual.patch_embed(x)
                batch_size = tok.size(0)
                cls_tokens = visual.cls_token.expand(batch_size, -1, -1)
                tok = torch.cat((cls_tokens, tok), dim=1)
                if visual.pos_embed is not None:
                    tok = tok + visual.rescale_positional_embedding(out_size=(h, w))
                tok = visual.pos_drop(tok)

                if os.getenv("RoPE", "1") == "1" and visual.rope is not None:
                    visual.rope.forward = partial(visual.rope.forward, patch_indices_keep=None)
                tok = visual.patch_dropout(tok)

                rel_pos_bias = visual.rel_pos_bias() if visual.rel_pos_bias is not None else None

                outs = []
                for i, blk in enumerate(visual.blocks[:-1]):
                    tok = blk(tok, rel_pos_bias=rel_pos_bias)
                    if i in self.vit_layers:
                        outs.append(self._expand_x(tok, h, w).to(dtype=orig_dtype))

                x_fpn = self._run_last_block(visual.blocks[-1], tok, self.fpn_last_mode, rel_pos_bias=rel_pos_bias)
                if (len(visual.blocks) - 1) in self.vit_layers:
                    outs.append(self._expand_x(x_fpn, h, w).to(dtype=orig_dtype))

                if not self.training:
                    if self.vlm_dense_mode == self.fpn_last_mode:
                        x_vlm = x_fpn
                    else:
                        x_vlm = self._run_last_block(visual.blocks[-1], tok, self.vlm_dense_mode, rel_pos_bias=rel_pos_bias)
                    x_vlm = x_vlm[:, 1:]
                    x_vlm = visual.norm(x_vlm)
                    x_vlm = visual.head(x_vlm)
                    assert visual.fc_norm is None
                    if self.vlm_pre_norm:
                        x_vlm = F.normalize(x_vlm.float(), dim=-1)
                    else:
                        x_vlm = x_vlm.float()
                    feature_map = x_vlm.view(bs, h, w, -1).permute(0, 3, 1, 2).contiguous()
                else:
                    feature_map = None

        assert len(outs) == 4
        for idx, out in enumerate(outs):
            interpolate = getattr(self, f"interpolate{idx + 1}")
            outs[idx] = interpolate(out.detach())

        outs.append(feature_map)
        return tuple(outs)

    def _expand_x(self, x, h, w):
        x = x[:, 1:].permute(0, 2, 1).contiguous()
        return x.view(-1, self.width, h, w)
