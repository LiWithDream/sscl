
import os
import hashlib
import logging
from contextlib import nullcontext
import inspect
import pickle
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

from segment_anything import sam_model_registry

def get_autocast(precision):
    if precision == "bf16":
        return lambda: torch.autocast("cuda", dtype=torch.bfloat16) 
    elif precision == "amp":
        return lambda: torch.cuda.amp.autocast() 
    else:
        return lambda: nullcontext() 
    
def mask2box(mask):
    ys, xs = np.where(mask)
    y0, y1 = ys.min(), ys.max()
    x0, x1 = xs.min(), xs.max()
    return x0, y0, x1, y1

def freeze_parameters(model,args):
    freeze_keys = get_freeze_keys(args)
    for name, param in model.named_parameters():
        if name in freeze_keys:
            param.requires_grad = False
    return model

def _select_checkpoint_state_dict(checkpoint_obj):
    if isinstance(checkpoint_obj, dict):
        if all(isinstance(v, torch.Tensor) for v in checkpoint_obj.values()):
            return checkpoint_obj
        for key in ("state_dict", "model", "teacher", "student"):
            value = checkpoint_obj.get(key, None)
            if isinstance(value, dict):
                return value
    raise RuntimeError("Unsupported checkpoint format: cannot find a valid state_dict.")


def _normalize_state_dict_keys(state_dict):
    normalized = {}
    prefixes = (
        "module.",
        "backbone.",
        "teacher.",
        "student.",
        "model.",
    )
    for key, value in state_dict.items():
        new_key = key
        changed = True
        while changed:
            changed = False
            for prefix in prefixes:
                if new_key.startswith(prefix):
                    new_key = new_key[len(prefix):]
                    changed = True
        normalized[new_key] = value
    return normalized


def _load_local_weights(model, ckpt_path, model_label):
    if not ckpt_path:
        return model
    if not os.path.isfile(ckpt_path):
        raise RuntimeError(f"{model_label} checkpoint not found: '{ckpt_path}'")

    try:
        checkpoint_obj = torch.load(ckpt_path, map_location="cpu")
    except pickle.UnpicklingError as e:
        supports_weights_only = False
        try:
            supports_weights_only = "weights_only" in inspect.signature(torch.load).parameters
        except Exception:
            supports_weights_only = False
        if supports_weights_only and "Weights only load failed" in str(e):
            checkpoint_obj = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        else:
            raise
    state_dict = _select_checkpoint_state_dict(checkpoint_obj)
    state_dict = _normalize_state_dict_keys(state_dict)

    model_state = model.state_dict()
    model_keys = set(model_state.keys())
    checkpoint_keys = set(state_dict.keys())
    matched_keys = model_keys.intersection(checkpoint_keys)
    shape_mismatches = sorted(
        key
        for key in matched_keys
        if tuple(model_state[key].shape) != tuple(state_dict[key].shape)
    )
    if shape_mismatches:
        preview = ", ".join(shape_mismatches[:8])
        raise RuntimeError(
            f"{model_label} checkpoint '{ckpt_path}' has shape mismatches for "
            f"{len(shape_mismatches)} keys (first: {preview})."
        )
    matched = len(matched_keys)
    if matched == 0:
        raise RuntimeError(
            f"{model_label} checkpoint '{ckpt_path}' has 0 matching keys with model."
        )
    matched_numel = sum(model_state[key].numel() for key in matched_keys)
    total_numel = sum(tensor.numel() for tensor in model_state.values())
    coverage = float(matched_numel) / float(max(total_numel, 1))
    min_coverage = 0.99
    if coverage < min_coverage:
        missing = sorted(model_keys - checkpoint_keys)
        unexpected = sorted(checkpoint_keys - model_keys)
        raise RuntimeError(
            f"{model_label} checkpoint coverage is only {coverage:.2%}; "
            f"required >= {min_coverage:.0%}. Missing keys={len(missing)}, "
            f"unexpected keys={len(unexpected)}."
        )

    incompat = model.load_state_dict(state_dict, strict=False)
    sha256 = hashlib.sha256()
    with open(ckpt_path, "rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            sha256.update(chunk)
    logging.info(
        "Loaded %s checkpoint: path=%s sha256=%s key_coverage=%d/%d "
        "numel_coverage=%.4f missing=%d unexpected=%d",
        model_label,
        ckpt_path,
        sha256.hexdigest(),
        matched,
        len(model_keys),
        coverage,
        len(incompat.missing_keys),
        len(incompat.unexpected_keys),
    )
    return model


def _get_vfm_arg(args, key, default=""):
    if args is None:
        return default
    return getattr(args, key, default)


def _infer_torch_hub_repo(repo_dir_name):
    try:
        hub_root = torch.hub.get_dir()
    except Exception:
        return ""
    candidate = os.path.join(hub_root, repo_dir_name)
    if os.path.isdir(candidate):
        return candidate
    return ""


class _HFLocalDINOv3Adapter(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        patch_size = int(getattr(model.config, "patch_size", 16))
        self.patch_embed = SimpleNamespace(patch_size=patch_size)
        self.num_register_tokens = int(getattr(model.config, "num_register_tokens", 0))

    def forward(self, x):
        return self.model(pixel_values=x)

    def get_intermediate_layers(self, x, reshape=False):
        outputs = self.model(pixel_values=x, return_dict=True)
        feats = outputs.last_hidden_state
        feats = feats[:, 1 + self.num_register_tokens :, :]
        bsz, num_tokens, channels = feats.shape
        patch_size = int(self.patch_embed.patch_size)
        grid_h = x.shape[-2] // patch_size
        grid_w = x.shape[-1] // patch_size
        if grid_h * grid_w != num_tokens:
            inferred = int(round(num_tokens ** 0.5))
            if inferred * inferred != num_tokens:
                raise RuntimeError(
                    "Cannot infer DINOv3 patch grid from HF model output: "
                    f"num_tokens={num_tokens}, input_shape={tuple(x.shape)}."
                )
            grid_h = inferred
            grid_w = inferred
        if reshape:
            feats = feats.transpose(1, 2).contiguous().reshape(bsz, channels, grid_h, grid_w)
        return [feats]


def _load_local_hf_dinov3(model_dir):
    if not model_dir:
        return None
    if not os.path.isdir(model_dir):
        raise RuntimeError(f"DINOv3 HF directory not found: '{model_dir}'")
    try:
        from transformers import AutoModel
    except Exception as e:
        raise RuntimeError(
            "transformers is required to load DINOv3 from a local HF directory."
        ) from e
    try:
        model = AutoModel.from_pretrained(
            model_dir,
            local_files_only=True,
            trust_remote_code=False,
        )
    except Exception as e:
        raise RuntimeError(
            f"Failed to load DINOv3 HF model from '{model_dir}'. "
            "Please ensure your transformers version supports model_type='dinov3_vit'."
        ) from e
    return _HFLocalDINOv3Adapter(model)


def build_vfm(name, args=None):
    sam_ckpts = {
        "sam-B": "sam_vit_b_01ec64.pth",
        "sam-L": "sam_vit_l_0b3195.pth", 
    }
    
    dinov2_ckpts = {
        "dinov2-L": "dinov2_vitl14_reg",
        "dinov2-B": "dinov2_vitb14_reg",
    }

    dinov3_ckpts = {
        "dinov3-S-16": "dinov3_vits16",
        "dinov3-S+-16": "dinov3_vits16plus",
        "dinov3-B-16": "dinov3_vitb16",
        "dinov3-L-16": "dinov3_vitl16",
        "dinov3-L+-16": "dinov3_vitl16plus",
        "dinov3-H+-16": "dinov3_vith16plus",
        "dinov3-7B-16": "dinov3_vit7b16",
    }

    dino_ckpts = {
        "dino-B-8": "dino_vitb8",
        "dino-B-16": "dino_vitb16",
    }

    vfm = None

    # SAM
    if name.startswith("sam"):
        if name in sam_ckpts:
            vit_type = "vit_b" if "B" in name else "vit_l"
            checkpoint_name = sam_ckpts[name]
            checkpoint_path = _get_vfm_arg(args, "vfm_sam_ckpt", checkpoint_name)
            try:
                vfm = sam_model_registry[vit_type](checkpoint=checkpoint_path).half()
            except Exception as e:
                raise RuntimeError(f"Failed to load SAM model '{name}' with checkpoint '{checkpoint_path}': {e}")
        else:
            raise NotImplementedError(f"VLM model '{name}' not supported under SAM category.")

    # DINOv2
    elif name.startswith("dinov2"):
        if name in dinov2_ckpts:
            model_name = dinov2_ckpts[name]
            local_repo = _get_vfm_arg(args, "vfm_dinov2_repo", "")
            local_ckpt = _get_vfm_arg(args, "vfm_dinov2_ckpt", "")
            if (not local_repo) and local_ckpt:
                local_repo = _infer_torch_hub_repo("facebookresearch_dinov2_main")
            try:
                if local_repo:
                    if not os.path.isdir(local_repo):
                        raise RuntimeError(f"DINOv2 local repo not found: '{local_repo}'")
                    if not local_ckpt:
                        raise RuntimeError("DINOv2 local checkpoint is required when using --vfm-dinov2-repo.")
                    vfm = torch.hub.load(
                        local_repo,
                        model_name,
                        source='local',
                        pretrained=False,
                    )
                    vfm = _load_local_weights(vfm, local_ckpt, "DINOv2")
                else:
                    if local_ckpt:
                        raise RuntimeError(
                            "Received --vfm-dinov2-ckpt but no valid local repo. "
                            "Please set --vfm-dinov2-repo to your local dinov2 repo path."
                        )
                    vfm = torch.hub.load(
                        'facebookresearch/dinov2',
                        model_name,
                        source='github'
                    )
                prec = getattr(args, 'precision', 'amp') if args is not None else 'amp'
                if prec in ('amp', 'fp16'): vfm = vfm.half()
                elif prec in ('bf16', 'amp_bf16', 'amp_bfloat16'): vfm = vfm.bfloat16()
            except Exception as e:
                raise RuntimeError(f"Failed to load DINOv2 model '{name}': {e}")
        else:
            raise NotImplementedError(f"VLM model '{name}' not supported under DINOv2 category.")

    # DINOv3
    elif name.startswith("dinov3"):
        if name in dinov3_ckpts:
            model_name = dinov3_ckpts[name]
            local_hf_dir = _get_vfm_arg(args, "vfm_dinov3_hf_dir", "")
            local_repo = _get_vfm_arg(args, "vfm_dinov3_repo", "")
            local_ckpt = _get_vfm_arg(args, "vfm_dinov3_ckpt", "")
            weights_name = str(_get_vfm_arg(args, "vfm_dinov3_weights", "LVD1689M")).strip() or "LVD1689M"
            if (not local_repo) and local_ckpt:
                local_repo = _infer_torch_hub_repo("facebookresearch_dinov3_main")
            try:
                if local_hf_dir:
                    vfm = _load_local_hf_dinov3(local_hf_dir)
                elif local_repo:
                    weights_arg = local_ckpt if local_ckpt else weights_name
                    if not os.path.isdir(local_repo):
                        raise RuntimeError(f"DINOv3 local repo not found: '{local_repo}'")
                    vfm = torch.hub.load(
                        local_repo,
                        model_name,
                        source='local',
                        weights=weights_arg,
                    )
                else:
                    weights_arg = local_ckpt if local_ckpt else weights_name
                    vfm = torch.hub.load(
                        'facebookresearch/dinov3',
                        model_name,
                        source='github',
                        weights=weights_arg,
                    )
                prec = getattr(args, 'precision', 'amp') if args is not None else 'amp'
                if prec in ('amp', 'fp16'): vfm = vfm.half()
                elif prec in ('bf16', 'amp_bf16', 'amp_bfloat16'): vfm = vfm.bfloat16()
            except Exception as e:
                raise RuntimeError(f"Failed to load DINOv3 model '{name}': {e}")
        else:
            raise NotImplementedError(f"VLM model '{name}' not supported under DINOv3 category.")

    # DINO
    elif name.startswith("dino"):
        if name in dino_ckpts:
            model_name = dino_ckpts[name]
            local_repo = _get_vfm_arg(args, "vfm_dino_repo", "")
            local_ckpt = _get_vfm_arg(args, "vfm_dino_ckpt", "")
            if (not local_repo) and local_ckpt:
                local_repo = _infer_torch_hub_repo("facebookresearch_dino_main")
            try:
                if local_repo:
                    if not os.path.isdir(local_repo):
                        raise RuntimeError(f"DINO local repo not found: '{local_repo}'")
                    if not local_ckpt:
                        raise RuntimeError("DINO local checkpoint is required when using --vfm-dino-repo.")
                    vfm = torch.hub.load(
                        local_repo,
                        model_name,
                        source='local',
                        pretrained=False,
                    )
                    vfm = _load_local_weights(vfm, local_ckpt, "DINO")
                else:
                    if local_ckpt:
                        raise RuntimeError(
                            "Received --vfm-dino-ckpt but no valid local repo. "
                            "Please set --vfm-dino-repo to your local dino repo path."
                        )
                    vfm = torch.hub.load(
                        'facebookresearch/dino',
                        model_name,
                        source='github'
                    )
                prec = getattr(args, 'precision', 'amp') if args is not None else 'amp'
                if prec in ('amp', 'fp16'): vfm = vfm.half()
                elif prec in ('bf16', 'amp_bf16', 'amp_bfloat16'): vfm = vfm.bfloat16()
            except Exception as e:
                raise RuntimeError(f"Failed to load DINO model '{name}': {e}")
        else:
            raise NotImplementedError(f"VLM model '{name}' not supported under DINO category.")

    else:
        raise NotImplementedError(f"VLM model '{name}' not supported.")

    for p in vfm.parameters():
        p.requires_grad = False

    return vfm


def get_freeze_keys(args):
    if args.model=="ViT-B-16":
        return ViTB_16_freeze_keys
    elif args.model=="ViT-L-14" or args.model=="ViT-L-14-336":
         return ViTL_14_freeze_keys
    elif args.model=="EVA02-CLIP-B-16":
        if args.mode=="qq_vfm_distill":
            return ViTB_EVA_16_qq_Distill_keys
        elif args.mode=="kk_vfm_distill":
            return ViTB_EVA_16_kk_Distill_keys
        elif args.mode=="sanity_check":
            return sanity_check_freeze_keys
        else: 
            return BASE_EVA_ViTB_16_freeze_keys
    elif args.model=="EVA02-CLIP-L-14-336":
        if args.mode=="qq_vfm_distill":
            return ViTL_EVA_14_qq_Distill_keys
        elif args.mode=="kk_vfm_distill":
            return ViTL_EVA_14_kk_Distill_keys
        elif args.mode=="sanity_check":
            return sanity_check_freeze_keys
        else: 
            return BASE_EVA_ViTL_14_freeze_keys
    elif args.model=="siglip-so400m-patch14-384":
        return siglip_384_Distill_Freeze_keys

ViTB_16_freeze_keys=[
             'visual.transformer.resblocks.11.ln_2.weight',
             'visual.transformer.resblocks.11.ln_2.bias',
             'visual.transformer.resblocks.11.mlp.c_fc.weight',
             'visual.transformer.resblocks.11.mlp.c_fc.bias',
             'visual.transformer.resblocks.11.mlp.c_proj.weight',
             'visual.transformer.resblocks.11.mlp.c_proj.bias']

ViTL_14_freeze_keys=[
             'visual.transformer.resblocks.23.ln_2.weight',
             'visual.transformer.resblocks.23.ln_2.bias',
             'visual.transformer.resblocks.23.mlp.c_fc.weight',
             'visual.transformer.resblocks.23.mlp.c_fc.bias',
             'visual.transformer.resblocks.23.mlp.c_proj.weight',
             'visual.transformer.resblocks.23.mlp.c_proj.bias']

BASE_EVA_ViTB_16_freeze_keys=[
            'logit_scale',
             'visual.blocks.11.norm2.weight',
             'visual.blocks.11.norm2.bias',
             'visual.blocks.11.mlp.w1.weight',
             'visual.blocks.11.mlp.w1.bias',
             'visual.blocks.11.mlp.w2.weight',
             'visual.blocks.11.mlp.w2.bias',
             'visual.blocks.11.mlp.w3.weight',
             'visual.blocks.11.mlp.w3.bias',
             'visual.blocks.11.mlp.ffn_ln.weight',
             'visual.blocks.11.mlp.ffn_ln.bias']

BASE_EVA_ViTL_14_freeze_keys=[
             'logit_scale',
             'visual.blocks.23.norm2.weight',
             'visual.blocks.23.norm2.bias',
             'visual.blocks.23.mlp.w1.weight',
             'visual.blocks.23.mlp.w1.bias',
             'visual.blocks.23.mlp.w2.weight',
             'visual.blocks.23.mlp.w2.bias',
             'visual.blocks.23.mlp.w3.weight',
             'visual.blocks.23.mlp.w3.bias',
             'visual.blocks.23.mlp.ffn_ln.weight',
             'visual.blocks.23.mlp.ffn_ln.bias']


sanity_check_freeze_keys=['logit_scale']
ViTB_EVA_16_qq_Distill_keys=['visual.blocks.11.attn.k_proj.weight',
                             ] + BASE_EVA_ViTB_16_freeze_keys
ViTL_EVA_14_qq_Distill_keys=['visual.blocks.23.attn.k_proj.weight',
                             ] + BASE_EVA_ViTL_14_freeze_keys
ViTB_EVA_16_kk_Distill_keys=['visual.blocks.11.attn.q_proj.weight','visual.blocks.11.attn.q_bias'] + BASE_EVA_ViTB_16_freeze_keys
ViTL_EVA_14_kk_Distill_keys=['visual.blocks.23.attn.q_proj.weight','visual.blocks.23.attn.q_bias'] + BASE_EVA_ViTL_14_freeze_keys

siglip_384_Distill_Freeze_keys=['logit_scale',
                                'logit_bias',
                                'vision_model.head.probe',
                                # 'vision_model.head.attention.out_proj.weight',
                                # 'vision_model.head.attention.out_proj.bias',
                                # 'vision_model.head.layernorm.weight',
                                # 'vision_model.head.layernorm.bias',
                                # 'vision_model.head.mlp.fc1.weight',
                                # 'vision_model.head.mlp.fc1.bias',
                                # 'vision_model.head.mlp.fc2.weight',
                                # 'vision_model.head.mlp.fc2.bias',
                                ]
