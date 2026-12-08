"""Structure-Guided Semantic Refinement (SGSR) operators.

Supports three operator modes controlled by `sgsr_mode`:
1. `v1_dual`:
   Dual-Anchor Structural Coherence Gate + Two-Moment Variance-Preserving Response
   Calibration + Salience-Weighted Operator Kernel Alignment.
2. `sp_omni`:
   Top-K semantic-partitioned DINOv2 neighbor consolidation over foreground and
   background partitions, paired with a Teacher-Tethered EMA anchor.
3. `sp_softmax`:
   Resolution-invariant, scale-adaptive continuous Softmax-Markov operator:
   - Continuous Softmax Seed & Contrastive Measure:
       p_k^+ = Softmax(R_tilde_k / tau_+),  p_k^- = Softmax(-R_tilde_k / tau_-)
       G_k   = (p_k^+ - beta * p_k^-) S_b
   - Continuous Rayleigh Coherence Gate:
       chi_k = clamp(((p_k^+)^T S_coh p_k^+ - mean(p_k^+ S_b)) / tau_coh, chi_min, 1.0)
   - Semantic-Partitioned Softmax-Markov Transition Kernel:
       Pi_b(i, j) = <p_fg(i) q_hat(i), p_fg(j) q_hat(j)> + (1 - p_fg(i))(1 - p_fg(j))
       w_b(i, j)  = 1_{j != i} * Pi_b(i, j) * exp((S_b(i, j) - tau_piv) / tau_markov)
"""

from __future__ import annotations

import copy
import json
import math
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from open_clip import get_tokenizer


STD_EPS = 1e-6


@dataclass(frozen=True)
class OperatorSGSRDiagnostics:
    loss_total: torch.Tensor
    loss_kernel: torch.Tensor
    loss_action: torch.Tensor
    loss_omni: torch.Tensor
    loss_action_kl: torch.Tensor
    loss_action_zhuber: torch.Tensor
    warmup_scale: torch.Tensor
    coherence_mean: torch.Tensor
    fg_fraction_mean: torch.Tensor
    valid_queries: torch.Tensor
    ref_std_mean: torch.Tensor
    target_std_mean: torch.Tensor
    target_mean_err_max: torch.Tensor
    target_std_err_max: torch.Tensor
    stuff_modes_mean: Optional[torch.Tensor] = None
    purified_dense: Optional[torch.Tensor] = None
    bg_mass_map: Optional[torch.Tensor] = None
    part_map: Optional[torch.Tensor] = None
    loss_vl_dense: Optional[torch.Tensor] = None
    vl_text_bank: Optional[torch.Tensor] = None
    vl_slot_valid: Optional[torch.Tensor] = None
    vl_hub_shift: Optional[torch.Tensor] = None
    vl_target_map: Optional[torch.Tensor] = None
    sem_optim_loss: Optional[torch.Tensor] = None
    vl_num_pos_slots: int = 0
    vl_coverage_mean: Optional[torch.Tensor] = None


class VisualEMA(nn.Module):
    """Lightweight EMA wrapper around ONLY the visual encoder, with optional frozen-teacher tether."""

    def __init__(
        self,
        visual_module: nn.Module,
        base_decay: float = 0.999,
        teacher_tether: float = 0.0,
    ):
        super().__init__()
        self.visual = copy.deepcopy(visual_module)
        self.visual.eval()
        for param in self.visual.parameters():
            param.requires_grad = False
        self.base_decay = float(base_decay)
        self.teacher_tether = float(max(0.0, min(0.9, teacher_tether)))
        self.num_updates = 0

    @torch.no_grad()
    def update(
        self,
        student_visual: nn.Module,
        teacher_visual: Optional[nn.Module] = None,
        decay: Optional[float] = None,
    ) -> float:
        self.num_updates += 1
        if decay is None:
            dynamic = min(
                self.base_decay,
                (1.0 + float(self.num_updates)) / (10.0 + float(self.num_updates)),
            )
            eff_decay = max(0.95, dynamic) if self.base_decay >= 0.95 else self.base_decay
        else:
            eff_decay = float(decay)

        tether = self.teacher_tether if teacher_visual is not None else 0.0
        ema_params = dict(self.visual.named_parameters())
        tea_params = dict(teacher_visual.named_parameters()) if tether > 0.0 else {}

        for name, s_param in student_visual.named_parameters():
            e_param = ema_params.get(name)
            if e_param is None:
                continue
            s_data = s_param.detach().data
            t_param = tea_params.get(name)
            if tether > 0.0 and t_param is not None and t_param.shape == s_data.shape:
                # Fixed point: (1 - tether) * EMA(student) + tether * teacher
                e_param.data.mul_(eff_decay)
                e_param.data.add_(s_data, alpha=(1.0 - eff_decay) * (1.0 - tether))
                e_param.data.add_(t_param.detach().data, alpha=(1.0 - eff_decay) * tether)
            else:
                e_param.data.mul_(eff_decay).add_(s_data, alpha=1.0 - eff_decay)

        ema_buffers = dict(self.visual.named_buffers())
        for name, s_buf in student_visual.named_buffers():
            e_buf = ema_buffers.get(name)
            if e_buf is not None and e_buf.dtype.is_floating_point:
                e_buf.data.mul_(eff_decay).add_(s_buf.detach().data, alpha=1.0 - eff_decay)
            elif e_buf is not None:
                e_buf.data.copy_(s_buf.detach().data)
        return eff_decay

    @torch.no_grad()
    def encode_dense(self, images: torch.Tensor, mode: str = "qq") -> torch.Tensor:
        infer_mode = _strip_distill_mode(mode)
        out = self.visual.encode_dense(images, keep_shape=True, mode=infer_mode)
        if isinstance(out, (tuple, list)):
            out = out[0]
        return F.normalize(out, dim=1)


def _strip_distill_mode(mode: str) -> str:
    mode = str(mode)
    if mode.endswith("_vfm_distill"):
        return mode[: -len("_vfm_distill")]
    if mode == "sanity_check":
        return "vanilla"
    return mode


def compute_warmup_scale(
    progress_epochs: float,
    start_epoch: float = 0.0,
    ramp_epochs: float = 0.5,
) -> float:
    """Smooth cosine warmup gate in [0, 1] for the semantic action branch."""
    p = float(progress_epochs)
    s = float(start_epoch)
    r = float(ramp_epochs)
    if p < s:
        return 0.0
    if r <= 0.0 or p >= s + r:
        return 1.0
    frac = (p - s) / r
    return 0.5 * (1.0 - math.cos(math.pi * frac))


def _masked_spatial_moments(
    values: torch.Tensor, support: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Population mean, population std, and zero-masked centered values on support [..., N]."""
    mask_f = support.to(dtype=values.dtype)
    count = mask_f.sum(dim=-1, keepdim=True).clamp_min(1.0)
    mean = (values * mask_f).sum(dim=-1, keepdim=True) / count
    centered = torch.where(support, values - mean, torch.zeros_like(values))
    var = (centered.square() * mask_f).sum(dim=-1, keepdim=True) / count
    std = var.clamp_min(0.0).sqrt()
    return mean.squeeze(-1), std.squeeze(-1), centered


def _zero_mean_drift_reparam(r_map: torch.Tensor, valid_patch: torch.Tensor) -> torch.Tensor:
    """Zero-mean-drift logit reparameterization over valid spatial tokens [B, M, N].

    Forward value on valid tokens equals `r_map` identically (`r - r_bar + sg(r_bar)`),
    while backward gradient satisfies exact zero spatial sum `\\sum_i dL/dr_c(i) == 0`
    for every concept slot `c` and exact zero gradient on padded tokens.
    """
    vp_bool = (valid_patch.to(device=r_map.device) > 0.5)[:, None, :]
    vp_f = vp_bool.to(dtype=r_map.dtype)
    vp_cnt = vp_f.sum(dim=-1, keepdim=True).clamp_min(1.0)
    r_bar = (r_map * vp_f).sum(dim=-1, keepdim=True) / vp_cnt
    reparam = r_map - r_bar + r_bar.detach()
    return torch.where(vp_bool, reparam, torch.zeros_like(r_map))


def _weighted_zero_mean_drift_reparam(
    r_map: torch.Tensor, weights: torch.Tensor, valid_patch: torch.Tensor
) -> torch.Tensor:
    """Weighted zero-mean-drift logit reparameterization over active foreground tokens [B, M, N].

    Subtracts the `weights`-weighted spatial mean `r_bar_w = (\\sum_j w_j r_j) / (\\sum_j w_j)`
    with stop-grad restoration (`r - r_bar_w + sg(r_bar_w)`). Guarantees simultaneously:
      1) Exact forward identity `r_tilde == r` on all valid tokens;
      2) Exact zero global spatial-sum gradient `\\sum_{m=1}^N dL/dr_c(m) == 0` for ANY loss `L(r_tilde)`;
      3) Exact zero gradient `dL/dr_c(m) == 0` on every ungrounded/uncertain token where `w_m == 0`
         whenever `L` weights token losses by `w_i` (preventing negative-concept hallucination push on background).
    """
    vp_bool = (valid_patch.to(device=r_map.device) > 0.5)[:, None, :]
    vp_f = vp_bool.to(dtype=r_map.dtype)
    w_eff = torch.where(
        vp_bool,
        weights.to(device=r_map.device, dtype=r_map.dtype).clamp_min(0.0)[:, None, :],
        torch.zeros_like(vp_f),
    )
    w_sum = w_eff.sum(dim=-1, keepdim=True)
    has_w = w_sum > 1e-6
    vp_cnt = vp_f.sum(dim=-1, keepdim=True).clamp_min(1.0)
    r_bar_unif = (r_map * vp_f).sum(dim=-1, keepdim=True) / vp_cnt
    r_bar_w = (r_map * w_eff).sum(dim=-1, keepdim=True) / w_sum.clamp_min(1e-6)
    r_bar = torch.where(has_w, r_bar_w, r_bar_unif)
    reparam = r_map - r_bar + r_bar.detach()
    return torch.where(vp_bool, reparam, torch.zeros_like(r_map))


def _align_dense_to_grid(dense: torch.Tensor, target_hw: Tuple[int, int]) -> torch.Tensor:
    """Align [B, C, H, W] dense features to target_hw and L2-normalize along C."""
    th, tw = int(target_hw[0]), int(target_hw[1])
    x = dense.float()
    if x.shape[-2:] != (th, tw):
        x = F.interpolate(x, size=(th, tw), mode="bilinear", align_corners=False)
    return F.normalize(x, dim=1)


def build_coco_category_embeddings(
    teacher_model: nn.Module,
    model_name: str,
    coco_json_path: str,
    prompt_template: str,
    device: torch.device,
) -> torch.Tensor:
    """Encode sorted COCO image-level category names using the frozen CLIP text tower."""
    with open(coco_json_path, "r", encoding="utf-8") as handle:
        raw = json.load(handle)
    categories = sorted(raw.get("categories", []), key=lambda item: int(item["id"]))
    if not categories:
        raise ValueError(f"No categories found in {coco_json_path}.")
    prompts = [prompt_template.format(str(cat["name"]).strip()) for cat in categories]
    tokenizer = get_tokenizer(model_name)
    tokens = tokenizer(prompts).to(device=device)
    with torch.no_grad():
        feats = teacher_model.encode_text(tokens, normalize=True).float()
        feats = F.normalize(feats, dim=-1)
    return feats.detach()


class OpenVocabConceptGrounder:
    """Zero-Annotation Open-Vocabulary Self-Grounded Concept Sensor & VFM Verifier (OS-SGSR).

    Replaces per-image human category tags (`instances_train2017`) with 100% label-free
    self-grounding over a fixed, benchmark-agnostic Basic-Level Open Visual Lexicon
    (240 everyday Thing nouns + 140 everyday Stuff/surface/scene nouns):
      1. Multi-Crop Native-CLIP + Dense Local Softmax Sensing (zero extra ViT forwards
         by reusing `teacher_crop_features` from pure-grid L_sd/CISC) with online EMA
         logit hubness de-biasing.
      2. Frozen DINOv2 Graph-Rayleigh Coherence Verification (`intra_S - global_S`) to
         reject CLIP hallucinations without spatial support.
      3. Prompt-Cone Centered Text Orthogonality + Sparse Positive-Excess Footprint NMS
         to select up to `K` non-overlapping Thing & Stuff anchors per image.
    """

    def __init__(
        self,
        *,
        teacher_model: nn.Module,
        model_name: str,
        lexicon_json_path: str,
        device: torch.device,
        hub_ema_decay: float = 0.99,
        hub_beta: float = 0.50,
        crop_temp: float = 0.020,
        dense_temp: float = 0.025,
        crop_mix: float = 0.65,
        min_prob: float = 0.07,
        min_rayleigh: float = 0.12,
        txt_nms_tau: float = 0.60,
        foot_nms_tau: float = 0.45,
        cand_pool: int = 24,
        role_balanced: bool = False,
        compositional: bool = False,
        ssa_enable: bool = False,
        syn_neg_guard_only: bool = False,
        syn_min_cos: float = 0.85,
        syn_min_margin: float = 0.05,
        syn_max_variants: int = 8,
    ):
        with open(lexicon_json_path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        concepts = payload.get("concepts", [])
        if not concepts:
            raise ValueError(f"Empty open lexicon in {lexicon_json_path}.")
        templates = payload.get("prompt_templates") or [
            "a photo of {}",
            "a photo of {} in the scene",
            "a close-up photo of {}",
        ]
        self.concept_names = [str(c["name"]).strip() for c in concepts]
        v_cnt = len(self.concept_names)
        is_stuff_list = [str(c.get("kind", "")).strip().lower() == "stuff" for c in concepts]
        self.is_stuff = torch.tensor(is_stuff_list, dtype=torch.bool, device=device)

        tokenizer = get_tokenizer(model_name)
        with torch.no_grad():
            tpl_embeds = []
            for tpl in templates:
                prompts = [str(tpl).format(name) for name in self.concept_names]
                tokens = tokenizer(prompts).to(device=device)
                emb = teacher_model.encode_text(tokens, normalize=True).float()
                tpl_embeds.append(F.normalize(emb, dim=-1))
            e_raw = F.normalize(torch.stack(tpl_embeds, dim=0).mean(dim=0), dim=-1)
            e_mean = e_raw.mean(dim=0, keepdim=True)
            e_centered = F.normalize(e_raw - e_mean, dim=-1)
            sim_txt = torch.matmul(e_centered, e_centered.transpose(0, 1))

            self.base_text_embeddings = e_raw.detach()
            dim_c = int(e_raw.shape[-1])
            s_cap = max(1, int(syn_max_variants))
            eye_v = torch.eye(v_cnt, dtype=torch.bool, device=device)

            if bool(ssa_enable):
                # 1. Teacher multi-template + concise visual-definition anchor t_k^T
                def_tpl = str(
                    payload.get("teacher_definition_template", "a photo of {name}, {visual_definition}")
                )
                def_prompts: List[str] = []
                def_idx: List[int] = []
                for k_i, c_item in enumerate(concepts):
                    vdef = str(c_item.get("visual_definition", "") or "").strip()
                    if vdef and bool(c_item.get("definition_admitted", True)):
                        def_prompts.append(def_tpl.format(name=self.concept_names[k_i], visual_definition=vdef))
                        def_idx.append(k_i)
                t_tea = e_raw.clone()
                if def_prompts:
                    def_toks = tokenizer(def_prompts).to(device=device)
                    e_def_sub = F.normalize(teacher_model.encode_text(def_toks, normalize=True).float(), dim=-1)
                    sim_def_all = torch.matmul(e_def_sub, e_raw.transpose(0, 1))  # [M_def, V]
                    for m_i, k_i in enumerate(def_idx):
                        c_self = float(sim_def_all[m_i, k_i].item())
                        row_other = sim_def_all[m_i].clone()
                        row_other[k_i] = -2.0
                        c_other = float(row_other.max().item())
                        if c_self >= float(syn_min_cos) and (c_self - c_other) >= float(syn_min_margin):
                            t_tea[k_i] = F.normalize(0.5 * e_raw[k_i] + 0.5 * e_def_sub[m_i], dim=-1)

                # 2. Student stochastic synonym & concise-template bank T_syn in R^{V x S_cap x D}
                syn_bank = tpl_embeds[0][:, None, :].repeat(1, s_cap, 1)
                syn_counts = torch.ones((v_cnt,), dtype=torch.long, device=device)
                syn_valid = torch.zeros((v_cnt, s_cap), dtype=torch.bool, device=device)
                syn_valid[:, 0] = True

                cand_prompts: List[str] = []
                cand_owners: List[int] = []
                for k_i, c_item in enumerate(concepts):
                    raw_syns = c_item.get("synonyms") or []
                    for s_word in raw_syns:
                        s_clean = str(s_word).strip()
                        if not s_clean or s_clean.lower() == self.concept_names[k_i].lower():
                            continue
                        cand_prompts.append(str(templates[0]).format(s_clean))
                        cand_owners.append(k_i)

                per_k_admitted: List[List[torch.Tensor]] = [[] for _ in range(v_cnt)]
                if cand_prompts:
                    syn_chunks = []
                    for st in range(0, len(cand_prompts), 512):
                        s_toks = tokenizer(cand_prompts[st : st + 512]).to(device=device)
                        s_emb = F.normalize(teacher_model.encode_text(s_toks, normalize=True).float(), dim=-1)
                        syn_chunks.append(s_emb)
                    e_syn_cand = torch.cat(syn_chunks, dim=0)
                    sim_syn_all = torch.matmul(e_syn_cand, e_raw.transpose(0, 1))
                    for m_i, k_i in enumerate(cand_owners):
                        if len(per_k_admitted[k_i]) >= s_cap - 1:
                            continue
                        c_self = float(sim_syn_all[m_i, k_i].item())
                        row_other = sim_syn_all[m_i].clone()
                        row_other[k_i] = -2.0
                        c_other = float(row_other.max().item())
                        if c_self >= float(syn_min_cos) and (c_self - c_other) >= float(syn_min_margin):
                            per_k_admitted[k_i].append(e_syn_cand[m_i])

                # Also allow additional canonical templates ("in the scene", "close-up") when margin-safe
                for tpl_t in tpl_embeds[1:]:
                    sim_tpl_all = torch.matmul(tpl_t, e_raw.transpose(0, 1))
                    c_self_vec = sim_tpl_all.diagonal()
                    c_other_vec = sim_tpl_all.masked_fill(eye_v, -2.0).amax(dim=-1)
                    ok_vec = (c_self_vec >= float(syn_min_cos)) & ((c_self_vec - c_other_vec) >= float(syn_min_margin))
                    for k_i in torch.where(ok_vec)[0].tolist():
                        if len(per_k_admitted[k_i]) < s_cap - 1:
                            per_k_admitted[k_i].append(tpl_t[k_i])

                for k_i in range(v_cnt):
                    extras = per_k_admitted[k_i][: max(0, s_cap - 1)]
                    for sl_idx, vec in enumerate(extras, start=1):
                        syn_bank[k_i, sl_idx] = vec
                        syn_valid[k_i, sl_idx] = True
                    syn_counts[k_i] = 1 + len(extras)

                # 3. Synonym-aware negative distractor exclusion matrix [V, V]
                all_variants = torch.cat([t_tea[:, None, :], syn_bank], dim=1)  # [V, 1 + S_cap, D]
                all_valid = torch.cat(
                    [torch.ones((v_cnt, 1), dtype=torch.bool, device=device), syn_valid], dim=1
                )
                v_cent = F.normalize(all_variants - e_mean[:, None, :], dim=-1)
                flat_cent = v_cent.reshape(v_cnt * (1 + s_cap), dim_c)
                pair_all = torch.matmul(flat_cent, flat_cent.transpose(0, 1)).view(
                    v_cnt, 1 + s_cap, v_cnt, 1 + s_cap
                )
                pair_valid_4d = all_valid[:, :, None, None] & all_valid[None, None, :, :]
                pair_max = pair_all.masked_fill(~pair_valid_4d, -2.0).amax(dim=(1, 3))
                sim_neg_guard = torch.maximum(sim_txt, pair_max)
            elif bool(syn_neg_guard_only):
                # Canonical 80-template anchor shared identically by teacher & student (zero irreducible KL/regression floor!),
                # while still building synonym-aware negative exclusion mask `sim_txt_neg_guard` from syn380.
                t_tea = e_raw
                syn_bank = e_raw[:, None, :]
                syn_counts = torch.ones((v_cnt,), dtype=torch.long, device=device)

                guard_bank = e_raw[:, None, :].repeat(1, s_cap, 1)
                guard_valid = torch.zeros((v_cnt, s_cap), dtype=torch.bool, device=device)
                guard_valid[:, 0] = True
                cand_prompts_g: List[str] = []
                cand_owners_g: List[int] = []
                for k_i, c_item in enumerate(concepts):
                    for s_word in (c_item.get("synonyms") or []):
                        s_clean = str(s_word).strip()
                        if not s_clean or s_clean.lower() == self.concept_names[k_i].lower():
                            continue
                        cand_prompts_g.append(str(templates[0]).format(s_clean))
                        cand_owners_g.append(k_i)
                per_k_guard: List[List[torch.Tensor]] = [[] for _ in range(v_cnt)]
                if cand_prompts_g:
                    g_chunks = []
                    for st in range(0, len(cand_prompts_g), 512):
                        s_toks = tokenizer(cand_prompts_g[st : st + 512]).to(device=device)
                        s_emb = F.normalize(teacher_model.encode_text(s_toks, normalize=True).float(), dim=-1)
                        g_chunks.append(s_emb)
                    e_guard_cand = torch.cat(g_chunks, dim=0)
                    sim_g_all = torch.matmul(e_guard_cand, e_raw.transpose(0, 1))
                    for m_i, k_i in enumerate(cand_owners_g):
                        if len(per_k_guard[k_i]) >= s_cap - 1:
                            continue
                        c_self = float(sim_g_all[m_i, k_i].item())
                        # Do NOT apply cross-concept margin filter here: synonyms bridging two close
                        # lexicon concepts (margin ~ 0) are the exact false-negative pairs `sim_txt_neg_guard`
                        # must exclude during negative distractor mining!
                        if c_self >= 0.65:
                            per_k_guard[k_i].append(e_guard_cand[m_i])
                for k_i in range(v_cnt):
                    extras = per_k_guard[k_i][: max(0, s_cap - 1)]
                    for sl_idx, vec in enumerate(extras, start=1):
                        guard_bank[k_i, sl_idx] = vec
                        guard_valid[k_i, sl_idx] = True
                g_cent = F.normalize(guard_bank - e_mean[:, None, :], dim=-1)
                flat_g = g_cent.reshape(v_cnt * s_cap, dim_c)
                pair_g = torch.matmul(flat_g, flat_g.transpose(0, 1)).view(v_cnt, s_cap, v_cnt, s_cap)
                pv_g = guard_valid[:, :, None, None] & guard_valid[None, None, :, :]
                pair_g_max = pair_g.masked_fill(~pv_g, -2.0).amax(dim=(1, 3))
                sim_neg_guard = torch.maximum(sim_txt, pair_g_max)
            else:
                t_tea = e_raw
                syn_bank = e_raw[:, None, :]
                syn_counts = torch.ones((v_cnt,), dtype=torch.long, device=device)
                sim_neg_guard = sim_txt

        self.text_embeddings = t_tea.detach()          # [V, C] (Teacher anchor t_k^T)
        self.syn_embeddings = syn_bank.detach()        # [V, S, C] (Student SSA bank T_syn)
        self.syn_counts = syn_counts.detach()          # [V]
        self.sim_txt_centered = sim_txt.detach()       # [V, V]
        self.sim_txt_neg_guard = sim_neg_guard.detach()
        self.ssa_enable = bool(ssa_enable)
        self.hub_logit_ema: Optional[torch.Tensor] = None
        self.mean_feat_ema: Optional[torch.Tensor] = None
        self.hub_ema_decay = float(hub_ema_decay)
        self.hub_beta = float(hub_beta)
        self.crop_temp = float(max(crop_temp, 1e-3))
        self.dense_temp = float(max(dense_temp, 1e-3))
        self.crop_mix = float(max(0.0, min(1.0, crop_mix)))
        self.min_prob = float(min_prob)
        self.min_rayleigh = float(min_rayleigh)
        self.txt_nms_tau = float(txt_nms_tau)
        self.foot_nms_tau = float(foot_nms_tau)
        self.cand_pool = int(max(4, cand_pool))
        self.role_balanced = bool(role_balanced)
        self.compositional = bool(compositional)

    @torch.no_grad()
    def ground_batch(
        self,
        *,
        reference_dense: torch.Tensor,
        vfm_affinity: torch.Tensor,
        vfm_hw: Tuple[int, int],
        max_categories: int = 8,
        teacher_crop_features: Optional[torch.Tensor] = None,
        crop_counts_per_image: Optional[Sequence[int]] = None,
        spatial_valid: Optional[torch.Tensor] = None,
        num_neg_concepts: int = 0,
        neg_syn_tau: float = 0.35,
        return_vl_pack: bool = False,
        semihard_neg_mining: bool = False,
        semihard_start_rank: int = 8,
    ):
        device = reference_dense.device
        bsz, num_tokens, _ = vfm_affinity.shape
        num_vocab = int(self.text_embeddings.shape[0])
        k_max = max(1, int(max_categories))

        if spatial_valid is None:
            valid_patch = torch.ones((bsz, num_tokens), dtype=torch.bool, device=device)
        else:
            raw_valid = spatial_valid.to(device=device) > 0.5
            empty_rows = ~raw_valid.any(dim=-1, keepdim=True)
            valid_patch = torch.where(empty_rows, torch.ones_like(raw_valid), raw_valid)

        with torch.autocast(device_type=device.type, enabled=False):
            ref_aligned = _align_dense_to_grid(reference_dense.detach(), vfm_hw)
            ref_flat = F.normalize(ref_aligned.float().flatten(2).transpose(1, 2), dim=-1)  # [B, N, C]
            r_raw = torch.matmul(ref_flat, self.text_embeddings.transpose(0, 1))             # [B, N, V]

            # Update online cross-batch hubness logit & mean-feature baseline over valid spatial tokens
            vp_float = valid_patch.float()
            vp_denom = vp_float.sum().clamp_min(1.0)
            batch_mean_feat = (ref_flat * vp_float[:, :, None]).sum(dim=(0, 1)) / vp_denom
            batch_mean_logit = (r_raw * vp_float[:, :, None]).sum(dim=(0, 1)) / vp_denom
            if dist.is_available() and dist.is_initialized():
                dist.all_reduce(batch_mean_feat, op=dist.ReduceOp.AVG)
                dist.all_reduce(batch_mean_logit, op=dist.ReduceOp.AVG)
            if self.hub_logit_ema is None:
                self.hub_logit_ema = batch_mean_logit.detach().clone()
                self.mean_feat_ema = batch_mean_feat.detach().clone()
            else:
                self.hub_logit_ema.mul_(self.hub_ema_decay).add_(
                    batch_mean_logit.detach(), alpha=1.0 - self.hub_ema_decay
                )
                self.mean_feat_ema.mul_(self.hub_ema_decay).add_(
                    batch_mean_feat.detach(), alpha=1.0 - self.hub_ema_decay
                )

            hub_shift = self.hub_beta * self.hub_logit_ema
            r_deb = r_raw - hub_shift[None, None, :]
            p_dense = F.softmax(r_deb / self.dense_temp, dim=-1) * vp_float[:, :, None]
            if self.role_balanced or self.compositional:
                # Scale-matched dense peak sensing: top-6 patches (~0.17% area) for compact Thing
                # objects so small 6-patch instances are not diluted 4x by 18 background patches,
                # and top-20/24 patches for regional Stuff surfaces.
                q_thing = min(6, num_tokens)
                q_stuff = min(20 if self.compositional else 24, num_tokens)
                p_top_thing = p_dense.topk(q_thing, dim=1).values.mean(dim=1)
                p_top_stuff = p_dense.topk(q_stuff, dim=1).values.mean(dim=1)
                p_top_dense = torch.where(self.is_stuff[None, :], p_top_stuff, p_top_thing)
            else:
                q_top = min(24, num_tokens)
                p_top_dense = p_dense.topk(q_top, dim=1).values.mean(dim=1)  # [B, V]

            if (
                teacher_crop_features is not None
                and teacher_crop_features.numel() > 0
                and crop_counts_per_image is not None
                and len(crop_counts_per_image) == bsz
                and sum(int(x) for x in crop_counts_per_image) == int(teacher_crop_features.shape[0])
            ):
                c_norm = F.normalize(teacher_crop_features.detach().float(), dim=-1)
                c_deb = torch.matmul(c_norm, self.text_embeddings.transpose(0, 1)) - hub_shift[None, :]
                p_crop_all = F.softmax(c_deb / self.crop_temp, dim=-1)
                scores = p_top_dense.clone()
                offset = 0
                for b_idx, cnt in enumerate(crop_counts_per_image):
                    cnt_i = int(cnt)
                    if cnt_i > 0:
                        p_crop_b = p_crop_all[offset : offset + cnt_i].amax(dim=0)
                        if self.compositional:
                            # Bayesian Noisy-OR sensor fusion: co-occurring small Thing objects inside
                            # shared grid tiles are recalled cleanly via dense local peak evidence
                            # without 0.35x linear dilution when a larger object dominates the tile CLS.
                            scores[b_idx] = 1.0 - (1.0 - p_crop_b) * (1.0 - 0.85 * p_top_dense[b_idx])
                        else:
                            scores[b_idx] = self.crop_mix * p_crop_b + (1.0 - self.crop_mix) * p_top_dense[b_idx]
                        offset += cnt_i
            else:
                scores = p_top_dense

            if self.role_balanced or self.compositional:
                # Stratified candidate pool so large Stuff regions never crowd out small/co-occurring Thing objects
                n_stuff_all = int(self.is_stuff.sum().item())
                n_thing_all = num_vocab - n_stuff_all
                c_thing = min(24 if self.compositional else 20, max(1, n_thing_all))
                c_stuff = min(14 if self.compositional else 12, max(1, n_stuff_all))
                scores_thing = scores.masked_fill(self.is_stuff[None, :], -1.0)
                scores_stuff = scores.masked_fill(~self.is_stuff[None, :], -1.0)
                tv, ti = scores_thing.topk(c_thing, dim=-1)
                sv, si = scores_stuff.topk(c_stuff, dim=-1)
                cand_vals = torch.cat([tv, sv], dim=-1)
                cand_idx = torch.cat([ti, si], dim=-1)
                c_pool = int(cand_idx.shape[1])
            else:
                c_pool = min(self.cand_pool, num_vocab)
                cand_vals, cand_idx = scores.topk(c_pool, dim=-1)  # [B, C_cand]

            # Gather [B, C_cand, N] raw spatial responses for candidate concepts
            r_sub = r_raw.gather(2, cand_idx[:, None, :].expand(bsz, num_tokens, c_pool)).transpose(1, 2)
            r_sub_masked = r_sub.masked_fill(~valid_patch[:, None, :], -1e4)

            pair_valid = valid_patch[:, :, None] & valid_patch[:, None, :]
            s_clean = torch.where(pair_valid, vfm_affinity.detach().float(), 0.0)
            s_exp = s_clean[:, None, :, :].expand(bsz, c_pool, num_tokens, num_tokens)
            valid_counts = valid_patch.sum(dim=-1, keepdim=True).clamp_min(1).float()  # [B, 1]

            if self.role_balanced or self.compositional:
                # Scale-adaptive Rayleigh verification: k=6 core patches for Thing, k=16 for Stuff
                k_big = min(16, num_tokens)
                k_sml = min(6, num_tokens)
                pos_idx_big = r_sub_masked.topk(k_big, dim=-1).indices  # [B, C_cand, k_big]
                seed_rows_big = s_exp.gather(2, pos_idx_big[:, :, :, None].expand(bsz, c_pool, k_big, num_tokens))
                intra_big = seed_rows_big.gather(3, pos_idx_big[:, :, None, :].expand(bsz, c_pool, k_big, k_big))
                eye_big = torch.eye(k_big, dtype=torch.bool, device=device)[None, None, :, :]
                mean_intra_big = intra_big.masked_fill(eye_big, 0.0).sum(dim=(-2, -1)) / float(max(1, k_big * (k_big - 1)))
                glob_big = (seed_rows_big * valid_patch[:, None, None, :].float()).sum(dim=-1).mean(dim=-1) / valid_counts
                ray_big = mean_intra_big - glob_big

                seed_rows_sml = seed_rows_big[:, :, :k_sml, :]
                intra_sml = intra_big[:, :, :k_sml, :k_sml]
                eye_sml = torch.eye(k_sml, dtype=torch.bool, device=device)[None, None, :, :]
                mean_intra_sml = intra_sml.masked_fill(eye_sml, 0.0).sum(dim=(-2, -1)) / float(max(1, k_sml * (k_sml - 1)))
                glob_sml = (seed_rows_sml * valid_patch[:, None, None, :].float()).sum(dim=-1).mean(dim=-1) / valid_counts
                ray_sml = mean_intra_sml - glob_sml

                cand_is_stuff = self.is_stuff[cand_idx]  # [B, C_cand]
                rayleigh = torch.where(cand_is_stuff, ray_big, ray_sml)
            else:
                k_seed = min(16, num_tokens)
                pos_idx = r_sub_masked.topk(k_seed, dim=-1).indices  # [B, C_cand, k_seed]
                seed_rows = s_exp.gather(2, pos_idx[:, :, :, None].expand(bsz, c_pool, k_seed, num_tokens))
                intra_s = seed_rows.gather(3, pos_idx[:, :, None, :].expand(bsz, c_pool, k_seed, k_seed))
                eye_k = torch.eye(k_seed, dtype=torch.bool, device=device)[None, None, :, :]
                if k_seed > 1:
                    intra_mean = intra_s.masked_fill(eye_k, 0.0).sum(dim=(-2, -1)) / float(k_seed * (k_seed - 1))
                else:
                    intra_mean = intra_s.mean(dim=(-2, -1))
                glob_mean = (seed_rows * valid_patch[:, None, None, :].float()).sum(dim=-1).mean(dim=-1) / valid_counts
                rayleigh = intra_mean - glob_mean  # [B, C_cand]

            # Sparse positive-excess spatial footprints (0 outside active support -> disjoint concepts have 0 overlap)
            sup_c = valid_patch[:, None, :].expand(bsz, c_pool, num_tokens)
            _, std_c, centered_c = _masked_spatial_moments(r_sub, sup_c)
            z_c = torch.where(sup_c, centered_c / std_c.clamp_min(STD_EPS)[:, :, None], 0.0)
            txt_sim = self.sim_txt_centered[cand_idx[:, :, None], cand_idx[:, None, :]]  # [B, C_cand, C_cand]
            if self.compositional:
                # Exact O(B*C^2) L1-identity Soft-IoU NMS: suppresses duplicate labels on the same scale/object
                # (IoU > 0.50) while preserving part-whole & container-content Thing pairs (tray+orange,
                # vase+flower, person+backpack, table+cup), paired with Local Patch Dominance verification
                # (rejecting runner-up hallucinations like zebra-on-giraffe or cup-on-vase where another
                # concept is >2.2x more probable on candidate c's own core patches) and synonym NMS (0.42).
                m_soft = (F.relu(z_c - 0.75) / 1.75).clamp(0.0, 1.0)
                l1_sum = m_soft.sum(dim=-1)  # [B, C_cand]
                pair_sum = l1_sum[:, :, None] + l1_sum[:, None, :]
                l1_diff = torch.cdist(m_soft, m_soft, p=1.0)
                foot_iou = (pair_sum - l1_diff).clamp_min(0.0) / (pair_sum + l1_diff).clamp_min(1e-6)
                eff_txt_tau = min(self.txt_nms_tau, 0.42)
                conflict_mat = ((txt_sim > eff_txt_tau) | (foot_iou > 0.50)).cpu()

                p_patch_max = p_dense.amax(dim=-1).clamp_min(1e-6)  # [B, N]
                p_sub = p_dense.gather(2, cand_idx[:, None, :].expand(bsz, num_tokens, c_pool)).transpose(1, 2)
                core_idx = pos_idx_big[:, :, :k_sml]  # [B, C_cand, 6]
                p_core_c = p_sub.gather(2, core_idx).mean(dim=-1)
                p_core_m = p_patch_max[:, None, :].expand(bsz, c_pool, num_tokens).gather(2, core_idx).mean(dim=-1)
                local_dom = p_core_c / p_core_m.clamp_min(1e-6)
                eff_min_p = max(self.min_prob, 0.10)
                valid_cand = (cand_vals >= eff_min_p) & (rayleigh >= self.min_rayleigh) & (local_dom >= 0.58)
            else:
                m_unit = F.normalize(F.relu(z_c - 0.75), dim=-1, eps=1e-6)  # [B, C_cand, N]
                foot_sim = torch.bmm(m_unit, m_unit.transpose(1, 2))  # [B, C_cand, C_cand]
                conflict_mat = ((txt_sim > self.txt_nms_tau) | (foot_sim > self.foot_nms_tau)).cpu()
                valid_cand = (cand_vals >= self.min_prob) & (rayleigh >= self.min_rayleigh)
            comb_score = cand_vals * (0.40 + (rayleigh / 0.22).clamp(0.0, 1.0))
            order_all = torch.argsort(comb_score, dim=-1, descending=True).cpu()
            valid_cpu = valid_cand.cpu()
            cand_idx_cpu = cand_idx.cpu()
            is_stuff_cpu = self.is_stuff.cpu()
            if self.compositional:
                max_stuff_quota = max(2, min(4, int(round(0.4 * float(k_max)))))
                max_thing_quota = max(2, k_max - max_stuff_quota)
            elif self.role_balanced:
                max_stuff_quota = max(1, min(3, k_max // 2))
                max_thing_quota = max(1, k_max - max_stuff_quota)
            else:
                max_stuff_quota = k_max
                max_thing_quota = k_max

            out_idx = torch.zeros((bsz, k_max), dtype=torch.long)
            out_valid = torch.zeros((bsz, k_max), dtype=torch.float32)

            for b_i in range(bsz):
                picked_local: List[int] = []
                n_st = 0
                n_th = 0
                conf_b = conflict_mat[b_i]
                for c_loc in order_all[b_i].tolist():
                    if not bool(valid_cpu[b_i, c_loc]):
                        continue
                    vid = int(cand_idx_cpu[b_i, c_loc].item())
                    st_flag = bool(is_stuff_cpu[vid].item())
                    if self.role_balanced or self.compositional:
                        if st_flag and n_st >= max_stuff_quota:
                            continue
                        if (not st_flag) and n_th >= max_thing_quota:
                            continue
                    if any(bool(conf_b[c_loc, prev]) for prev in picked_local):
                        continue
                    picked_local.append(c_loc)
                    if st_flag:
                        n_st += 1
                    else:
                        n_th += 1
                    slot = len(picked_local) - 1
                    out_idx[b_i, slot] = vid
                    out_valid[b_i, slot] = 1.0
                    if len(picked_local) >= k_max:
                        break
                # Fallback to top coherent candidate if an ultra-plain image had all probs below min_prob
                if not picked_local:
                    best_loc = int(order_all[b_i, 0].item())
                    if float(rayleigh[b_i, best_loc].item()) >= 0.05:
                        out_idx[b_i, 0] = cand_idx_cpu[b_i, best_loc]
                        out_valid[b_i, 0] = 1.0

            cat_indices = out_idx.to(device=device, non_blocking=True)
            cat_valid = out_valid.to(device=device, non_blocking=True)
            total_grounded = cat_valid.sum()
            count_mean = (total_grounded / float(max(1, bsz))).detach()
            stuff_flags = self.is_stuff[cat_indices].float() * cat_valid
            stuff_share = torch.where(
                total_grounded > 0.5,
                stuff_flags.sum() / total_grounded.clamp_min(1.0),
                cat_valid.new_zeros(()),
            ).detach()
            if not bool(return_vl_pack):
                return cat_indices, cat_valid, count_mean, stuff_share

            # Synonym-safe & presence-safe negative distractor mining over open lexicon
            unsafe_mask = (scores >= 0.05).clone()
            for b_i in range(bsz):
                pos_slots = cat_indices[b_i][cat_valid[b_i] > 0.5]
                if pos_slots.numel() > 0:
                    unsafe_mask[b_i, pos_slots] = True
                    syn_mask = (self.sim_txt_neg_guard[pos_slots] > float(neg_syn_tau)).any(dim=0)
                    unsafe_mask[b_i] = unsafe_mask[b_i] | syn_mask
            r_deb_valid = r_deb.masked_fill(~valid_patch[:, :, None], -1e4)
            if bool(semihard_neg_mining):
                # Reject any concept that wins top-1 patch response on >=2 valid patches (protects co-located sub-objects/parts!)
                top_vals, top_v = r_deb_valid.max(dim=-1)
                win_ok = valid_patch & (top_vals > 0.05)
                win_counts = torch.zeros((bsz, num_vocab), dtype=torch.float32, device=device)
                win_counts.scatter_add_(1, top_v, win_ok.float())
                unsafe_mask = unsafe_mask | (win_counts >= 1.5)
            r_deb_max = r_deb_valid.amax(dim=1)  # [B, V]
            neg_scores = r_deb_max.masked_fill(unsafe_mask, -1e4)
            m_neg = min(max(0, int(num_neg_concepts)), num_vocab)
            if m_neg > 0:
                if bool(semihard_neg_mining):
                    _, sorted_idx = neg_scores.sort(dim=-1, descending=True)
                    sorted_safe = (~unsafe_mask).gather(-1, sorted_idx)
                    n_safe_b = sorted_safe.sum(dim=-1).long()
                    s_start = max(0, int(semihard_start_rank))
                    st_b = torch.where(
                        n_safe_b >= (s_start + m_neg),
                        torch.full_like(n_safe_b, s_start),
                        (n_safe_b - m_neg).clamp_min(0),
                    )
                    gather_pos = (st_b[:, None] + torch.arange(m_neg, device=device)[None, :]).clamp(
                        0, num_vocab - 1
                    )
                    neg_idx = sorted_idx.gather(-1, gather_pos)
                    neg_valid = sorted_safe.gather(-1, gather_pos).float()
                else:
                    _, neg_idx = neg_scores.topk(m_neg, dim=-1, largest=True)
                    neg_valid = (~unsafe_mask).gather(-1, neg_idx).float()
            else:
                neg_idx = torch.zeros((bsz, 0), dtype=torch.long, device=device)
                neg_valid = torch.zeros((bsz, 0), dtype=torch.float32, device=device)
            vl_pack = {
                "neg_indices": neg_idx.detach(),
                "neg_valid": neg_valid.detach(),
                "hub_shift": hub_shift.detach(),
            }
            return cat_indices, cat_valid, count_mean, stuff_share, vl_pack

    @torch.no_grad()
    def sample_student_text_views(self, indices: torch.Tensor) -> torch.Tensor:
        """Sample stochastic student synonym/prompt views `t_k^S ~ Uniform(T_syn[k])`."""
        if indices.numel() == 0:
            return self.text_embeddings.new_zeros((*indices.shape, self.text_embeddings.shape[-1]))
        safe_i = indices.to(device=self.syn_embeddings.device).long().clamp(0, self.syn_embeddings.shape[0] - 1)
        cnts = self.syn_counts[safe_i]
        u = torch.floor(torch.rand(safe_i.shape, device=safe_i.device) * cnts.float()).long()
        u = torch.minimum(u, (cnts - 1).clamp_min(0))
        bank_sel = self.syn_embeddings[safe_i]  # [..., S_cap, D]
        chosen = bank_sel.gather(-2, u[..., None, None].expand(*safe_i.shape, 1, bank_sel.shape[-1])).squeeze(-2)
        return F.normalize(chosen.float(), dim=-1).detach()

    @torch.no_grad()
    def compute_text_hub_shift(self, text_vecs: torch.Tensor) -> torch.Tensor:
        """Exact cross-batch hubness logit baseline `hub_beta * <mean_feat_ema, t>` for arbitrary text views."""
        if self.mean_feat_ema is None or text_vecs.numel() == 0:
            return text_vecs.new_zeros(text_vecs.shape[:-1])
        mf = self.mean_feat_ema.to(device=text_vecs.device, dtype=torch.float32)
        return (self.hub_beta * torch.matmul(text_vecs.float(), mf)).detach()


def _gather_square_submatrix(mat: torch.Tensor, sel_idx: torch.Tensor) -> torch.Tensor:
    """Gather [B, M, M] principal submatrix from [B, N, N] using indices [B, M]."""
    bsz, num_tokens, _ = mat.shape
    m_sub = sel_idx.shape[1]
    rows = mat.gather(1, sel_idx[:, :, None].expand(bsz, m_sub, num_tokens))  # [B, M, N]
    return rows.gather(2, sel_idx[:, None, :].expand(bsz, m_sub, m_sub))       # [B, M, M]


def _compute_omni_feature_loss(
    stu_flat: torch.Tensor,
    f_target: torch.Tensor,
    valid_patch: torch.Tensor,
    nce_temperature: float = 0.15,
    nce_max_tokens: int = 256,
    cos_mix: float = 0.5,
    vfm_affinity: Optional[torch.Tensor] = None,
    fg_compat: Optional[torch.Tensor] = None,
    mask_false_negatives: bool = False,
) -> torch.Tensor:
    """Dense cosine + partition-masked intra-image InfoNCE over valid Thing & Stuff patches.

    When `mask_false_negatives=True`, off-diagonal pairs sharing DINOv2 similarity
    (`S > 0.20`, e.g. same-Stuff sky<->sky) or same-foreground-class compatibility
    (`fg_compat > 0.45`, e.g. person_1<->person_2) are excluded from the InfoNCE
    denominator, while distinct Stuff regions (sky<->grass, `S <= 0.20`) and
    Thing<->Stuff pairs remain active negatives.
    """
    bsz, num_tokens, dim = stu_flat.shape
    mask_f = valid_patch.float()
    counts = mask_f.sum(dim=-1).clamp_min(1.0)
    cos_err = 1.0 - (stu_flat * f_target).sum(dim=-1)  # [B, N]
    loss_cos = ((cos_err * mask_f).sum(dim=-1) / counts).mean()

    if float(cos_mix) >= 1.0 or int(nce_max_tokens) <= 1:
        return loss_cos

    tau = max(float(nce_temperature), 1e-3)
    m_sub = min(int(nce_max_tokens), num_tokens)
    eye_m = torch.eye(m_sub, dtype=torch.bool, device=stu_flat.device)[None, :, :]

    with torch.no_grad():
        scores = mask_f + 0.1 * torch.rand((bsz, num_tokens), device=stu_flat.device, dtype=torch.float32)
        sel_idx = scores.topk(m_sub, dim=-1).indices  # [B, M]
        sel_valid = valid_patch.gather(-1, sel_idx)   # [B, M]
        pair_ok = sel_valid[:, :, None] & sel_valid[:, None, :]

        if mask_false_negatives and (vfm_affinity is not None or fg_compat is not None):
            same_region = torch.zeros((bsz, m_sub, m_sub), dtype=torch.bool, device=stu_flat.device)
            if vfm_affinity is not None:
                s_sub_aff = _gather_square_submatrix(vfm_affinity.detach().float(), sel_idx)
                same_region = same_region | (s_sub_aff > 0.20)
            if fg_compat is not None:
                fg_sub = _gather_square_submatrix(fg_compat.detach().float(), sel_idx)
                same_region = same_region | (fg_sub > 0.45)
            same_region = same_region & (~eye_m)
            neg_ok = pair_ok & (~same_region)
        else:
            neg_ok = pair_ok

        valid_denom = neg_ok | eye_m
        # Require at least 2 true cross-partition negatives for contrastive term on a row
        num_true_neg = neg_ok.masked_fill(eye_m, False).sum(dim=-1)
        row_has_valid = sel_valid & (num_true_neg >= 2)

    idx_exp = sel_idx[:, :, None].expand(bsz, m_sub, dim)
    s_sub = stu_flat.gather(1, idx_exp)  # [B, M, C]
    t_sub = f_target.gather(1, idx_exp)  # [B, M, C]
    logits = torch.bmm(s_sub, t_sub.transpose(1, 2)) / tau  # [B, M, M]
    logits_s2t = logits.masked_fill(~valid_denom, -1e4)
    logits_t2s = logits.transpose(1, 2).masked_fill(~valid_denom, -1e4)
    log_p1 = F.log_softmax(logits_s2t, dim=-1).diagonal(dim1=-2, dim2=-1)
    log_p2 = F.log_softmax(logits_t2s, dim=-1).diagonal(dim1=-2, dim2=-1)
    per_tok_ce = -0.5 * tau * (log_p1 + log_p2)
    row_f = row_has_valid.float()
    row_sum = row_f.sum()
    loss_nce = torch.where(
        row_sum > 0.5,
        (per_tok_ce * row_f).sum() / row_sum.clamp_min(1.0),
        loss_cos,
    )
    mix = float(max(0.0, min(1.0, cos_mix)))
    return mix * loss_cos + (1.0 - mix) * loss_nce


@torch.no_grad()
def _decompose_latent_stuff_modes(
    *,
    bg_mass: torch.Tensor,
    valid_patch: torch.Tensor,
    s_mat: torch.Tensor,
    ref_flat: torch.Tensor,
    num_modes: int = 4,
    mode_temp: float = 0.15,
    min_sep: float = 0.25,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Decompose unlabeled background complement `bg_mass` into M orthogonal Stuff modes.

    Uses greedy MaxMin mode seeding on joint structural-semantic affinity
    `0.5 * (S_dino + <f_ref, f_ref>)` with an adaptive homogeneity stopping gate
    `min_sep`, so uniform single-Stuff scenes stay 1 mode without artificial splitting
    while multi-Stuff scenes (e.g., sky + trees + road) form distinct partitions in
    Rank-(K+M) `Pi` and non-local occlusion-bridging Stuff mode prototypes.
    """
    bsz, num_tokens, dim = ref_flat.shape
    device = ref_flat.device
    m_cap = max(1, int(num_modes))

    mono_bg = (bg_mass * valid_patch.float())[:, :, None]  # [B, N, 1]
    mono_compat = torch.bmm(mono_bg, mono_bg.transpose(1, 2)).clamp(0.0, 1.0)
    if m_cap <= 1 or num_tokens < 4:
        return mono_compat, ref_flat, ref_flat.new_ones(()), mono_bg

    bg_conf = (bg_mass > 0.55) & valid_patch  # [B, N]
    has_enough_bg = bg_conf.sum(dim=-1) >= 4  # [B]
    if not bool(has_enough_bg.any().item()):
        return mono_compat, ref_flat, ref_flat.new_ones(()), mono_bg

    # Seed 0: most interior-coherent background patch (avoids noisy Thing/Stuff edges)
    eye_n = torch.eye(num_tokens, dtype=torch.bool, device=device)[None, :, :]
    bg_pair = bg_conf[:, :, None] & bg_conf[:, None, :] & (~eye_n)
    s_bg = torch.where(bg_pair, s_mat, -1.0)
    k_int = min(8, num_tokens)
    interior_coh = F.relu(s_bg.topk(k_int, dim=-1).values).mean(dim=-1) * bg_mass
    seed0 = interior_coh.masked_fill(~bg_conf, -1e4).argmax(dim=-1)  # [B]

    aff_list = []
    mode_active = torch.zeros((bsz, m_cap), dtype=torch.bool, device=device)
    min_dist = torch.full((bsz, num_tokens), 2.0, dtype=torch.float32, device=device)

    cur_seed = seed0
    for m in range(m_cap):
        if m == 0:
            active_m = has_enough_bg
        else:
            cand_score = (min_dist * bg_mass).masked_fill(~bg_conf, -1.0)
            max_sep, cur_seed = cand_score.max(dim=-1)  # [B]
            active_m = has_enough_bg & (max_sep >= float(min_sep))

        mode_active[:, m] = active_m
        s_anc = s_mat.gather(1, cur_seed[:, None, None].expand(bsz, 1, num_tokens)).squeeze(1)
        f_anc = ref_flat.gather(1, cur_seed[:, None, None].expand(bsz, 1, dim)).squeeze(1)
        c_anc = torch.einsum("bnc,bc->bn", ref_flat, f_anc)
        a_m = (0.5 * (s_anc + c_anc)).clamp(-1.0, 1.0)  # [B, N]
        aff_list.append(a_m)

        dist_m = (1.0 - a_m).clamp_min(0.0)
        min_dist = torch.where(active_m[:, None], torch.minimum(min_dist, dist_m), min_dist)

    a_stack = torch.stack(aff_list, dim=-1)  # [B, N, M]
    # Ensure column 0 is valid inside softmax even on fallback batch elements
    safe_active = mode_active.clone()
    safe_active[:, 0] = True
    tau_m = max(float(mode_temp), 0.03)
    logits_m = (a_stack / tau_m).masked_fill(~safe_active[:, None, :], -1e4)
    q_bg = F.softmax(logits_m, dim=-1) * safe_active[:, None, :].float()  # [B, N, M]
    q_bg_unit = F.normalize(q_bg, dim=-1, eps=1e-6)  # [B, N, M]

    part_bg_modes = (bg_mass[:, :, None] * q_bg_unit) * valid_patch[:, :, None].float()
    bg_compat_modes = torch.bmm(part_bg_modes, part_bg_modes.transpose(1, 2)).clamp(0.0, 1.0)
    bg_compat = torch.where(has_enough_bg[:, None, None], bg_compat_modes, mono_compat)

    mono_vec = torch.zeros_like(part_bg_modes)
    mono_vec[:, :, 0] = bg_mass * valid_patch.float()
    part_bg_vec = torch.where(has_enough_bg[:, None, None], part_bg_modes, mono_vec)

    # Non-local Stuff mode prototypes over confident interior patches
    w_seed = F.relu(bg_mass[:, :, None] * q_bg - 0.25) * bg_conf[:, :, None].float()  # [B, N, M]
    w_sum = w_seed.sum(dim=1)  # [B, M]
    proto_m = F.normalize(torch.einsum("bnm,bnc->bmc", w_seed, ref_flat), dim=-1, eps=1e-6)  # [B, M, C]
    proto_ok = (w_sum > 1e-4) & safe_active
    q_valid = q_bg * proto_ok[:, None, :].float()
    q_valid_sum = q_valid.sum(dim=-1, keepdim=True)
    raw_proto_field = torch.bmm(q_valid, proto_m)  # [B, N, C]
    bg_proto_field = torch.where(
        has_enough_bg[:, None, None] & (q_valid_sum > 1e-4),
        F.normalize(raw_proto_field, dim=-1, eps=1e-6),
        ref_flat,
    )

    modes_per_img = safe_active.float().sum(dim=-1)
    active_mean = torch.where(
        has_enough_bg.any(),
        (modes_per_img * has_enough_bg.float()).sum() / has_enough_bg.float().sum().clamp_min(1.0),
        ref_flat.new_ones(()),
    )
    return bg_compat, bg_proto_field, active_mean, part_bg_vec


def compute_operator_fused_sgsr_loss(
    *,
    student_dense: torch.Tensor,
    student_affinity: torch.Tensor,
    vfm_affinity: torch.Tensor,
    vfm_hw: Tuple[int, int],
    reference_dense: Optional[torch.Tensor] = None,
    text_embeddings: Optional[torch.Tensor] = None,
    category_indices: Optional[torch.Tensor] = None,
    category_valid: Optional[torch.Tensor] = None,
    category_is_stuff: Optional[torch.Tensor] = None,
    spatial_valid: Optional[torch.Tensor] = None,
    sgsr_mode: str = "v1_dual",
    kernel_weight: float = 0.1,
    action_weight: float = 0.15,
    omni_weight: float = 0.0,
    warmup_scale: float = 1.0,
    kernel_salience_gamma: float = 0.5,
    kernel_boundary_beta: float = 0.25,
    mask_kernel_padding: bool = True,
    topk_pos: int = 7,
    topk_neg: int = 7,
    seed_pos_temp: float = 0.35,
    seed_neg_temp: float = 0.50,
    neg_anchor_beta: float = 0.5,
    spatial_blend_alpha: float = 0.35,
    coherence_tau: float = 0.20,
    coherence_min_gate: float = 0.05,
    dist_temperature: float = 0.04,
    kl_weight: float = 1.0,
    zhuber_weight: float = 0.5,
    zhuber_delta: float = 0.5,
    std_floor: float = 0.015,
    part_fg_tau: float = 0.65,
    part_fg_temp: float = 0.35,
    omni_vfm_tau: float = 0.40,
    omni_topk: int = 12,
    markov_temp: float = 0.10,
    omni_alpha: float = 0.35,
    omni_nce_temp: float = 0.15,
    omni_cos_mix: float = 0.5,
    latent_stuff_modes: int = 0,
    stuff_proto_beta: float = 0.0,
    stuff_mode_temp: float = 0.15,
    stuff_min_sep: float = 0.25,
    export_purified_dense: bool = False,
    export_part_map: bool = False,
    vl_dense_weight: float = 0.0,
    vl_dense_temp: float = 0.05,
    neg_category_indices: Optional[torch.Tensor] = None,
    neg_category_valid: Optional[torch.Tensor] = None,
    lexicon_hub_shift: Optional[torch.Tensor] = None,
    export_vl_targets: bool = False,
    semantic_reference_dense: Optional[torch.Tensor] = None,
    student_pos_text_sel: Optional[torch.Tensor] = None,
    student_neg_text_sel: Optional[torch.Tensor] = None,
    student_pos_hub_shift: Optional[torch.Tensor] = None,
    student_neg_hub_shift: Optional[torch.Tensor] = None,
    sar_kappa: float = 0.0,
    zhuber_fg_balanced: bool = False,
    vl_margin: bool = False,
    vl_neg_margin_weight: float = 0.50,
    vl_label_smooth: float = 0.10,
    action_bounded: bool = False,
    action_fg_boost: float = 3.0,
    action_std_floor: float = 0.030,
    action_huber_delta: float = 1.0,
    vl_weighted_centered: bool = False,
    vl_conf_tau: float = 0.60,
    vl_margin_conf_tau: float = 0.70,
    vl_margin_cap: float = 0.020,
) -> Tuple[torch.Tensor, OperatorSGSRDiagnostics]:
    """Compute `v1_dual`, `sp_omni` (TopK), or `sp_softmax` (Continuous Softmax-Markov) SGSR."""
    if student_affinity.shape != vfm_affinity.shape or student_affinity.ndim != 3:
        raise ValueError(
            f"Affinity shapes must match [B, N, N], got {tuple(student_affinity.shape)} "
            f"and {tuple(vfm_affinity.shape)}."
        )
    bsz, num_tokens, _ = vfm_affinity.shape
    if int(vfm_hw[0]) * int(vfm_hw[1]) != num_tokens:
        raise ValueError(f"vfm_hw={vfm_hw} does not match N={num_tokens}.")

    mode_key = str(sgsr_mode).strip().lower()
    if mode_key not in {"v1_dual", "sp_omni", "sp_softmax"}:
        raise ValueError(
            f"Unsupported sgsr_mode='{sgsr_mode}'. Expected 'v1_dual', 'sp_omni', or 'sp_softmax'."
        )
    is_partitioned = mode_key in {"sp_omni", "sp_softmax"}
    use_softmax_op = mode_key == "sp_softmax"

    device = student_dense.device
    if spatial_valid is None:
        valid_patch = torch.ones((bsz, num_tokens), dtype=torch.bool, device=device)
    else:
        raw_valid = spatial_valid.to(device=device) > 0.5
        empty_rows = ~raw_valid.any(dim=-1, keepdim=True)
        valid_patch = torch.where(empty_rows, torch.ones_like(raw_valid), raw_valid)

    has_semantic_inputs = (
        text_embeddings is not None
        and category_indices is not None
        and category_valid is not None
        and (float(action_weight) >= 0.0 or is_partitioned)
    )

    salience_weights = torch.zeros((bsz, num_tokens), dtype=torch.float32, device=device)
    action_loss = student_dense.new_zeros((), dtype=torch.float32)
    omni_loss = student_dense.new_zeros((), dtype=torch.float32)
    vl_dense_loss = student_dense.new_zeros((), dtype=torch.float32)
    p_fg: Optional[torch.Tensor] = None
    action_kl_val = student_dense.new_zeros((), dtype=torch.float32)
    action_zh_val = student_dense.new_zeros((), dtype=torch.float32)
    coherence_mean = student_dense.new_zeros((), dtype=torch.float32)
    fg_fraction_mean = student_dense.new_zeros((), dtype=torch.float32)
    valid_query_count = student_dense.new_zeros((), dtype=torch.float32)
    ref_std_mean = student_dense.new_zeros((), dtype=torch.float32)
    tgt_std_mean = student_dense.new_zeros((), dtype=torch.float32)
    mean_err_max = student_dense.new_zeros((), dtype=torch.float32)
    std_err_max = student_dense.new_zeros((), dtype=torch.float32)

    w_scale = float(max(0.0, min(1.0, warmup_scale)))
    pi_mat: Optional[torch.Tensor] = None
    fg_compat_mat: Optional[torch.Tensor] = None
    bg_mass_saved: Optional[torch.Tensor] = None
    bg_proto_field: Optional[torch.Tensor] = None
    stuff_modes_mean = student_dense.new_ones((), dtype=torch.float32)
    purified_dense_map: Optional[torch.Tensor] = None
    bg_mass_spatial: Optional[torch.Tensor] = None
    part_map_spatial: Optional[torch.Tensor] = None
    vl_text_bank_out: Optional[torch.Tensor] = None
    vl_slot_valid_out: Optional[torch.Tensor] = None
    vl_hub_shift_out: Optional[torch.Tensor] = None
    vl_target_map_out: Optional[torch.Tensor] = None
    vl_num_pos_out: int = 0
    vl_cov_mean_out: Optional[torch.Tensor] = None
    q_prob: Optional[torch.Tensor] = None

    stu_aligned = _align_dense_to_grid(student_dense, vfm_hw)  # [B, C, Hv, Wv]
    ref_source = student_dense.detach() if reference_dense is None else reference_dense.detach()
    ref_aligned = _align_dense_to_grid(ref_source, vfm_hw).detach()
    sem_ref_aligned = (
        ref_aligned
        if semantic_reference_dense is None
        else _align_dense_to_grid(semantic_reference_dense.detach(), vfm_hw).detach()
    )
    with torch.no_grad():
        ref_flat_global = F.normalize(ref_aligned.float().flatten(2).transpose(1, 2), dim=-1)  # [B, N, C]

    if has_semantic_inputs and category_indices.numel() > 0:
        cat_valid = (category_valid.to(device=device) > 0.5) & valid_patch.any(dim=-1)[:, None]
        valid_query_count = cat_valid.sum().float().detach()
        any_cat_valid = cat_valid.any()

        safe_idx = category_indices.to(device=device).long().clamp(0, text_embeddings.shape[0] - 1)
        text_sel_tea = F.normalize(text_embeddings.detach().float(), dim=-1)[safe_idx]  # [B, K, C]
        text_sel_stu = (
            F.normalize(student_pos_text_sel.detach().to(device=device, dtype=torch.float32), dim=-1)
            if student_pos_text_sel is not None
            else text_sel_tea
        )

        with torch.autocast(device_type=device.type, enabled=False):
            r_stu = torch.einsum("bchw,bkc->bkhw", stu_aligned.float(), text_sel_stu).flatten(2)

            with torch.no_grad():
                r_ref = torch.einsum("bchw,bkc->bkhw", sem_ref_aligned.float(), text_sel_tea).flatten(2)
                support = cat_valid[:, :, None] & valid_patch[:, None, :]  # [B, K, N]
                pair_valid = valid_patch[:, :, None] & valid_patch[:, None, :]  # [B, N, N]
                s_mat = torch.where(pair_valid, vfm_affinity.detach().float(), 0.0)

                bsz_k, num_k, _ = r_ref.shape
                valid_counts = valid_patch.sum(dim=-1)  # [B]

                mu_r, std_r, centered_r = _masked_spatial_moments(r_ref, support)
                valid_r = (std_r > STD_EPS) & cat_valid
                z_r = torch.where(
                    support & valid_r[:, :, None],
                    centered_r / std_r.clamp_min(STD_EPS)[:, :, None],
                    0.0,
                )

                if use_softmax_op:
                    # Top-K Sparse-Softmax Seed & Contrastive Measure (MoE / Sparse-Attention style):
                    # Restrict support to top-0.75% candidates (~9 at 560px, ~27 at 960px) to eliminate
                    # O(N) background tail noise, while weighting seeds smoothly via Softmax(z / tau_pos)
                    # so 1-2 patch tiny objects concentrate >98% mass on true foreground patches.
                    z_clamped = z_r.clamp(-4.0, 5.0)
                    tau_pos = max(float(seed_pos_temp), 0.05)
                    tau_neg = max(float(seed_neg_temp), 0.05)
                    k_cand = min(num_tokens, max(9, int(round(0.0075 * float(num_tokens)))))
                    cand_scores = z_clamped.masked_fill(~support, -1e4)
                    cand_thr = cand_scores.topk(k_cand, dim=-1, largest=True).values[..., -1:]
                    pos_sup = support & (z_clamped >= cand_thr)

                    pos_logits = (z_clamped / tau_pos).masked_fill(~pos_sup, -1e4)
                    p_pos = torch.where(pos_sup, F.softmax(pos_logits, dim=-1), 0.0)  # [B, K, N]
                    pos_field = torch.bmm(p_pos, s_mat)  # [B, K, N]

                    # Replace diagonal self-similarity with max off-diagonal neighbor similarity
                    # so isolated 1-patch noise glitches do not inflate Rayleigh coherence.
                    eye_n = torch.eye(num_tokens, dtype=torch.bool, device=device)[None, :, :]
                    off_max = s_mat.masked_fill(eye_n | (~pair_valid), -1.0).amax(dim=-1).clamp(0.0, 1.0)
                    s_coh = torch.where(eye_n, off_max[:, :, None].expand_as(s_mat), s_mat)
                    coh_field = torch.bmm(p_pos, s_coh)  # [B, K, N]
                    intra_mean = (p_pos * coh_field).sum(dim=-1)  # [B, K]
                    global_mean = (pos_field * valid_patch[:, None, :].float()).sum(dim=-1) / valid_counts[
                        :, None
                    ].clamp_min(1).float()

                    if float(coherence_tau) > 0.0:
                        raw_coh = (intra_mean - global_mean) / float(coherence_tau)
                        chi = raw_coh.clamp(float(coherence_min_gate), 1.0)
                    else:
                        chi = torch.ones_like(intra_mean)
                    chi = torch.where(cat_valid, chi, torch.zeros_like(chi))

                    if float(neg_anchor_beta) > 0.0:
                        neg_cand_scores = (-z_clamped).masked_fill(~support, -1e4)
                        neg_thr = neg_cand_scores.topk(k_cand, dim=-1, largest=True).values[..., -1:]
                        neg_sup = support & ((-z_clamped) >= neg_thr)
                        neg_logits = (-z_clamped / tau_neg).masked_fill(~neg_sup, -1e4)
                        p_neg = torch.where(neg_sup, F.softmax(neg_logits, dim=-1), 0.0)
                        neg_field = torch.bmm(p_neg, s_mat)
                        g_field = pos_field - float(neg_anchor_beta) * neg_field
                    else:
                        g_field = pos_field
                else:
                    # Discrete Top-K Seed & Negative Anchor Operator (v1_dual / sp_omni)
                    k_pos = min(max(1, int(topk_pos)), num_tokens)
                    k_neg = min(max(1, int(topk_neg)), num_tokens)

                    pos_scores = r_ref.masked_fill(~support, -torch.inf)
                    pos_idx = pos_scores.topk(k_pos, dim=-1, largest=True).indices  # [B, K, k_pos]
                    pos_sel = valid_patch[:, None, :].expand(bsz_k, num_k, num_tokens).gather(-1, pos_idx)
                    pos_sel = pos_sel & cat_valid[:, :, None]

                    s_exp = s_mat[:, None, :, :].expand(bsz_k, num_k, num_tokens, num_tokens)
                    pos_rows = s_exp.gather(2, pos_idx[:, :, :, None].expand(bsz_k, num_k, k_pos, num_tokens))
                    pos_denom = pos_sel.sum(dim=-1, keepdim=True).clamp_min(1).float()
                    pos_field = (pos_rows * pos_sel[:, :, :, None].float()).sum(dim=2) / pos_denom

                    intra_s = pos_rows.gather(-1, pos_idx[:, :, None, :].expand(bsz_k, num_k, k_pos, k_pos))
                    intra_pair = pos_sel[:, :, :, None] & pos_sel[:, :, None, :]
                    eye_k = torch.eye(k_pos, dtype=torch.bool, device=device)[None, None, :, :]
                    offdiag_pair = intra_pair & (~eye_k)
                    has_offdiag = offdiag_pair.any(dim=(-2, -1))
                    used_pair = torch.where(has_offdiag[:, :, None, None], offdiag_pair, intra_pair)
                    intra_mean = (intra_s * used_pair.float()).sum(dim=(-2, -1)) / used_pair.sum(
                        dim=(-2, -1)
                    ).clamp_min(1).float()
                    global_mean = (pos_field * valid_patch[:, None, :].float()).sum(dim=-1) / valid_counts[
                        :, None
                    ].clamp_min(1).float()

                    if float(coherence_tau) > 0.0:
                        raw_coh = (intra_mean - global_mean) / float(coherence_tau)
                        chi = raw_coh.clamp(float(coherence_min_gate), 1.0)
                    else:
                        chi = torch.ones_like(intra_mean)
                    chi = torch.where(cat_valid, chi, torch.zeros_like(chi))

                    if float(neg_anchor_beta) > 0.0:
                        neg_scores = r_ref.masked_fill(~support, torch.inf)
                        neg_idx = neg_scores.topk(k_neg, dim=-1, largest=False).indices
                        neg_sel = valid_patch[:, None, :].expand(bsz_k, num_k, num_tokens).gather(-1, neg_idx)
                        neg_sel = neg_sel & cat_valid[:, :, None]
                        neg_rows = s_exp.gather(
                            2, neg_idx[:, :, :, None].expand(bsz_k, num_k, k_neg, num_tokens)
                        )
                        neg_denom = neg_sel.sum(dim=-1, keepdim=True).clamp_min(1).float()
                        neg_field = (neg_rows * neg_sel[:, :, :, None].float()).sum(dim=2) / neg_denom
                        g_field = pos_field - float(neg_anchor_beta) * neg_field
                    else:
                        g_field = pos_field

                coherence_mean = torch.where(
                    any_cat_valid,
                    chi.sum() / cat_valid.sum().clamp_min(1).float(),
                    coherence_mean,
                )
                g_field = torch.where(support, g_field, 0.0)

                _, std_g, centered_g = _masked_spatial_moments(g_field, support)
                valid_g = (std_g > STD_EPS) & cat_valid
                z_g = torch.where(
                    support & valid_g[:, :, None],
                    centered_g / std_g.clamp_min(STD_EPS)[:, :, None],
                    0.0,
                )

                eff_alpha = float(spatial_blend_alpha) * chi
                eff_alpha = torch.where(valid_g, eff_alpha, torch.zeros_like(eff_alpha))
                u_mix = (1.0 - eff_alpha[:, :, None]) * z_r + eff_alpha[:, :, None] * z_g
                _, std_u, centered_u = _masked_spatial_moments(u_mix, support)
                nonconst_u = (std_u > STD_EPS) & cat_valid
                z_fuse = torch.where(
                    support & nonconst_u[:, :, None],
                    centered_u / std_u.clamp_min(STD_EPS)[:, :, None],
                    z_r,
                )
                r_target = torch.where(
                    support,
                    mu_r[:, :, None] + std_r[:, :, None] * z_fuse,
                    0.0,
                )

                pos_zg = F.relu(z_g).clamp_max(3.0) * chi[:, :, None]
                pos_zg = torch.where(support, pos_zg, 0.0)
                if category_is_stuff is not None:
                    # Focus L_kernel row salience on countable Thing objects (restoring sharp small-Thing
                    # boundaries without flattening salience across 80% sky/wall), falling back to all valid
                    # slots only when an image has zero Thing slots.
                    st_mask = category_is_stuff.to(device=device, dtype=torch.bool)
                    thing_slot = cat_valid & (~st_mask)
                    has_thing = thing_slot.any(dim=-1, keepdim=True)  # [B, 1]
                    sal_slot = torch.where(has_thing, thing_slot, cat_valid)
                    pos_zg_sal = torch.where(sal_slot[:, :, None], pos_zg, torch.zeros_like(pos_zg))
                    img_sal = pos_zg_sal.amax(dim=1)
                else:
                    img_sal = pos_zg.amax(dim=1)  # [B, N]
                sal_mean = (img_sal * valid_patch.float()).sum(dim=-1, keepdim=True) / valid_counts[
                    :, None
                ].clamp_min(1).float()
                salience_weights = torch.where(
                    valid_patch & (sal_mean > STD_EPS),
                    img_sal / sal_mean.clamp_min(STD_EPS),
                    0.0,
                ).detach()

                # Build rank-(K+1) Semantic-Partition Compatibility Matrix Pi_b(i, j)
                if is_partitioned:
                    img_has_cat = cat_valid.any(dim=-1)  # [B]
                    fg_temp = max(float(part_fg_temp), 0.05)
                    if category_is_stuff is not None:
                        # Role-calibrated partition Z-threshold: compact Thing slots keep tight `part_fg_tau`
                        # (0.65) while large Stuff slots use 0.35 (matching z_in(f) = sqrt((1-f)/f) at f~75%).
                        st_mask = category_is_stuff.to(device=device, dtype=torch.bool)
                        tau_slot = torch.where(
                            st_mask,
                            torch.full_like(chi, min(float(part_fg_tau), 0.35)),
                            torch.full_like(chi, float(part_fg_tau)),
                        )
                        z_shifted = torch.where(support, (z_fuse * chi[:, :, None]) - tau_slot[:, :, None], -10.0)
                        p_fg = torch.sigmoid(z_shifted.amax(dim=1) / fg_temp)
                    else:
                        z_weighted = torch.where(support, z_fuse * chi[:, :, None], -10.0)
                        z_peak = z_weighted.amax(dim=1)  # [B, N]
                        p_fg = torch.sigmoid((z_peak - float(part_fg_tau)) / fg_temp)
                    p_fg = torch.where(img_has_cat[:, None] & valid_patch, p_fg, torch.zeros_like(p_fg))
                    fg_fraction_mean = (p_fg * valid_patch.float()).sum() / valid_patch.sum().clamp_min(1).float()

                    q_logits = (z_fuse / 0.5).masked_fill(~cat_valid[:, :, None], -1e4)
                    q_logits = torch.where(
                        img_has_cat[:, None, None], q_logits, torch.zeros_like(q_logits)
                    )
                    q_prob = torch.where(
                        cat_valid[:, :, None], F.softmax(q_logits, dim=1), torch.zeros_like(q_logits)
                    )  # [B, K, N]
                    q_unit = F.normalize(q_prob.transpose(1, 2), dim=-1, eps=1e-6)  # [B, N, K]
                    part_fg = (p_fg[:, :, None] * q_unit) * valid_patch[:, :, None].float()  # [B, N, K]
                    fg_compat_mat = torch.bmm(part_fg, part_fg.transpose(1, 2)).clamp(0.0, 1.0)
                    bg_mass_saved = (1.0 - p_fg) * valid_patch.float()  # [B, N]
                    if int(latent_stuff_modes) > 1:
                        bg_compat_mat, bg_proto_field, stuff_modes_mean, part_bg_vec = _decompose_latent_stuff_modes(
                            bg_mass=bg_mass_saved,
                            valid_patch=valid_patch,
                            s_mat=s_mat,
                            ref_flat=ref_flat_global,
                            num_modes=int(latent_stuff_modes),
                            mode_temp=float(stuff_mode_temp),
                            min_sep=float(stuff_min_sep),
                        )
                        pi_mat = (fg_compat_mat + bg_compat_mat).clamp(0.0, 1.0)
                    else:
                        part_bg_vec = bg_mass_saved[:, :, None]  # [B, N, 1]
                        pi_mat = (fg_compat_mat + torch.bmm(part_bg_vec, part_bg_vec.transpose(1, 2))).clamp(0.0, 1.0)

                    if bool(export_part_map):
                        full_part_vec = torch.cat([part_fg, part_bg_vec], dim=-1)  # [B, N, K_tot]
                        part_map_spatial = (
                            full_part_vec.detach()
                            .transpose(1, 2)
                            .contiguous()
                            .view(bsz, -1, int(vfm_hw[0]), int(vfm_hw[1]))
                        )

                mu_t, std_t, _ = _masked_spatial_moments(r_target, support)
                q_denom = cat_valid.sum().clamp_min(1).float()
                ref_std_mean = torch.where(any_cat_valid, (std_r * cat_valid.float()).sum() / q_denom, ref_std_mean)
                tgt_std_mean = torch.where(any_cat_valid, (std_t * cat_valid.float()).sum() / q_denom, tgt_std_mean)
                mean_err_max = torch.where(cat_valid, (mu_t - mu_r).abs(), 0.0).amax()
                std_err_max = torch.where(nonconst_u, (std_t - std_r).abs(), 0.0).amax()

            # Branch II-B: Spatial-Axis Structure-Guided Semantic Response Refinement
            if float(action_weight) > 0.0 and w_scale > 0.0:
                query_gate = chi.detach() * cat_valid.float()
                gate_sum = query_gate.sum()
                gate_denom = gate_sum.clamp_min(1e-6)

                if bool(action_bounded):
                    # Bounded-salience weighted-centered Huber regression: exact fixed point at
                    # r_stu == r_target, zero spatial-sum gradient, and bounded per-token gradient.
                    sigma_bar = std_r.detach().clamp_min(max(float(action_std_floor), STD_EPS))[:, :, None]
                    fg_boost = max(0.0, float(action_fg_boost))
                    w_act = torch.where(
                        support,
                        1.0 + fg_boost * (F.relu(z_fuse.detach()) / 3.0).clamp(0.0, 1.0),
                        torch.zeros_like(z_fuse),
                    )
                    w_act_sum = w_act.sum(dim=-1, keepdim=True).clamp_min(1.0)
                    mu_stu_w = (r_stu * w_act).sum(dim=-1, keepdim=True) / w_act_sum
                    mu_tgt_w = (r_target.detach() * w_act).sum(dim=-1, keepdim=True) / w_act_sum
                    z_hat_stu = torch.where(support, (r_stu - mu_stu_w) / sigma_bar, 0.0)
                    z_hat_tgt = torch.where(support, (r_target.detach() - mu_tgt_w) / sigma_bar, 0.0)
                    zh_bounded_elem = F.huber_loss(
                        z_hat_stu,
                        z_hat_tgt.detach(),
                        reduction="none",
                        delta=max(float(action_huber_delta), 0.1),
                    )
                    zh_per_query = (zh_bounded_elem * w_act).sum(dim=-1) / w_act_sum.squeeze(-1)
                    raw_zh = (zh_per_query * query_gate).sum() / gate_denom
                    action_zh_val = torch.where(any_cat_valid, raw_zh, action_zh_val)
                    action_loss = (float(action_weight) * w_scale) * action_zh_val
                else:
                    denom_std = std_r.detach().clamp_min(float(std_floor))[:, :, None]
                    # Zero-sum spatial centering on student response r_stu so both kappa-KL and L_zhuber
                    # have exact zero spatial-sum gradient (\sum_i dL/dr_stu(i) == 0), preventing Thing-vs-Stuff mean logit shift.
                    _, _, centered_stu = _masked_spatial_moments(r_stu, support)
                    z_stu = torch.where(support, centered_stu / denom_std, 0.0)

                    if float(sar_kappa) > 0.0:
                        kap = float(sar_kappa)
                        z_tgt_kl = z_fuse.detach().clamp(-4.0, 6.0)
                        stu_logits = (kap * z_stu).masked_fill(~support, -1e4)
                        tgt_logits = (kap * z_tgt_kl).masked_fill(~support, -1e4)
                    else:
                        tau_d = max(float(dist_temperature), 1e-4)
                        stu_logits = (r_stu / tau_d).masked_fill(~support, -1e4)
                        tgt_logits = (r_target.detach() / tau_d).masked_fill(~support, -1e4)
                    stu_logits = torch.where(cat_valid[:, :, None], stu_logits, torch.zeros_like(stu_logits))
                    tgt_logits = torch.where(cat_valid[:, :, None], tgt_logits, torch.zeros_like(tgt_logits))

                    log_p_stu = torch.where(support, F.log_softmax(stu_logits, dim=-1), 0.0)
                    log_q_tgt = torch.where(support, F.log_softmax(tgt_logits, dim=-1), 0.0)
                    q_tgt = torch.where(support, log_q_tgt.exp(), 0.0)
                    kl_per_query = (q_tgt * (log_q_tgt - log_p_stu)).sum(dim=-1)
                    raw_kl = (kl_per_query * query_gate).sum() / gate_denom

                    zh_elem = F.huber_loss(
                        z_stu,
                        z_fuse.detach(),
                        reduction="none",
                        delta=float(zhuber_delta),
                    )
                    valid_len = support.sum(dim=-1).clamp_min(1).float()
                    zh_unif = (zh_elem * support.float()).sum(dim=-1) / valid_len
                    if bool(zhuber_fg_balanced):
                        z_max_k = z_fuse.detach().masked_fill(~support, -1e4).amax(dim=-1).clamp_min(0.0)
                        tau_thing_adapt = torch.maximum(
                            torch.full_like(chi, float(part_fg_tau)),
                            0.35 * z_max_k,
                        )
                        if category_is_stuff is not None:
                            st_mask_zh = category_is_stuff.to(device=device, dtype=torch.bool)
                            tau_role_zh = torch.where(
                                st_mask_zh,
                                torch.full_like(chi, min(float(part_fg_tau), 0.35)),
                                tau_thing_adapt,
                            )
                        else:
                            tau_role_zh = tau_thing_adapt
                        fg_sup = support & (z_fuse.detach() > tau_role_zh[:, :, None])
                        bg_sup = support & (~fg_sup)
                        fg_cnt = fg_sup.sum(dim=-1).float()
                        bg_cnt = bg_sup.sum(dim=-1).float()
                        both_fb = (fg_cnt >= 3.5) & (bg_cnt >= 3.5)
                        zh_fg = (zh_elem * fg_sup.float()).sum(dim=-1) / fg_cnt.clamp_min(1.0)
                        zh_bg = (zh_elem * bg_sup.float()).sum(dim=-1) / bg_cnt.clamp_min(1.0)
                        zh_per_query = torch.where(both_fb, 0.5 * zh_fg + 0.5 * zh_bg, zh_unif)
                    else:
                        zh_per_query = zh_unif
                    raw_zh = (zh_per_query * query_gate).sum() / gate_denom

                    action_kl_val = torch.where(any_cat_valid, raw_kl, action_kl_val)
                    action_zh_val = torch.where(any_cat_valid, raw_zh, action_zh_val)
                    raw_action = float(kl_weight) * action_kl_val + float(zhuber_weight) * action_zh_val
                    action_loss = (float(action_weight) * w_scale) * raw_action

            # Branch II-C: Synonym-Safe Open-Lexicon Dense Pixel-Text Alignment
            need_vl_branch = (float(vl_dense_weight) > 0.0) or bool(export_vl_targets)
            if need_vl_branch and w_scale > 0.0 and any_cat_valid:
                if lexicon_hub_shift is not None:
                    hub_vec = lexicon_hub_shift.detach().to(device=device, dtype=torch.float32).clamp(-1.0, 1.0)
                    default_hub_pos = hub_vec[safe_idx]
                else:
                    hub_vec = None
                    default_hub_pos = torch.zeros(safe_idx.shape, dtype=torch.float32, device=device)
                hub_pos = (
                    student_pos_hub_shift.detach().to(device=device, dtype=torch.float32).clamp(-1.0, 1.0)
                    if student_pos_hub_shift is not None
                    else default_hub_pos
                )

                use_vl_margin_family = bool(vl_margin) or bool(vl_weighted_centered)
                if use_vl_margin_family:
                    has_neg_tensor = neg_category_indices is not None and neg_category_indices.numel() > 0
                    if has_neg_tensor:
                        safe_neg_idx = (
                            neg_category_indices.to(device=device).long().clamp(0, text_embeddings.shape[0] - 1)
                        )
                        if neg_category_valid is not None:
                            neg_valid_b = (neg_category_valid.to(device=device) > 0.5) & valid_patch.any(dim=-1)[:, None]
                        else:
                            neg_valid_b = torch.ones_like(safe_neg_idx, dtype=torch.bool)
                        text_neg_stu = (
                            F.normalize(student_neg_text_sel.detach().to(device=device, dtype=torch.float32), dim=-1)
                            if student_neg_text_sel is not None
                            else F.normalize(text_embeddings.detach().float(), dim=-1)[safe_neg_idx]
                        )
                        r_stu_neg = torch.einsum("bchw,bmc->bmhw", stu_aligned.float(), text_neg_stu).flatten(2)
                        default_hub_neg = (
                            hub_vec[safe_neg_idx]
                            if hub_vec is not None
                            else torch.zeros(safe_neg_idx.shape, dtype=torch.float32, device=device)
                        )
                        hub_neg = (
                            student_neg_hub_shift.detach().to(device=device, dtype=torch.float32).clamp(-1.0, 1.0)
                            if student_neg_hub_shift is not None
                            else default_hub_neg
                        )
                        vl_text_bank = torch.cat([text_sel_stu, text_neg_stu], dim=1)
                        vl_slot_valid = torch.cat([cat_valid, neg_valid_b], dim=1)
                        vl_hub = torch.cat([hub_pos, hub_neg], dim=1)
                    else:
                        neg_valid_b = None
                        r_stu_neg = None
                        hub_neg = None
                        vl_text_bank = text_sel_stu
                        vl_slot_valid = cat_valid
                        vl_hub = hub_pos

                    with torch.no_grad():
                        # VFM-partition-guided positive posterior: weight fused z-scores by Rayleigh coherence
                        # `chi` and role threshold, then diffuse 1 step along sparse DINOv2 partition neighbors
                        # (`s_mat > omni_vfm_tau`, gated by `pi_mat` when partitioned) so patches in the same
                        # VFM segment share a consistent positive concept target while keeping 0 mass on negatives.
                        img_has_c = cat_valid.any(dim=-1)
                        if bool(vl_weighted_centered):
                            z_max_vl = z_fuse.detach().masked_fill(~support, -1e4).amax(dim=-1).clamp_min(0.0)
                            tau_thing_vl = torch.maximum(
                                torch.full_like(chi, float(part_fg_tau)),
                                0.35 * z_max_vl,
                            )
                        else:
                            tau_thing_vl = torch.full_like(chi, float(part_fg_tau))
                        if category_is_stuff is not None:
                            st_vl = category_is_stuff.to(device=device, dtype=torch.bool)
                            tau_vl_slot = torch.where(
                                st_vl,
                                torch.full_like(chi, min(float(part_fg_tau), 0.35)),
                                tau_thing_vl,
                            )
                        else:
                            tau_vl_slot = tau_thing_vl
                        ql_part = ((z_fuse * chi[:, :, None] - tau_vl_slot[:, :, None]) / 0.5).masked_fill(
                            ~cat_valid[:, :, None], -1e4
                        )
                        ql_part = torch.where(img_has_c[:, None, None], ql_part, torch.zeros_like(ql_part))
                        q_init = torch.where(
                            cat_valid[:, :, None], F.softmax(ql_part, dim=1), torch.zeros_like(ql_part)
                        )
                        eye_vl = torch.eye(num_tokens, dtype=torch.bool, device=device)[None, :, :]
                        piv_vl = float(omni_vfm_tau)
                        tau_m_vl = max(float(markov_temp), 0.02)
                        s_vl_clean = s_mat.clamp(-1.0, 1.0)
                        edge_vl = pair_valid & (~eye_vl) & (s_vl_clean > piv_vl)
                        exp_vl = torch.exp(((s_vl_clean - piv_vl) / tau_m_vl).clamp(0.0, 8.0))
                        if pi_mat is not None:
                            exp_vl = exp_vl * pi_mat
                        w_vl_cand = torch.where(edge_vl, exp_vl, 0.0)
                        k_vl_nbr = min(num_tokens, max(int(omni_topk), int(round(0.01 * float(num_tokens)))))
                        tk_vl_vals, tk_vl_idx = w_vl_cand.topk(k_vl_nbr, dim=-1)
                        w_vl_m = torch.zeros_like(w_vl_cand).scatter_(-1, tk_vl_idx, tk_vl_vals)
                        row_vl_tot = w_vl_m.sum(dim=-1, keepdim=True)  # [B, N, 1]
                        has_vl_nbr = row_vl_tot > 1e-4
                        p_vl_nbr = torch.where(has_vl_nbr, w_vl_m / row_vl_tot.clamp_min(1e-6), 0.0)
                        nbr_vl_gate = torch.where(
                            has_vl_nbr, 0.5 * (row_vl_tot / (0.25 + row_vl_tot)), torch.zeros_like(row_vl_tot)
                        ).transpose(1, 2)  # [B, 1, N]
                        q_prop = torch.bmm(q_init, p_vl_nbr.transpose(1, 2))  # [B, K, N]
                        q_mix = ((1.0 - nbr_vl_gate) * q_init + nbr_vl_gate * q_prop) * cat_valid[:, :, None].float()
                        q_mix_sum = q_mix.sum(dim=1, keepdim=True)
                        q_prob_pos = torch.where(
                            cat_valid[:, :, None] & (q_mix_sum > 1e-6),
                            q_mix / q_mix_sum.clamp_min(1e-6),
                            q_init,
                        )
                        eps_ls = float(max(0.0, min(0.4, vl_label_smooth)))
                        k_val_cnt = cat_valid.float().sum(dim=1, keepdim=True).clamp_min(1.0)[:, :, None]
                        q_pos_smooth = torch.where(
                            cat_valid[:, :, None],
                            (1.0 - eps_ls) * q_prob_pos + (eps_ls / k_val_cnt),
                            torch.zeros_like(q_prob_pos),
                        )
                        k_star = q_pos_smooth.masked_fill(~cat_valid[:, :, None], -1.0).argmax(dim=1, keepdim=True)
                        sigma_r_star = (
                            std_r.detach()
                            .clamp_min(float(std_floor))[:, :, None]
                            .expand_as(q_pos_smooth)
                            .gather(1, k_star)
                            .squeeze(1)
                        )

                        img_vl_ok = (vl_slot_valid.sum(dim=-1) >= 2) & cat_valid.any(dim=-1)
                        if p_fg is not None:
                            w_base = p_fg.detach() * valid_patch.float() * img_vl_ok[:, None].float()
                        else:
                            w_base = valid_patch.float() * img_vl_ok[:, None].float()

                        if bool(vl_weighted_centered):
                            # Confidence & entropy coverage gate: restrict VL supervision to high-confidence
                            # grounded tokens (~30-45% coverage instead of 80% max-z artifact), and handle K=1 safely.
                            ql_peak = ql_part.amax(dim=1)  # [B, N]
                            pos_evid = (ql_peak > 0.0).float()
                            q_peak_pos = q_prob_pos.masked_fill(~cat_valid[:, :, None], 0.0).amax(dim=1)
                            k_cnt_1d = cat_valid.float().sum(dim=1)  # [B]
                            multi_k = (k_cnt_1d >= 1.5)[:, None]
                            ent_q = -(q_prob_pos * q_prob_pos.clamp_min(1e-8).log()).sum(dim=1)
                            log_k = k_cnt_1d.clamp_min(2.0).log()[:, None]
                            ent_sharp = (1.0 - (ent_q / log_k)).clamp(0.0, 1.0)
                            gate_multi = pos_evid * (q_peak_pos >= float(vl_conf_tau)).float() * ent_sharp
                            gate_single = (ql_peak > 0.5).float() * torch.sigmoid(ql_peak)
                            cov_gate = torch.where(multi_k, gate_multi, gate_single)
                            w_lex = w_base * cov_gate
                            margin_gate_vl = torch.where(
                                multi_k,
                                pos_evid * (q_peak_pos >= float(vl_margin_conf_tau)).float(),
                                (ql_peak > 1.0).float(),
                            )
                            margin_m = torch.minimum(
                                0.5 * sigma_r_star,
                                torch.full_like(sigma_r_star, float(vl_margin_cap)),
                            )
                        else:
                            w_lex = w_base
                            margin_gate_vl = None
                            margin_m = 0.5 * sigma_r_star

                        vl_cov_mean_out = (
                            ((w_lex > 1e-5).float() * valid_patch.float()).sum()
                            / valid_patch.float().sum().clamp_min(1.0)
                        ).detach()

                    if bool(vl_weighted_centered):
                        r_pos_tilde = _weighted_zero_mean_drift_reparam(r_stu, w_lex, valid_patch) - hub_pos[:, :, None]
                        if r_stu_neg is not None and hub_neg is not None:
                            r_neg_tilde = (
                                _weighted_zero_mean_drift_reparam(r_stu_neg, w_lex, valid_patch) - hub_neg[:, :, None]
                            )
                            r_all_tilde = torch.cat([r_pos_tilde, r_neg_tilde], dim=1)
                        else:
                            r_neg_tilde = None
                            r_all_tilde = r_pos_tilde
                    else:
                        r_pos_tilde = _zero_mean_drift_reparam(r_stu, valid_patch) - hub_pos[:, :, None]
                        if r_stu_neg is not None and hub_neg is not None:
                            r_neg_tilde = _zero_mean_drift_reparam(r_stu_neg, valid_patch) - hub_neg[:, :, None]
                            r_all_tilde = torch.cat([r_pos_tilde, r_neg_tilde], dim=1)
                        else:
                            r_neg_tilde = None
                            r_all_tilde = r_pos_tilde

                    tau_vl = max(float(vl_dense_temp), 0.01)
                    slot_mask_3d = vl_slot_valid[:, :, None]
                    stu_vl_logits = (r_all_tilde / tau_vl).masked_fill(~slot_mask_3d, -1e4)
                    log_p_all = F.log_softmax(stu_vl_logits, dim=1)
                    ce_tok = -(q_pos_smooth * log_p_all[:, :num_k, :]).sum(dim=1)

                    if r_neg_tilde is not None and neg_valid_b is not None and float(vl_neg_margin_weight) > 0.0:
                        r_kstar = r_pos_tilde.gather(1, k_star).squeeze(1)
                        neg_m3 = neg_valid_b[:, :, None]
                        margin_arg = torch.where(
                            neg_m3,
                            ((r_neg_tilde - r_kstar[:, None, :] + margin_m[:, None, :]) / tau_vl).clamp(
                                -20.0, 20.0
                            ),
                            torch.zeros_like(r_neg_tilde),
                        )
                        neg_sp = F.softplus(margin_arg) * neg_m3.float()
                        neg_cnt_b = neg_valid_b.float().sum(dim=1)
                        has_neg_b = neg_cnt_b > 0.5
                        margin_tok = torch.where(
                            has_neg_b[:, None],
                            neg_sp.sum(dim=1) / neg_cnt_b[:, None].clamp_min(1.0),
                            torch.zeros_like(ce_tok),
                        )
                        if margin_gate_vl is not None:
                            margin_tok = margin_tok * margin_gate_vl
                        vl_tok = ce_tok + float(vl_neg_margin_weight) * margin_tok
                    else:
                        vl_tok = ce_tok

                    if float(vl_dense_weight) > 0.0:
                        w_sum = w_lex.sum()
                        raw_vl = torch.where(
                            w_sum > 1e-4,
                            (vl_tok * w_lex).sum() / w_sum.clamp_min(1e-4),
                            student_dense.new_zeros((), dtype=torch.float32),
                        )
                        vl_dense_loss = (float(vl_dense_weight) * w_scale) * raw_vl

                    if bool(export_vl_targets):
                        vl_text_bank_out = vl_text_bank.detach()
                        vl_slot_valid_out = vl_slot_valid.detach().float()
                        vl_hub_shift_out = vl_hub.detach()
                        vl_num_pos_out = int(num_k)
                        vl_target_map_out = (
                            torch.cat(
                                [w_lex[:, None, :], q_pos_smooth.detach(), margin_m.detach()[:, None, :]],
                                dim=1,
                            )
                            .contiguous()
                            .view(bsz, 2 + int(num_k), int(vfm_hw[0]), int(vfm_hw[1]))
                        )
                else:
                    # KL dense alignment path: preserve canonical `text_sel_tea`, `ref_aligned` (`tethered_ema`),
                    # and `default_hub_pos`.
                    r_stu_pos_v1 = (
                        torch.einsum("bchw,bkc->bkhw", stu_aligned.float(), text_sel_tea).flatten(2)
                        if student_pos_text_sel is not None
                        else r_stu
                    )
                    if semantic_reference_dense is not None:
                        with torch.no_grad():
                            r_ref_v1 = torch.einsum("bchw,bkc->bkhw", ref_aligned.float(), text_sel_tea).flatten(2)
                            mu_rv1, std_rv1, cent_rv1 = _masked_spatial_moments(r_ref_v1, support)
                            val_rv1 = (std_rv1 > STD_EPS) & cat_valid
                            z_rv1 = torch.where(
                                support & val_rv1[:, :, None],
                                cent_rv1 / std_rv1.clamp_min(STD_EPS)[:, :, None],
                                0.0,
                            )
                            u_mix_v1 = (1.0 - eff_alpha[:, :, None]) * z_rv1 + eff_alpha[:, :, None] * z_g
                            _, std_uv1, cent_uv1 = _masked_spatial_moments(u_mix_v1, support)
                            nonc_uv1 = (std_uv1 > STD_EPS) & cat_valid
                            z_fv1 = torch.where(
                                support & nonc_uv1[:, :, None],
                                cent_uv1 / std_uv1.clamp_min(STD_EPS)[:, :, None],
                                z_rv1,
                            )
                            r_tgt_pos_v1 = torch.where(support, mu_rv1[:, :, None] + std_rv1[:, :, None] * z_fv1, 0.0)
                    else:
                        r_tgt_pos_v1 = r_target
                    if neg_category_indices is not None and neg_category_indices.numel() > 0:
                        safe_neg_idx = (
                            neg_category_indices.to(device=device).long().clamp(0, text_embeddings.shape[0] - 1)
                        )
                        if neg_category_valid is not None:
                            neg_valid_b = (neg_category_valid.to(device=device) > 0.5) & valid_patch.any(dim=-1)[:, None]
                        else:
                            neg_valid_b = torch.ones_like(safe_neg_idx, dtype=torch.bool)
                        text_neg = F.normalize(text_embeddings.detach().float(), dim=-1)[safe_neg_idx]
                        r_stu_neg = torch.einsum("bchw,bmc->bmhw", stu_aligned.float(), text_neg).flatten(2)
                        with torch.no_grad():
                            r_ref_neg = torch.einsum("bchw,bmc->bmhw", ref_aligned.float(), text_neg).flatten(2)
                        hub_neg = (
                            hub_vec[safe_neg_idx]
                            if hub_vec is not None
                            else torch.zeros(safe_neg_idx.shape, dtype=torch.float32, device=device)
                        )
                        vl_text_bank = torch.cat([text_sel_tea, text_neg], dim=1)
                        vl_slot_valid = torch.cat([cat_valid, neg_valid_b], dim=1)
                        vl_hub = torch.cat([default_hub_pos, hub_neg], dim=1)
                        r_stu_vl = torch.cat([r_stu_pos_v1, r_stu_neg], dim=1) - vl_hub[:, :, None]
                        r_tgt_vl = torch.cat([r_tgt_pos_v1.detach(), r_ref_neg.detach()], dim=1) - vl_hub[:, :, None]
                    else:
                        vl_text_bank = text_sel_tea
                        vl_slot_valid = cat_valid
                        vl_hub = default_hub_pos
                        r_stu_vl = r_stu_pos_v1 - vl_hub[:, :, None]
                        r_tgt_vl = r_tgt_pos_v1.detach() - vl_hub[:, :, None]

                    img_vl_ok = (vl_slot_valid.sum(dim=-1) >= 2) & cat_valid.any(dim=-1)
                    if p_fg is not None:
                        w_lex = p_fg.detach() * valid_patch.float() * img_vl_ok[:, None].float()
                    else:
                        w_lex = valid_patch.float() * img_vl_ok[:, None].float()

                    tau_vl = max(float(vl_dense_temp), 0.01)
                    slot_mask_3d = vl_slot_valid[:, :, None]
                    stu_vl_logits = (r_stu_vl / tau_vl).masked_fill(~slot_mask_3d, -1e4)
                    tgt_vl_logits = (r_tgt_vl / tau_vl).masked_fill(~slot_mask_3d, -1e4)
                    log_p_vl = F.log_softmax(stu_vl_logits, dim=1)
                    log_q_vl = F.log_softmax(tgt_vl_logits, dim=1)
                    q_vl = log_q_vl.exp() * slot_mask_3d.float()
                    kl_tok = (q_vl * (log_q_vl - log_p_vl)).sum(dim=1)  # [B, N]

                    if float(vl_dense_weight) > 0.0:
                        w_sum = w_lex.sum()
                        raw_vl = torch.where(
                            w_sum > 1e-4,
                            (kl_tok * w_lex).sum() / w_sum.clamp_min(1.0),
                            student_dense.new_zeros((), dtype=torch.float32),
                        )
                        vl_dense_loss = (float(vl_dense_weight) * w_scale) * raw_vl

                    if bool(export_vl_targets):
                        vl_text_bank_out = vl_text_bank.detach()
                        vl_slot_valid_out = vl_slot_valid.detach().float()
                        vl_hub_shift_out = vl_hub.detach()
                        vl_num_pos_out = int(num_k)
                        vl_target_map_out = (
                            torch.cat([w_lex[:, None, :], r_tgt_vl.detach()], dim=1)
                            .contiguous()
                            .view(bsz, 1 + int(r_tgt_vl.shape[1]), int(vfm_hw[0]), int(vfm_hw[1]))
                        )

    # ------------------------------------------------------------------
    # Branch II-A: Omni-Vocabulary 512-D Feature Consolidation (TopK or Softmax-Markov)
    # ------------------------------------------------------------------
    need_omni_target = is_partitioned and w_scale > 0.0 and (float(omni_weight) > 0.0 or bool(export_purified_dense))
    if need_omni_target:
        with torch.autocast(device_type=device.type, enabled=False):
            with torch.no_grad():
                ref_flat = ref_flat_global  # [B, N, C]
                pair_valid = valid_patch[:, :, None] & valid_patch[:, None, :]
                s_clean = vfm_affinity.detach().float().clamp(-1.0, 1.0)

                if use_softmax_op:
                    # Sparse Graph-Softmax Markov Kernel:
                    # Restrict to top-K_nbr coherent DINOv2 neighbors above S > piv (zero cross-Stuff leak!)
                    # and weight neighbors via smooth temperature-scaled Softmax((S - piv)/tau_m) * Pi_b.
                    eye_n = torch.eye(num_tokens, dtype=torch.bool, device=device)[None, :, :]
                    tau_m = max(float(markov_temp), 0.02)
                    piv = float(omni_vfm_tau)
                    edge_valid = pair_valid & (~eye_n) & (s_clean > piv)
                    exp_s = torch.exp(((s_clean - piv) / tau_m).clamp(0.0, 8.0))
                    if pi_mat is not None:
                        exp_s = exp_s * pi_mat
                    w_cand = torch.where(edge_valid, exp_s, 0.0)
                    k_nbr = min(num_tokens, max(int(omni_topk), int(round(0.01 * float(num_tokens)))))
                    tk_vals, tk_idx = w_cand.topk(k_nbr, dim=-1)
                    w_markov = torch.zeros_like(w_cand).scatter_(-1, tk_idx, tk_vals)
                    row_tot = w_markov.sum(dim=-1, keepdim=True)  # [B, N, 1]
                    has_nbr = row_tot > 1e-4
                    nbr_gate = torch.where(has_nbr, row_tot / (0.25 + row_tot), torch.zeros_like(row_tot))
                    p_nbr = torch.where(has_nbr, w_markov / row_tot.clamp_min(1e-6), 0.0)
                    prop_flat = torch.bmm(p_nbr, ref_flat)
                    eff_omni_a = float(omni_alpha) * nbr_gate
                    f_target = F.normalize((1.0 - eff_omni_a) * ref_flat + eff_omni_a * prop_flat, dim=-1)
                else:
                    s_valid = torch.where(pair_valid, s_clean, -1.0)
                    w_pos = F.relu(s_valid - float(omni_vfm_tau)).square()
                    if pi_mat is not None:
                        w_pos = w_pos * pi_mat
                    w_pos = torch.where(pair_valid, w_pos, 0.0)

                    k_nbr = min(max(1, int(omni_topk)), num_tokens)
                    tk_vals, tk_idx = w_pos.topk(k_nbr, dim=-1)
                    w_sparse = torch.zeros_like(w_pos).scatter_(-1, tk_idx, tk_vals)
                    row_sum = w_sparse.sum(dim=-1, keepdim=True)
                    has_nbr = row_sum > 1e-5
                    w_norm = torch.where(has_nbr, w_sparse / row_sum.clamp_min(1e-6), 0.0)
                    prop_flat = torch.bmm(w_norm, ref_flat)
                    eff_omni_a = torch.where(
                        has_nbr,
                        torch.full_like(row_sum, float(omni_alpha)),
                        torch.zeros_like(row_sum),
                    )
                    f_target = F.normalize((1.0 - eff_omni_a) * ref_flat + eff_omni_a * prop_flat, dim=-1)

                # Non-local occlusion-bridging Stuff mode prototype consolidation
                if (
                    int(latent_stuff_modes) > 1
                    and float(stuff_proto_beta) > 0.0
                    and bg_proto_field is not None
                    and bg_mass_saved is not None
                ):
                    beta_bg = float(max(0.0, min(0.8, stuff_proto_beta)))
                    bg_w = (beta_bg * bg_mass_saved)[:, :, None]
                    f_target = F.normalize((1.0 - bg_w) * f_target + bg_w * bg_proto_field, dim=-1)

                if bool(export_purified_dense):
                    purified_dense_map = (
                        f_target.detach()
                        .transpose(1, 2)
                        .contiguous()
                        .view(bsz, -1, int(vfm_hw[0]), int(vfm_hw[1]))
                    )
                    if bg_mass_saved is not None:
                        bg_mass_spatial = (
                            bg_mass_saved.detach()
                            .contiguous()
                            .view(bsz, 1, int(vfm_hw[0]), int(vfm_hw[1]))
                        )

            if float(omni_weight) > 0.0:
                stu_flat = F.normalize(stu_aligned.float().flatten(2).transpose(1, 2), dim=-1)  # [B, N, C]
                compat_for_fn = pi_mat if int(latent_stuff_modes) > 1 else fg_compat_mat
                raw_omni = _compute_omni_feature_loss(
                    stu_flat=stu_flat,
                    f_target=f_target.detach(),
                    valid_patch=valid_patch,
                    nce_temperature=float(omni_nce_temp),
                    nce_max_tokens=256,
                    cos_mix=float(omni_cos_mix),
                    vfm_affinity=s_clean,
                    fg_compat=compat_for_fn,
                    mask_false_negatives=is_partitioned,
                )
                omni_loss = (float(omni_weight) * w_scale) * raw_omni

    # ------------------------------------------------------------------
    # Branch I: Semantic-Weighted / Boundary-Carved Operator Kernel Alignment
    # ------------------------------------------------------------------
    kernel_loss = student_dense.new_zeros((), dtype=torch.float32)
    if float(kernel_weight) > 0.0:
        with torch.autocast(device_type=device.type, enabled=False):
            s_target = vfm_affinity.detach().float()
            if is_partitioned and pi_mat is not None and float(kernel_boundary_beta) > 0.0 and w_scale > 0.0:
                eff_cut = float(max(0.0, min(0.8, kernel_boundary_beta * w_scale)))
                eye_n = torch.eye(num_tokens, dtype=torch.bool, device=device)[None, :, :]
                pos_offdiag = (s_target > 0.0) & (~eye_n)
                s_carved = s_target * ((1.0 - eff_cut) + eff_cut * pi_mat)
                s_target = torch.where(pos_offdiag, s_carved, s_target)

            diff = s_target - student_affinity.float()  # [B, N, N]
            if mask_kernel_padding:
                pair_mask = (valid_patch[:, :, None] & valid_patch[:, None, :]).float()
                diff = diff * pair_mask
                row_norms = diff.norm(p=2, dim=-1)
                raw_pi = valid_patch.float() * (
                    1.0 + float(kernel_salience_gamma) * w_scale * salience_weights
                )
                pi = raw_pi / raw_pi.sum(dim=-1, keepdim=True).clamp_min(1e-6)
                per_image_kernel = (row_norms * pi).sum(dim=-1)
                kernel_loss = float(kernel_weight) * per_image_kernel.mean()
            else:
                row_norms = diff.norm(p=2, dim=-1)
                raw_pi = 1.0 + float(kernel_salience_gamma) * w_scale * salience_weights
                pi = raw_pi / raw_pi.sum(dim=-1, keepdim=True).clamp_min(1e-6)
                kernel_loss = float(kernel_weight) * (row_norms * pi).sum(dim=-1).mean()

    sem_optim = action_loss + vl_dense_loss
    total_sgsr = kernel_loss + sem_optim + omni_loss
    diagnostics = OperatorSGSRDiagnostics(
        loss_total=total_sgsr.detach(),
        loss_kernel=kernel_loss.detach(),
        loss_action=action_loss.detach(),
        loss_omni=omni_loss.detach(),
        loss_action_kl=action_kl_val.detach(),
        loss_action_zhuber=action_zh_val.detach(),
        warmup_scale=student_dense.new_tensor(w_scale).detach(),
        coherence_mean=coherence_mean.detach(),
        fg_fraction_mean=fg_fraction_mean.detach(),
        valid_queries=valid_query_count.detach(),
        ref_std_mean=ref_std_mean.detach(),
        target_std_mean=tgt_std_mean.detach(),
        target_mean_err_max=mean_err_max.detach(),
        target_std_err_max=std_err_max.detach(),
        stuff_modes_mean=stuff_modes_mean.detach(),
        purified_dense=purified_dense_map,
        bg_mass_map=bg_mass_spatial,
        part_map=part_map_spatial,
        loss_vl_dense=vl_dense_loss.detach(),
        vl_text_bank=vl_text_bank_out,
        vl_slot_valid=vl_slot_valid_out,
        vl_hub_shift=vl_hub_shift_out,
        vl_target_map=vl_target_map_out,
        sem_optim_loss=sem_optim,
        vl_num_pos_slots=vl_num_pos_out,
        vl_coverage_mean=vl_cov_mean_out,
    )
    return total_sgsr, diagnostics
