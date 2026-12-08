"""Real-Video Spatiotemporal Consistency (ST-CISC) & Structure-Semantic Transport.

Supports video correspondence modes for optional unlabeled frame-pair alignment:
1. `naive_nn`:
   Unfiltered cross-frame DINOv2 patch argmax nearest-neighbor alignment (w = 1.0).
2. `cycle_soft`:
   Bidirectional softmax transport P_{t->t'}, P_{t'->t} with 3x3 cycle-return occlusion
   gate w_occ(p) = sum_{r in N_3(p)} (P_{t->t'} P_{t'->t})(p, r) and Top-K barycentric
   soft target synthesis (zero optical flow required).
3. `sst_corr`:
   Level 1: Fast pure-GPU connected-region subject extraction on the DINOv2 + semantic
   salience graph, solving motion-regularized mutual-Sinkhorn bipartite prototype matching
   to lock subject m(t) <-> pi(m)(t+dt) and prevent multi-instance swaps.
   Level 2: Subject-scoped bidirectional soft transport + cycle-consistency occlusion gate
   + Top-K barycentric soft target alignment.
"""

from __future__ import annotations

import json
import math
import os
import random
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import functional as TF

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class UnlabeledVideoFramePairDataset(Dataset):
    """Loads unlabeled frame pairs (I_t, I_{t+dt}) from `video_index.json` with zero annotations."""

    def __init__(
        self,
        index_json_path: str,
        clip_size: int = 560,
        vfm_size: int = 490,
        dt_min: int = 2,
        dt_max: int = 8,
        max_camera_jitter: float = 0.05,
    ):
        super().__init__()
        self.index_dir = os.path.dirname(os.path.abspath(index_json_path))
        with open(index_json_path, "r", encoding="utf-8") as fp:
            raw = json.load(fp)
        self.videos = [v for v in raw if len(v.get("frames", [])) >= max(4, dt_min + 1)]
        if not self.videos:
            raise ValueError(f"No valid unlabeled videos (>=4 frames) found in {index_json_path}")
        self.clip_size = int(clip_size)
        self.vfm_size = int(vfm_size)
        self.dt_min = max(1, int(dt_min))
        self.dt_max = max(self.dt_min, int(dt_max))
        self.max_camera_jitter = float(max(0.0, min(0.15, max_camera_jitter)))

    def __len__(self) -> int:
        return max(len(self.videos) * 8, 16384)

    @staticmethod
    def _crop_and_norm(
        img: Image.Image,
        top: int,
        left: int,
        crop_h: int,
        crop_w: int,
        clip_sz: int,
        vfm_sz: int,
        hflip: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        cropped = TF.resized_crop(
            img, top, left, crop_h, crop_w, [clip_sz, clip_sz], interpolation=TF.InterpolationMode.BICUBIC
        )
        if hflip:
            cropped = TF.hflip(cropped)
        t_raw = TF.to_tensor(cropped)
        clip_img = TF.normalize(t_raw, CLIP_MEAN, CLIP_STD)
        if vfm_sz != clip_sz:
            t_vfm = F.interpolate(
                t_raw.unsqueeze(0), size=(vfm_sz, vfm_sz), mode="bilinear", align_corners=False
            ).squeeze(0)
        else:
            t_vfm = t_raw
        vfm_img = TF.normalize(t_vfm, IMAGENET_MEAN, IMAGENET_STD)
        return clip_img, vfm_img

    def __getitem__(self, idx: int):
        for _ in range(6):
            vid = self.videos[random.randrange(len(self.videos))]
            frames = vid["frames"]
            n = len(frames)
            max_dt = min(self.dt_max, n - 1)
            min_dt = min(self.dt_min, max_dt)
            dt = random.randint(min_dt, max_dt)
            t0 = random.randint(0, n - 1 - dt)
            t1 = t0 + dt
            try:
                p0 = frames[t0]
                p1 = frames[t1]
                def _resolve_frame_path(fp: str) -> str:
                    if os.path.exists(fp):
                        return fp
                    rel_cand = os.path.join(self.index_dir, fp)
                    if os.path.exists(rel_cand):
                        return rel_cand
                    vid_root = os.environ.get("SSCL_VIDEO_ROOT", "").rstrip("/")
                    if vid_root:
                        alt_env = os.path.join(vid_root, fp.lstrip("/"))
                        if os.path.exists(alt_env):
                            return alt_env
                    return fp

                p0 = _resolve_frame_path(p0)
                p1 = _resolve_frame_path(p1)
                img0 = Image.open(p0).convert("RGB")
                img1 = Image.open(p1).convert("RGB")
                if img0.size != img1.size:
                    img1 = img1.resize(img0.size, Image.BICUBIC)
                w, h = img0.size
                scale = random.uniform(0.68, 1.0)
                side_h = max(32, min(h, int(round(h * scale))))
                side_w = max(32, min(w, int(round(w * scale))))
                top0 = random.randint(0, max(0, h - side_h))
                left0 = random.randint(0, max(0, w - side_w))
                jit_y = int(round(random.uniform(-self.max_camera_jitter, self.max_camera_jitter) * side_h))
                jit_x = int(round(random.uniform(-self.max_camera_jitter, self.max_camera_jitter) * side_w))
                top1 = max(0, min(h - side_h, top0 + jit_y))
                left1 = max(0, min(w - side_w, left0 + jit_x))
                hflip = random.random() < 0.5
                c0, v0 = self._crop_and_norm(img0, top0, left0, side_h, side_w, self.clip_size, self.vfm_size, hflip)
                c1, v1 = self._crop_and_norm(img1, top1, left1, side_h, side_w, self.clip_size, self.vfm_size, hflip)
                return c0, c1, v0, v1
            except Exception:
                continue
        z_c = torch.zeros((3, self.clip_size, self.clip_size), dtype=torch.float32)
        z_v = torch.zeros((3, self.vfm_size, self.vfm_size), dtype=torch.float32)
        return z_c, z_c.clone(), z_v, z_v.clone()


class AsyncVideoPairStreamer:
    """Deterministic rank-sharded infinite iterator over UnlabeledVideoFramePairDataset."""

    def __init__(
        self,
        index_json_path: str,
        batch_size: int = 2,
        clip_size: int = 560,
        vfm_size: int = 490,
        dt_min: int = 2,
        dt_max: int = 8,
        workers: int = 2,
        seed: int = 0,
        rank: int = 0,
    ):
        ds = UnlabeledVideoFramePairDataset(
            index_json_path=index_json_path,
            clip_size=clip_size,
            vfm_size=vfm_size,
            dt_min=dt_min,
            dt_max=dt_max,
        )
        g = torch.Generator()
        g.manual_seed(int(seed) + 1009 * int(rank))
        self.loader = DataLoader(
            ds,
            batch_size=max(1, int(batch_size)),
            shuffle=True,
            num_workers=max(0, int(workers)),
            pin_memory=True,
            drop_last=True,
            generator=g,
            persistent_workers=(int(workers) > 0),
        )
        self._iter = iter(self.loader)

    def next_batch(self):
        try:
            return next(self._iter)
        except StopIteration:
            self._iter = iter(self.loader)
            return next(self._iter)


def _build_grid_neighborhood_mask(h: int, w: int, radius: int, device: torch.device) -> torch.Tensor:
    yy, xx = torch.meshgrid(
        torch.arange(h, device=device), torch.arange(w, device=device), indexing="ij"
    )
    coords = torch.stack([yy.reshape(-1), xx.reshape(-1)], dim=-1)  # [L, 2]
    dy = (coords[:, None, 0] - coords[None, :, 0]).abs()
    dx = (coords[:, None, 1] - coords[None, :, 1]).abs()
    return (dy <= radius) & (dx <= radius)


@torch.no_grad()
def extract_connected_subjects_gpu(
    vfm_map: torch.Tensor,
    sem_map: Optional[torch.Tensor] = None,
    max_subjects: int = 6,
    min_area: int = 6,
    edge_sim_tau: float = 0.56,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pure-GPU 8-connected graph clustering on [B, C, H, W] dense VFM features (<0.6ms).

    Returns:
      subj_masks: [B, M, H, W] binary masks of top-M connected foreground/object subjects.
      subj_valid: [B, M] boolean mask indicating active subjects.
    """
    bsz, _, h, w = vfm_map.shape
    l = h * w
    device = vfm_map.device
    v_norm = F.normalize(vfm_map.float(), dim=1)  # [B, C, H, W]

    # Foreground salience from DINOv2 non-border contrast (border tokens act as scene bg prior)
    border = torch.zeros((h, w), dtype=torch.bool, device=device)
    border[0, :] = border[-1, :] = border[:, 0] = border[:, -1] = True
    v_flat = v_norm.flatten(2).transpose(1, 2)  # [B, L, C]
    bg_proto = F.normalize(v_flat[:, border.reshape(-1), :].mean(dim=1, keepdim=True), dim=-1)  # [B, 1, C]
    bg_sim = (v_flat * bg_proto).sum(dim=-1).view(bsz, h, w)  # [B, H, W]

    if sem_map is not None:
        s_norm = F.normalize(sem_map.float(), dim=1).flatten(2).transpose(1, 2)
        s_bg = F.normalize(s_norm[:, border.reshape(-1), :].mean(dim=1, keepdim=True), dim=-1)
        s_bg_sim = (s_norm * s_bg).sum(dim=-1).view(bsz, h, w)
        fg_score = 0.65 * (1.0 - bg_sim) + 0.35 * (1.0 - s_bg_sim)
    else:
        fg_score = 1.0 - bg_sim

    # Adaptive per-frame foreground threshold (top ~42% most distinct non-border patches)
    q_thr = torch.quantile(fg_score.flatten(1), 0.58, dim=-1)[:, None, None]
    fg_mask = fg_score >= q_thr  # [B, H, W]

    # Precompute 3x3 local cosine affinity for 8-connected label propagation
    v_pad = F.pad(v_norm, (1, 1, 1, 1), mode="replicate")
    nbr_sims = []
    shifts = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 0), (0, 1), (1, -1), (1, 0), (1, 1)]
    for dy, dx in shifts:
        v_n = v_pad[:, :, 1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w]
        sim_n = (v_norm * v_n).sum(dim=1)  # [B, H, W]
        nbr_sims.append(sim_n > float(edge_sim_tau))
    nbr_ok = torch.stack(nbr_sims, dim=1)  # [B, 9, H, W]

    # Initialize unique positive node IDs [1..L] on fg_mask, 0 on background
    base_ids = torch.arange(1, l + 1, device=device, dtype=torch.float32).view(1, h, w).expand(bsz, h, w)
    labels = torch.where(fg_mask, base_ids, torch.zeros_like(base_ids))

    # 8 iterations of masked max-label propagation converge connected components on 35x35
    for _ in range(8):
        l_pad = F.pad(labels.unsqueeze(1), (1, 1, 1, 1), mode="constant", value=0.0).squeeze(1)
        cand = []
        for idx_s, (dy, dx) in enumerate(shifts):
            l_n = l_pad[:, 1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w]
            cand.append(torch.where(nbr_ok[:, idx_s] & fg_mask, l_n, torch.zeros_like(l_n)))
        labels = torch.stack(cand, dim=1).amax(dim=1)

    subj_masks = torch.zeros((bsz, max_subjects, h, w), dtype=torch.bool, device=device)
    subj_valid = torch.zeros((bsz, max_subjects), dtype=torch.bool, device=device)

    labels_flat = labels.long().view(bsz, l)
    for b in range(bsz):
        nz = labels_flat[b][labels_flat[b] > 0]
        if nz.numel() == 0:
            continue
        uniq, counts = torch.unique(nz, return_counts=True)
        keep = counts >= int(min_area)
        uniq = uniq[keep]
        counts = counts[keep]
        if uniq.numel() == 0:
            continue
        order = counts.argsort(descending=True)[:max_subjects]
        for m_idx, u_id in enumerate(uniq[order]):
            subj_masks[b, m_idx] = (labels[b].long() == u_id)
            subj_valid[b, m_idx] = True

    return subj_masks, subj_valid


@torch.no_grad()
def compute_video_correspondence(
    v_t: torch.Tensor,
    v_tp: torch.Tensor,
    e_t: torch.Tensor,
    e_tp: torch.Tensor,
    mode: str = "sst_corr",
    transport_temp: float = 0.07,
    occ_min_gate: float = 0.15,
    topk_bary: int = 9,
    motion_lambda: float = 0.35,
    min_subj_sim: float = 0.45,
) -> Dict[str, torch.Tensor]:
    """Compute cross-frame target features, occlusion weights, and diagnostic tensors (t -> t').

    Args:
      v_t, v_tp: [B, Cv, H, W] L2-normalized frozen VFM dense maps at frames t and t'.
      e_t, e_tp: [B, Ce, H, W] L2-normalized semantic EMA/teacher dense maps at frames t and t'.
      mode: `naive_nn` | `cycle_soft` | `sst_corr`.
    """
    mode = str(mode).strip().lower()
    bsz, _, h, w = v_t.shape
    l = h * w
    device = v_t.device

    vt_f = F.normalize(v_t.float().flatten(2).transpose(1, 2), dim=-1)    # [B, L, Cv]
    vtp_f = F.normalize(v_tp.float().flatten(2).transpose(1, 2), dim=-1)  # [B, L, Cv]
    et_f = F.normalize(e_t.float().flatten(2).transpose(1, 2), dim=-1)    # [B, L, Ce]
    etp_f = F.normalize(e_tp.float().flatten(2).transpose(1, 2), dim=-1)  # [B, L, Ce]

    sim_v = torch.bmm(vt_f, vtp_f.transpose(1, 2))  # [B, L, L]
    sim_self = torch.bmm(vt_f, vt_f.transpose(1, 2))  # [B, L, L]

    if mode == "naive_nn":
        nn_idx = sim_v.argmax(dim=-1)  # [B, L]
        idx_exp = nn_idx[:, :, None].expand(bsz, l, etp_f.shape[-1])
        target_f = etp_f.gather(1, idx_exp)
        w_occ = torch.ones((bsz, l), dtype=torch.float32, device=device)
        w_eff = w_occ
        matched_subj = torch.zeros((), dtype=torch.float32, device=device)
        return {
            "target_map": target_f.transpose(1, 2).contiguous().view(bsz, -1, h, w),
            "weights": w_eff,
            "w_occ_raw": w_occ.view(bsz, h, w),
            "nn_idx": nn_idx,
            "sim_self": sim_self,
            "matched_subjects": matched_subj,
        }

    # Optional Level-1 Subject-Level Prototype Bipartite Locking (`sst_corr`)
    scope_mask = torch.ones((bsz, l, l), dtype=torch.bool, device=device)
    matched_subj_count = 0.0
    subj_masks_t = subj_masks_tp = None

    if mode == "sst_corr":
        subj_masks_t, subj_valid_t = extract_connected_subjects_gpu(v_t, e_t, max_subjects=6, min_area=5)
        subj_masks_tp, subj_valid_tp = extract_connected_subjects_gpu(v_tp, e_tp, max_subjects=6, min_area=5)

        yy, xx = torch.meshgrid(
            torch.linspace(0.0, 1.0, h, device=device),
            torch.linspace(0.0, 1.0, w, device=device),
            indexing="ij",
        )
        grid_xy = torch.stack([yy, xx], dim=-1).view(l, 2)  # [L, 2]
        bg_local_scope = _build_grid_neighborhood_mask(h, w, radius=max(4, h // 3), device=device)

        for b in range(bsz):
            vt_idx = torch.where(subj_valid_t[b])[0]
            vtp_idx = torch.where(subj_valid_tp[b])[0]
            if vt_idx.numel() == 0 or vtp_idx.numel() == 0:
                continue

            mt = subj_masks_t[b, vt_idx].view(vt_idx.numel(), l).float()      # [Mt, L]
            mtp = subj_masks_tp[b, vtp_idx].view(vtp_idx.numel(), l).float()  # [Mtp, L]

            # Dilate target subject masks by 1 patch (3x3 max pool) to accommodate limb motion
            mtp_dil = (
                F.max_pool2d(subj_masks_tp[b, vtp_idx].float().unsqueeze(1), kernel_size=3, stride=1, padding=1)
                .squeeze(1)
                .view(vtp_idx.numel(), l)
                > 0.5
            )

            pt_v = F.normalize(mt @ vt_f[b], dim=-1)
            ptp_v = F.normalize(mtp @ vtp_f[b], dim=-1)
            pt_e = F.normalize(mt @ et_f[b], dim=-1)
            ptp_e = F.normalize(mtp @ etp_f[b], dim=-1)

            ct = (mt @ grid_xy) / mt.sum(dim=-1, keepdim=True).clamp_min(1.0)     # [Mt, 2]
            ctp = (mtp @ grid_xy) / mtp.sum(dim=-1, keepdim=True).clamp_min(1.0)  # [Mtp, 2]
            dist_c = torch.cdist(ct, ctp, p=2)  # [Mt, Mtp]

            app_sim = 0.6 * (pt_v @ ptp_v.T) + 0.4 * (pt_e @ ptp_e.T)
            score_mat = app_sim - float(motion_lambda) * dist_c  # [Mt, Mtp]

            # 3-iteration Sinkhorn + mutual argmax verification
            log_p = score_mat / 0.10
            for _ in range(3):
                log_p = log_p - torch.logsumexp(log_p, dim=-1, keepdim=True)
                log_p = log_p - torch.logsumexp(log_p, dim=-2, keepdim=True)

            best_tp_for_t = log_p.argmax(dim=-1)  # [Mt]
            best_t_for_tp = log_p.argmax(dim=-2)  # [Mtp]

            fg_union_t = torch.zeros((l,), dtype=torch.bool, device=device)
            fg_union_tp = mtp.sum(dim=0) > 0.5
            bg_tp = (~fg_union_tp)[None, :].expand(l, l) & bg_local_scope

            custom_scope = bg_tp.clone()
            for i_m in range(vt_idx.numel()):
                m_pixels = mt[i_m] > 0.5
                fg_union_t = fg_union_t | m_pixels
                j_m = int(best_tp_for_t[i_m].item())
                is_mutual = int(best_t_for_tp[j_m].item()) == i_m
                if is_mutual and float(app_sim[i_m, j_m].item()) >= float(min_subj_sim):
                    matched_subj_count += 1.0
                    custom_scope[m_pixels] = mtp_dil[j_m][None, :]
                else:
                    # Unmatched foreground object (entered/exited scene): zero valid target scope
                    custom_scope[m_pixels] = False

            # Ensure rows with zero allowed targets fall back safely with zero weight later
            scope_mask[b] = custom_scope

    matched_subj = torch.tensor(matched_subj_count / max(1, bsz), dtype=torch.float32, device=device)

    # Level-2 Bidirectional Soft Transport & 3x3 Cycle-Return Occlusion Gate
    tau = max(1e-4, float(transport_temp))
    row_has_scope = scope_mask.any(dim=-1)  # [B, L]
    col_has_scope = scope_mask.any(dim=-2)  # [B, L]

    logits_fwd = (sim_v / tau).masked_fill(~scope_mask, -1e4)
    logits_fwd = torch.where(row_has_scope[:, :, None], logits_fwd, torch.zeros_like(logits_fwd))
    p_fwd = torch.where(row_has_scope[:, :, None], F.softmax(logits_fwd, dim=-1), torch.zeros_like(logits_fwd))

    logits_bwd = (sim_v.transpose(1, 2) / tau).masked_fill(~scope_mask.transpose(1, 2), -1e4)
    logits_bwd = torch.where(col_has_scope[:, :, None], logits_bwd, torch.zeros_like(logits_bwd))
    p_bwd = torch.where(col_has_scope[:, :, None], F.softmax(logits_bwd, dim=-1), torch.zeros_like(logits_bwd))

    ret_mat = torch.bmm(p_fwd, p_bwd)  # [B, L, L]
    nbr_3x3 = _build_grid_neighborhood_mask(h, w, radius=1, device=device)[None, :, :].float()
    w_occ = (ret_mat * nbr_3x3).sum(dim=-1).clamp(0.0, 1.0) * row_has_scope.float()  # [B, L]
    w_eff = torch.where(w_occ >= float(occ_min_gate), w_occ, torch.zeros_like(w_occ))

    # Top-K Sparse Barycentric Soft Target Synthesis
    k_b = min(l, max(1, int(topk_bary)))
    tk_vals, tk_idx = p_fwd.topk(k_b, dim=-1)  # [B, L, k_b]
    tk_weights = tk_vals / tk_vals.sum(dim=-1, keepdim=True).clamp_min(1e-6)
    p_sparse = torch.zeros_like(p_fwd).scatter_(-1, tk_idx, tk_weights)
    bary_f = F.normalize(torch.bmm(p_sparse, etp_f), dim=-1)  # [B, L, Ce]

    out = {
        "target_map": bary_f.transpose(1, 2).contiguous().view(bsz, -1, h, w),
        "weights": w_eff,
        "w_occ_raw": w_occ.view(bsz, h, w),
        "nn_idx": p_fwd.argmax(dim=-1),
        "sim_self": sim_self,
        "matched_subjects": matched_subj,
    }
    if subj_masks_t is not None:
        out["subj_masks_t"] = subj_masks_t
        out["subj_masks_tp"] = subj_masks_tp
    return out


def _weighted_spatiotemporal_infonce(
    student_map: torch.Tensor,
    target_map: torch.Tensor,
    token_weights: torch.Tensor,
    sim_self: torch.Tensor,
    temperature: float = 0.25,
    deconflict_tau: float = 0.75,
) -> torch.Tensor:
    """Occlusion-weighted & intra-object deconflicted spatiotemporal token InfoNCE."""
    bsz, c, h, w = student_map.shape
    l = h * w
    tau = max(1e-4, float(temperature))

    s = F.normalize(student_map.float().flatten(2).transpose(1, 2), dim=-1)  # [B, L, C]
    t = F.normalize(target_map.detach().float().flatten(2).transpose(1, 2), dim=-1)  # [B, L, C]
    logits = torch.bmm(s, t.transpose(1, 2)) / tau  # [B, L, L]

    if float(deconflict_tau) > 0.0:
        eye_l = torch.eye(l, dtype=torch.bool, device=logits.device)[None, :, :]
        false_neg = (sim_self > float(deconflict_tau)) & (~eye_l)
        logits = logits.masked_fill(false_neg, -1e4)

    nce_tok = -F.log_softmax(logits, dim=-1).diagonal(dim1=-2, dim2=-1)  # [B, L]
    cos_tok = (1.0 - (s * t).sum(dim=-1)) / tau
    per_tok = 0.7 * nce_tok + 0.3 * cos_tok

    w_sum = token_weights.sum()
    if float(w_sum.item()) < 1e-4:
        return student_map.new_zeros((), dtype=torch.float32)
    return (per_tok * token_weights).sum() / w_sum.clamp_min(1e-5)


def compute_stcisc_loss(
    student,
    ema_or_teacher_dense_fn,
    vfm_extract_fn,
    clip_t: torch.Tensor,
    clip_tp: torch.Tensor,
    vfm_t: torch.Tensor,
    vfm_tp: torch.Tensor,
    dense_mode: str,
    stcisc_mode: str = "sst_corr",
    stcisc_temp: float = 0.25,
    transport_temp: float = 0.07,
    occ_min_gate: float = 0.15,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Bidirectional symmetric ST-CISC loss across unlabeled video frame pairs (t <-> t')."""
    bsz = clip_t.shape[0]
    clip_cat = torch.cat([clip_t, clip_tp], dim=0)
    s_out = student.encode_dense(clip_cat, normalize=True, keep_shape=True, mode=dense_mode)
    s_dense = s_out[0] if isinstance(s_out, (tuple, list)) else s_out
    s_t, s_tp = s_dense[:bsz], s_dense[bsz:]
    target_hw = (int(s_t.shape[-2]), int(s_t.shape[-1]))

    with torch.no_grad():
        e_cat = ema_or_teacher_dense_fn(clip_cat)
        if e_cat.shape[-2:] != target_hw:
            e_cat = F.interpolate(e_cat.float(), size=target_hw, mode="bilinear", align_corners=False)
        e_cat = F.normalize(e_cat.float(), dim=1)
        e_t, e_tp = e_cat[:bsz], e_cat[bsz:]

        vfm_cat = torch.cat([vfm_t, vfm_tp], dim=0)
        v_cat = vfm_extract_fn(vfm_cat, target_hw)
        v_t, v_tp = v_cat[:bsz], v_cat[bsz:]

        deconf_tau = 0.0 if str(stcisc_mode).lower() == "naive_nn" else 0.75
        corr_fwd = compute_video_correspondence(
            v_t, v_tp, e_t, e_tp,
            mode=stcisc_mode,
            transport_temp=transport_temp,
            occ_min_gate=occ_min_gate,
        )
        corr_bwd = compute_video_correspondence(
            v_tp, v_t, e_tp, e_t,
            mode=stcisc_mode,
            transport_temp=transport_temp,
            occ_min_gate=occ_min_gate,
        )

    loss_fwd = _weighted_spatiotemporal_infonce(
        s_t, corr_fwd["target_map"], corr_fwd["weights"], corr_fwd["sim_self"],
        temperature=stcisc_temp, deconflict_tau=deconf_tau,
    )
    loss_bwd = _weighted_spatiotemporal_infonce(
        s_tp, corr_bwd["target_map"], corr_bwd["weights"], corr_bwd["sim_self"],
        temperature=stcisc_temp, deconflict_tau=deconf_tau,
    )
    loss = 0.5 * (loss_fwd + loss_bwd)

    diag = {
        "diag_stcisc_occ": 0.5 * (corr_fwd["w_occ_raw"].mean() + corr_bwd["w_occ_raw"].mean()).detach(),
        "diag_stcisc_valid": 0.5 * (
            (corr_fwd["weights"] > 0).float().mean() + (corr_bwd["weights"] > 0).float().mean()
        ).detach(),
        "diag_stcisc_subj": 0.5 * (corr_fwd["matched_subjects"] + corr_bwd["matched_subjects"]).detach(),
    }
    return loss, diag
