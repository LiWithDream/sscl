import torch
import torch.nn.functional as F
from torchvision.ops import roi_align


def _unwrap_dense_output(dense_out):
    if isinstance(dense_out, (tuple, list)):
        return dense_out[0]
    return dense_out


def _split_dense_output(dense_out):
    if isinstance(dense_out, (tuple, list)):
        if len(dense_out) >= 2:
            return dense_out[0], dense_out[1]
        return dense_out[0], None
    return dense_out, None


def _safe_mean(values: torch.Tensor, fallback: torch.Tensor):
    if values.numel() == 0:
        return fallback
    return values.mean()

def _weighted_sample_mean(values: torch.Tensor, sample_weight: torch.Tensor = None):
    if sample_weight is None:
        return values.mean()
    weights = sample_weight.to(device=values.device, dtype=values.dtype).view(-1)
    if weights.numel() != values.numel():
        return values.mean()
    return (values * weights).sum() / weights.sum().clamp_min(1e-6)

def _dense_alignment_map(student_feat: torch.Tensor, teacher_feat: torch.Tensor, mode: str, hybrid_alpha: float):
    mode = mode.lower()
    if mode == "cos":
        s = F.normalize(student_feat, dim=1)
        t = F.normalize(teacher_feat, dim=1)
        return 1.0 - (s * t).sum(dim=1)
    if mode == "l1":
        return (student_feat - teacher_feat).abs().mean(dim=1)
    if mode == "hybrid":
        alpha = float(max(0.0, min(1.0, hybrid_alpha)))
        s = F.normalize(student_feat, dim=1)
        t = F.normalize(teacher_feat, dim=1)
        cos_map = 1.0 - (s * t).sum(dim=1)
        l1_map = (student_feat - teacher_feat).abs().mean(dim=1)
        return alpha * cos_map + (1.0 - alpha) * l1_map
    raise ValueError(f"Unsupported dense alignment mode: {mode}")


def _token_infonce_loss(
    student_feat: torch.Tensor,
    teacher_feat: torch.Tensor,
    temperature: float,
    sample_weight: torch.Tensor = None,
    token_valid: torch.Tensor = None,
    fn_mask_tau: float = 0.0,
    part_compat: torch.Tensor = None,
    pi_guide_mode: str = "none",
    pi_tau: float = 0.68,
    boundary_gamma: float = 0.0,
):
    # student_feat / teacher_feat: [K, C, H, W]
    # InfoNCE over tokens within each ROI:
    # positive -> same token index, negatives -> other tokens in the same map.
    # Supports:
    #   (a) AD-CISC (`fn_mask_tau > 0`): raw teacher cosine threshold masking;
    #   (b) Pi-CISC (`pi_guide_mode in {'pi_only', 'soft_hybrid'}`): closed-loop SGSR
    #       semantic partition deconfliction + cross-boundary hard-negative emphasis.
    if student_feat.numel() == 0:
        return student_feat.new_zeros(())
    tau = float(max(1e-6, temperature))
    k, c, h, w = student_feat.shape
    l = h * w

    pi_mode = str(pi_guide_mode or "none").strip().lower()
    use_pi = (pi_mode in {"pi_only", "soft_hybrid", "max_union"}) and (part_compat is not None)

    if use_pi or float(fn_mask_tau) > 0.0:
        s = F.normalize(student_feat.float().flatten(2).transpose(1, 2), dim=-1)  # [K, L, C]
        t = F.normalize(teacher_feat.float().flatten(2).transpose(1, 2), dim=-1)  # [K, L, C]
        logits = torch.bmm(s, t.transpose(1, 2)) / tau                            # [K, L, L]
        eye_l = torch.eye(l, dtype=torch.bool, device=logits.device)[None, :, :]
        with torch.no_grad():
            sim_tt = torch.bmm(t.detach(), t.detach().transpose(1, 2))
            if use_pi:
                pc = part_compat.to(device=logits.device, dtype=torch.float32)
                if pc.shape == (k, l, l):
                    if pi_mode == "pi_only":
                        same_sem = pc
                    elif pi_mode == "max_union":
                        # Small-object-safe union deconfliction: preserves local tight small-object
                        # agreement (sim_tt) while rescuing articulated parts & multi-mode Stuff via Pi.
                        same_sem = torch.maximum(sim_tt.clamp(0.0, 1.0), 0.92 * pc)
                    else:
                        same_sem = 0.55 * pc + 0.45 * sim_tt.clamp(0.0, 1.0)
                    false_neg = (same_sem > float(pi_tau)) & (~eye_l)
                else:
                    use_pi = False
                    false_neg = (sim_tt > float(max(fn_mask_tau, 0.80))) & (~eye_l)
            else:
                false_neg = (sim_tt > float(fn_mask_tau)) & (~eye_l)

            if token_valid is not None:
                valid = token_valid.to(device=logits.device, dtype=torch.bool).reshape(k, l)
                if not bool(valid.any(dim=1).all().item()):
                    raise ValueError("Every masked CISC sample must retain at least one valid token.")
                col_ok = valid[:, None, :] & (~false_neg)
            else:
                valid = None
                col_ok = ~false_neg
            denom_ok = col_ok | eye_l
            num_true_neg = col_ok.masked_fill(eye_l, False).sum(dim=-1)  # [K, L]
            has_contrast = num_true_neg >= 4

            bnd_bonus = None
            if use_pi and float(boundary_gamma) > 0.0:
                true_neg_mask = col_ok & (~eye_l)
                raw_bonus = torch.log1p(float(boundary_gamma) * (1.0 - pc).clamp(0.0, 1.0))
                bnd_bonus = torch.where(true_neg_mask, raw_bonus, torch.zeros_like(raw_bonus))

        if bnd_bonus is not None:
            logits = logits + bnd_bonus
        masked_logits = logits.masked_fill(~denom_ok, -1e4)
        nce_tok = -F.log_softmax(masked_logits, dim=-1).diagonal(dim1=-2, dim2=-1)  # [K, L]
        cos_tok = (1.0 - (s * t).sum(dim=-1)) / tau                                  # [K, L]
        per_token = torch.where(has_contrast, nce_tok, cos_tok)
        if valid is None:
            loss = per_token.mean(dim=1)
        else:
            loss = (per_token * valid.to(per_token.dtype)).sum(dim=1) / valid.sum(dim=1).clamp_min(1)
        return _weighted_sample_mean(loss.to(dtype=student_feat.dtype), sample_weight)

    s = student_feat.flatten(2).transpose(1, 2).contiguous()  # [K, L, C]
    t = teacher_feat.flatten(2).transpose(1, 2).contiguous()  # [K, L, C]
    logits = torch.bmm(s, t.transpose(1, 2)) / tau            # [K, L, L]
    labels = torch.arange(l, device=logits.device, dtype=torch.long).unsqueeze(0).expand(k, -1)
    if token_valid is None:
        loss = F.cross_entropy(logits.view(k * l, l), labels.reshape(-1), reduction="none")
        loss = loss.view(k, l).mean(dim=1)
    else:
        valid = token_valid.to(device=logits.device, dtype=torch.bool).reshape(k, l)
        if not bool(valid.any(dim=1).all().item()):
            raise ValueError("Every masked CISC sample must retain at least one valid token.")
        logits = logits.masked_fill(~valid[:, None, :], -1e4)
        per_token = F.cross_entropy(
            logits.view(k * l, l), labels.reshape(-1), reduction="none"
        ).view(k, l)
        loss = (per_token * valid.to(per_token.dtype)).sum(dim=1) / valid.sum(dim=1)
    return _weighted_sample_mean(loss, sample_weight)


class SquareContextResolutionLoss:
    """
    Auxiliary losses for square-grid context distillation:
    1) Resolution branch: align each teacher patch dense map with the corresponding
       ROI feature map extracted from student global dense features.
    2) Context branch: teacher pure patch dense features supervise student
       pasted-context views on the core ROI with dense-to-dense alignment.
    """

    def __call__(
        self,
        student,
        teacher,
        args,
        images,
        rois_list,
        student_global_dense,
        teacher_crops,
        teacher_crop_features,
        teacher_dense_patches,
        teacher_dense_extra,
        context_views,
        context_core_boxes,
        context_box_indices,
        context_valid,
        valid_indices_list,
        crop_token_valid=None,
        teacher_res_crops=None,
        teacher_res_dense_patches=None,
        sgsr_purified_dense=None,
        sgsr_bridge_alpha: float = 0.0,
        sgsr_bg_mass_map=None,
        sgsr_bg_gated: bool = False,
        sgsr_part_map=None,
        sgsr_freq_preserve: bool = True,
        sgsr_vl_target_map=None,
        sgsr_vl_text_bank=None,
        sgsr_vl_slot_valid=None,
        sgsr_vl_hub_shift=None,
        sgsr_vl_num_pos: int = 0,
        sgsr_vl_margin: bool = False,
        sgsr_vl_weighted_centered: bool = False,
        sgsr_vl_neg_margin_weight: float = 0.50,
        sgsr_vl_conf_tau: float = 0.60,
        sgsr_vl_margin_conf_tau: float = 0.70,
        sgsr_vl_margin_cap: float = 0.020,
        sgsr_vl_label_smooth: float = 0.10,
        export_grad_probe: bool = False,
    ):
        losses = {}
        res_w = float(getattr(args, "loss_resolution_weight", 0.0))
        ctx_w = float(getattr(args, "loss_context_paste_weight", 0.0))
        if res_w <= 0.0 and ctx_w <= 0.0:
            return losses

        dense_mode = getattr(args, "mode", "qq_vfm_distill")
        dense_align_loss = getattr(args, "dense_align_loss", "cos")
        dense_nce_temperature = float(getattr(args, "dense_nce_temperature", 1.0))
        dense_align_hybrid_alpha = float(getattr(args, "dense_align_hybrid_alpha", 0.5))
        ctx_dense_align_loss = str(getattr(args, "ctx_dense_align_loss", "")).strip().lower()
        if not ctx_dense_align_loss:
            ctx_dense_align_loss = dense_align_loss
        ctx_nce_temperature = float(getattr(args, "ctx_nce_temperature", 1.0))
        ctx_scd_weight = float(getattr(args, "ctx_scd_weight", 0.0))
        ctx_scd_temperature = float(getattr(args, "ctx_scd_temperature", 0.07))
        ctx_view_agg_alpha = float(getattr(args, "ctx_view_agg_alpha", 0.0))
        ctx_view_agg_alpha = float(max(0.0, min(1.0, ctx_view_agg_alpha)))
        ctx_view_scale_weight_power = float(getattr(args, "ctx_view_scale_weight_power", 1.0))
        cisc_fn_mask_tau = float(getattr(args, "cisc_fn_mask_tau", 0.0))
        cisc_pi_guide_mode = str(getattr(args, "cisc_pi_guide_mode", "none")).strip().lower()
        cisc_pi_tau = float(getattr(args, "cisc_pi_tau", 0.68))
        cisc_boundary_gamma = float(getattr(args, "cisc_boundary_gamma", 0.0))
        cisc_scd_carve_beta = float(getattr(args, "cisc_scd_carve_beta", 0.0))
        cisc_rel_preserve_weight = float(getattr(args, "cisc_rel_preserve_weight", 0.0))
        cisc_vl_weight = float(getattr(args, "cisc_vl_weight", 0.0))
        cisc_vl_temp = float(getattr(args, "cisc_vl_temp", 0.05))
        eff_vl_wc = bool(getattr(args, "sgsr_vl_weighted_centered", sgsr_vl_weighted_centered))
        eff_vl_margin = bool(getattr(args, "sgsr_vl_margin", sgsr_vl_margin)) or eff_vl_wc
        eff_vl_neg_margin_w = float(getattr(args, "sgsr_vl_neg_margin_weight", sgsr_vl_neg_margin_weight))
        eff_vl_conf_tau = float(getattr(args, "sgsr_vl_conf_tau", sgsr_vl_conf_tau))
        eff_vl_margin_conf_tau = float(getattr(args, "sgsr_vl_margin_conf_tau", sgsr_vl_margin_conf_tau))
        eff_vl_margin_cap = float(getattr(args, "sgsr_vl_margin_cap", sgsr_vl_margin_cap))
        eff_vl_label_smooth = float(getattr(args, "sgsr_vl_label_smooth", sgsr_vl_label_smooth))
        freq_preserve = bool(getattr(args, "cisc_sgsr_freq_preserve", sgsr_freq_preserve))

        if res_w > 0.0:
            res_crops = teacher_crops if teacher_res_crops is None else teacher_res_crops
            res_dense = teacher_dense_patches if teacher_res_dense_patches is None else teacher_res_dense_patches
            loss_res = self._resolution_loss(
                student,
                teacher,
                images,
                rois_list,
                student_global_dense,
                res_crops,
                res_dense,
                dense_mode,
                dense_align_loss,
                dense_nce_temperature,
                dense_align_hybrid_alpha,
                sgsr_purified_dense=sgsr_purified_dense,
                sgsr_bridge_alpha=float(sgsr_bridge_alpha) if freq_preserve else 0.0,
                sgsr_bg_mass_map=sgsr_bg_mass_map,
                sgsr_bg_gated=bool(sgsr_bg_gated),
                sgsr_freq_preserve=freq_preserve,
                fn_mask_tau=cisc_fn_mask_tau,
                sgsr_part_map=sgsr_part_map,
                pi_guide_mode=cisc_pi_guide_mode,
                pi_tau=cisc_pi_tau,
                boundary_gamma=cisc_boundary_gamma,
            )
            losses["loss_resolution"] = loss_res * res_w

        if ctx_w > 0.0:
            (
                loss_ctx_dense,
                loss_ctx_scd,
                loss_ctx_dense_view,
                loss_ctx_dense_agg,
                loss_ctx_rel,
                loss_ctx_vl,
                probe_ctx_dense,
            ) = self._context_paste_loss(
                student,
                teacher,
                teacher_crops,
                teacher_dense_patches,
                teacher_dense_extra,
                context_views,
                context_core_boxes,
                context_box_indices,
                context_valid,
                valid_indices_list,
                dense_mode,
                ctx_dense_align_loss,
                dense_align_hybrid_alpha,
                ctx_nce_temperature,
                ctx_scd_weight,
                ctx_scd_temperature,
                ctx_view_agg_alpha,
                ctx_view_scale_weight_power,
                crop_token_valid,
                rois_list=rois_list,
                sgsr_purified_dense=sgsr_purified_dense,
                sgsr_bridge_alpha=float(sgsr_bridge_alpha),
                sgsr_bg_mass_map=sgsr_bg_mass_map,
                sgsr_bg_gated=bool(sgsr_bg_gated),
                sgsr_freq_preserve=freq_preserve,
                fn_mask_tau=cisc_fn_mask_tau,
                sgsr_part_map=sgsr_part_map,
                pi_guide_mode=cisc_pi_guide_mode,
                pi_tau=cisc_pi_tau,
                boundary_gamma=cisc_boundary_gamma,
                scd_carve_beta=cisc_scd_carve_beta,
                rel_preserve_weight=cisc_rel_preserve_weight,
                sgsr_vl_target_map=sgsr_vl_target_map,
                sgsr_vl_text_bank=sgsr_vl_text_bank,
                sgsr_vl_slot_valid=sgsr_vl_slot_valid,
                sgsr_vl_hub_shift=sgsr_vl_hub_shift,
                cisc_vl_weight=cisc_vl_weight,
                cisc_vl_temp=cisc_vl_temp,
                sgsr_vl_num_pos=int(sgsr_vl_num_pos),
                sgsr_vl_margin=eff_vl_margin,
                sgsr_vl_weighted_centered=eff_vl_wc,
                sgsr_vl_neg_margin_weight=eff_vl_neg_margin_w,
                sgsr_vl_conf_tau=eff_vl_conf_tau,
                sgsr_vl_margin_conf_tau=eff_vl_margin_conf_tau,
                sgsr_vl_margin_cap=eff_vl_margin_cap,
                sgsr_vl_label_smooth=eff_vl_label_smooth,
            )
            cisc_vl_weighted = cisc_vl_weight * loss_ctx_vl * ctx_w
            losses["loss_context_paste"] = (
                loss_ctx_dense
                + ctx_scd_weight * loss_ctx_scd
                + cisc_rel_preserve_weight * loss_ctx_rel
                + cisc_vl_weight * loss_ctx_vl
            ) * ctx_w
            losses["loss_context_paste_dense_view"] = (loss_ctx_dense_view * ctx_w).detach()
            losses["loss_context_paste_dense_agg"] = (loss_ctx_dense_agg * ctx_w).detach()
            losses["loss_context_paste_scd"] = (loss_ctx_scd * ctx_scd_weight * ctx_w).detach()
            if cisc_rel_preserve_weight > 0.0:
                losses["diag_cisc_rel"] = (loss_ctx_rel * cisc_rel_preserve_weight * ctx_w).detach()
            if cisc_vl_weight > 0.0:
                losses["diag_cisc_vl"] = cisc_vl_weighted.detach()
            if bool(export_grad_probe):
                losses["_probe_student_ctx_dense"] = probe_ctx_dense
                losses["_probe_cisc_vl_optim"] = cisc_vl_weighted
        return losses

    @staticmethod
    def _extract_roi_tensor_map(spatial_map, rois_list, target_hw):
        if spatial_map is None or rois_list is None:
            return None
        gh, gw = int(spatial_map.shape[-2]), int(spatial_map.shape[-1])
        roi_boxes = []
        for b_idx, boxes in enumerate(rois_list):
            if boxes.numel() == 0:
                continue
            n_b = boxes.shape[0]
            r_b = boxes.new_zeros((n_b, 5), dtype=torch.float32)
            r_b[:, 0] = float(b_idx)
            r_b[:, 1] = boxes[:, 0].float() * gw
            r_b[:, 2] = boxes[:, 1].float() * gh
            r_b[:, 3] = boxes[:, 2].float() * gw
            r_b[:, 4] = boxes[:, 3].float() * gh
            roi_boxes.append(r_b)
        if not roi_boxes:
            return None
        roi_boxes_cat = torch.cat(roi_boxes, dim=0).to(device=spatial_map.device, dtype=torch.float32)
        th, tw = int(target_hw[0]), int(target_hw[1])
        return roi_align(
            spatial_map.detach().float(),
            roi_boxes_cat,
            output_size=(th, tw),
            spatial_scale=1.0,
            sampling_ratio=-1,
            aligned=True,
        )

    @classmethod
    def _extract_roi_part_compat(cls, sgsr_part_map, rois_list, target_hw):
        part_rois = cls._extract_roi_tensor_map(sgsr_part_map, rois_list, target_hw)
        if part_rois is None:
            return None
        p_flat = part_rois.flatten(2).transpose(1, 2)  # [N_rois, L, K_tot]
        return torch.bmm(p_flat, p_flat.transpose(1, 2)).clamp(0.0, 1.0)

    @classmethod
    def _apply_sgsr_feature_bridge(
        cls,
        teacher_dense_per_patch: torch.Tensor,
        rois_list,
        sgsr_purified_dense,
        sgsr_bridge_alpha: float,
        sgsr_bg_mass_map=None,
        sgsr_bg_gated: bool = False,
        freq_preserve: bool = True,
    ):
        """Detail-preserving SGSR -> CISC feature bridge preserving local 3x3 high-frequency texture."""
        if (
            sgsr_purified_dense is None
            or float(sgsr_bridge_alpha) <= 0.0
            or rois_list is None
            or teacher_dense_per_patch.shape[0] == 0
        ):
            return teacher_dense_per_patch
        th_p = int(teacher_dense_per_patch.shape[-2])
        tw_p = int(teacher_dense_per_patch.shape[-1])
        sgsr_rois = cls._extract_roi_tensor_map(sgsr_purified_dense, rois_list, (th_p, tw_p))
        if sgsr_rois is None or sgsr_rois.shape[0] != teacher_dense_per_patch.shape[0]:
            return teacher_dense_per_patch
        b_alpha = float(max(0.0, min(0.85, sgsr_bridge_alpha)))
        t_norm = F.normalize(teacher_dense_per_patch.float(), dim=1)
        s_norm = F.normalize(sgsr_rois, dim=1)
        if bool(sgsr_bg_gated) and sgsr_bg_mass_map is not None:
            bg_rois = cls._extract_roi_tensor_map(sgsr_bg_mass_map, rois_list, (th_p, tw_p))
            tok_alpha = b_alpha * bg_rois.clamp(0.0, 1.0) if bg_rois is not None else b_alpha
        else:
            tok_alpha = b_alpha
        if bool(freq_preserve):
            t_low = F.avg_pool2d(t_norm, kernel_size=3, stride=1, padding=1)
            t_high = t_norm - t_low
            mixed = (1.0 - tok_alpha) * t_low + tok_alpha * s_norm + t_high
        else:
            mixed = (1.0 - tok_alpha) * t_norm + tok_alpha * s_norm
        return F.normalize(mixed, dim=1).to(dtype=teacher_dense_per_patch.dtype)

    def _resolution_loss(
        self,
        student,
        teacher,
        images,
        rois_list,
        student_global_dense,
        teacher_crops,
        teacher_dense_patches,
        dense_mode,
        dense_align_loss,
        dense_nce_temperature,
        dense_align_hybrid_alpha,
        sgsr_purified_dense=None,
        sgsr_bridge_alpha: float = 0.0,
        sgsr_bg_mass_map=None,
        sgsr_bg_gated: bool = False,
        sgsr_freq_preserve: bool = True,
        fn_mask_tau: float = 0.0,
        sgsr_part_map=None,
        pi_guide_mode: str = "none",
        pi_tau: float = 0.68,
        boundary_gamma: float = 0.0,
    ):
        if student_global_dense is not None:
            student_dense = student_global_dense
        else:
            student_dense = _unwrap_dense_output(
                student.encode_dense(images, normalize=True, keep_shape=True, mode=dense_mode)
            )
        bs, _, h, w = student_dense.shape

        with torch.no_grad():
            if teacher_crops.shape[0] == 0:
                return student_dense.new_zeros(())
            if teacher_dense_patches is not None:
                teacher_dense_per_patch = teacher_dense_patches
            else:
                teacher_dense_per_patch = _unwrap_dense_output(
                    teacher.encode_dense(teacher_crops, normalize=True, keep_shape=True, mode=dense_mode)
                )
            teacher_dense_per_patch = self._apply_sgsr_feature_bridge(
                teacher_dense_per_patch=teacher_dense_per_patch,
                rois_list=rois_list,
                sgsr_purified_dense=sgsr_purified_dense,
                sgsr_bridge_alpha=float(sgsr_bridge_alpha),
                sgsr_bg_mass_map=sgsr_bg_mass_map,
                sgsr_bg_gated=bool(sgsr_bg_gated),
                freq_preserve=bool(sgsr_freq_preserve),
            )
        if teacher_dense_per_patch.shape[0] == 0:
            return student_dense.new_zeros(())

        target_hw = (int(teacher_dense_per_patch.shape[-2]), int(teacher_dense_per_patch.shape[-1]))
        roi_boxes = []
        for b in range(bs):
            boxes = rois_list[b]
            if boxes.numel() == 0:
                continue
            n = boxes.shape[0]
            rois = boxes.new_zeros((n, 5))
            rois[:, 0] = float(b)
            rois[:, 1] = boxes[:, 0] * w
            rois[:, 2] = boxes[:, 1] * h
            rois[:, 3] = boxes[:, 2] * w
            rois[:, 4] = boxes[:, 3] * h
            roi_boxes.append(rois)
        if not roi_boxes:
            return student_dense.new_zeros(())
        roi_boxes = torch.cat(roi_boxes, dim=0).to(device=student_dense.device, dtype=torch.float32)

        student_roi_dense = roi_align(
            student_dense,
            roi_boxes,
            output_size=target_hw,
            spatial_scale=1.0,
            sampling_ratio=-1,
            aligned=True,
        )
        res_part_compat = None
        if str(pi_guide_mode).lower() != "none" and sgsr_part_map is not None:
            with torch.no_grad():
                cand_pc = self._extract_roi_part_compat(sgsr_part_map, rois_list, target_hw)
                if cand_pc is not None and cand_pc.shape[0] == student_roi_dense.shape[0]:
                    res_part_compat = cand_pc

        return self._context_dense_loss(
            student_feat=student_roi_dense,
            teacher_feat=teacher_dense_per_patch,
            mode=dense_align_loss,
            hybrid_alpha=dense_align_hybrid_alpha,
            nce_temperature=dense_nce_temperature,
            fn_mask_tau=float(fn_mask_tau),
            part_compat=res_part_compat,
            pi_guide_mode=pi_guide_mode,
            pi_tau=float(pi_tau),
            boundary_gamma=float(boundary_gamma),
        )

    def _context_paste_loss(
        self,
        student,
        teacher,
        teacher_crops,
        teacher_dense_patches,
        teacher_dense_extra,
        context_views,
        context_core_boxes,
        context_box_indices,
        context_valid,
        valid_indices_list,
        dense_mode,
        ctx_dense_align_loss,
        dense_align_hybrid_alpha,
        ctx_nce_temperature,
        ctx_scd_weight,
        ctx_scd_temperature,
        ctx_view_agg_alpha,
        ctx_view_scale_weight_power,
        crop_token_valid,
        rois_list=None,
        sgsr_purified_dense=None,
        sgsr_bridge_alpha: float = 0.0,
        sgsr_bg_mass_map=None,
        sgsr_bg_gated: bool = False,
        sgsr_freq_preserve: bool = True,
        fn_mask_tau: float = 0.0,
        sgsr_part_map=None,
        pi_guide_mode: str = "none",
        pi_tau: float = 0.68,
        boundary_gamma: float = 0.0,
        scd_carve_beta: float = 0.0,
        rel_preserve_weight: float = 0.0,
        sgsr_vl_target_map=None,
        sgsr_vl_text_bank=None,
        sgsr_vl_slot_valid=None,
        sgsr_vl_hub_shift=None,
        cisc_vl_weight: float = 0.0,
        cisc_vl_temp: float = 0.05,
        sgsr_vl_num_pos: int = 0,
        sgsr_vl_margin: bool = False,
        sgsr_vl_weighted_centered: bool = False,
        sgsr_vl_neg_margin_weight: float = 0.50,
        sgsr_vl_conf_tau: float = 0.60,
        sgsr_vl_margin_conf_tau: float = 0.70,
        sgsr_vl_margin_cap: float = 0.020,
        sgsr_vl_label_smooth: float = 0.10,
    ):
        # context_views: [B, M, V, 3, H, W]
        if context_views.numel() == 0:
            zero = teacher_crops.new_zeros(())
            return zero, zero, zero, zero, zero, zero, None

        use_extra_scd = ctx_scd_weight > 0.0 and "distill" in str(dense_mode)
        want_ctx_vl = (
            float(cisc_vl_weight) > 0.0
            and sgsr_vl_target_map is not None
            and sgsr_vl_text_bank is not None
            and sgsr_vl_slot_valid is not None
            and sgsr_vl_hub_shift is not None
            and rois_list is not None
        )
        vl_per_image = None
        with torch.no_grad():
            if teacher_crops.shape[0] == 0:
                zero = teacher_crops.new_zeros(())
                return zero, zero, zero, zero, zero, zero, None
            teacher_extra_per_patch = None
            if teacher_dense_extra is not None:
                teacher_extra_per_patch = self._extra_to_spatial_map(teacher_dense_extra, teacher_crops.shape[0])
            if teacher_dense_patches is not None:
                teacher_dense_per_patch = teacher_dense_patches
            else:
                teacher_dense_out = teacher.encode_dense(
                    teacher_crops, normalize=True, keep_shape=True, mode=dense_mode
                )
                teacher_dense_per_patch, teacher_extra = _split_dense_output(teacher_dense_out)
                teacher_extra_per_patch = self._extra_to_spatial_map(teacher_extra, teacher_crops.shape[0])

            # Closed-loop SGSR -> CISC Global-to-Local Detail-Preserving Feature Bridge
            teacher_dense_per_patch = self._apply_sgsr_feature_bridge(
                teacher_dense_per_patch=teacher_dense_per_patch,
                rois_list=rois_list,
                sgsr_purified_dense=sgsr_purified_dense,
                sgsr_bridge_alpha=float(sgsr_bridge_alpha),
                sgsr_bg_mass_map=sgsr_bg_mass_map,
                sgsr_bg_gated=bool(sgsr_bg_gated),
                freq_preserve=bool(sgsr_freq_preserve),
            )
            if want_ctx_vl and teacher_dense_per_patch.shape[0] > 0:
                th_p = int(teacher_dense_per_patch.shape[-2])
                tw_p = int(teacher_dense_per_patch.shape[-1])
                vl_rois = self._extract_roi_tensor_map(sgsr_vl_target_map, rois_list, (th_p, tw_p))
                if vl_rois is not None and vl_rois.shape[0] == teacher_dense_per_patch.shape[0]:
                    vl_per_image = self._split_teacher_features(vl_rois, valid_indices_list)

        teacher_per_image = self._split_teacher_features(teacher_dense_per_patch, valid_indices_list)
        teacher_extra_per_image = self._split_teacher_extra_features(teacher_extra_per_patch, valid_indices_list)
        part_compat_per_image = None
        if (str(pi_guide_mode).lower() != "none" or float(scd_carve_beta) > 0.0) and sgsr_part_map is not None:
            with torch.no_grad():
                th_p0 = int(teacher_dense_per_patch.shape[-2])
                tw_p0 = int(teacher_dense_per_patch.shape[-1])
                raw_pc = self._extract_roi_part_compat(sgsr_part_map, rois_list, (th_p0, tw_p0))
                if raw_pc is not None and raw_pc.shape[0] == teacher_dense_per_patch.shape[0]:
                    part_compat_per_image = self._split_teacher_features(raw_pc, valid_indices_list)

        ctx_images = []
        ctx_boxes = []
        ctx_targets = []
        ctx_group_ids = []
        ctx_token_valid = []
        ctx_part_compat = []
        ctx_vl_targets = []
        ctx_batch_ids = []
        if isinstance(teacher_extra_per_image, tuple):
            ctx_targets_extra = tuple([] for _ in range(len(teacher_extra_per_image)))
        elif teacher_extra_per_image is None:
            ctx_targets_extra = None
        else:
            ctx_targets_extra = []

        bs, max_ctx, num_views = context_views.shape[:3]
        group_id = 0
        for b in range(bs):
            valid_ids = valid_indices_list[b]
            if valid_ids.numel() == 0:
                continue
            # map original template index -> local valid index in teacher_per_image[b]
            id_map = {int(idx.item()): i for i, idx in enumerate(valid_ids)}
            for m in range(max_ctx):
                if context_valid[b, m].item() < 0.5:
                    continue
                box_idx = int(context_box_indices[b, m].item())
                if box_idx < 0 or box_idx not in id_map:
                    continue
                local_idx = id_map[box_idx]
                tgt = teacher_per_image[b][local_idx].detach()
                tgt_pc = (
                    part_compat_per_image[b][local_idx].detach()
                    if part_compat_per_image is not None else None
                )
                tgt_vl = (
                    vl_per_image[b][local_idx].detach()
                    if vl_per_image is not None else None
                )
                tgt_valid = (
                    crop_token_valid[b, box_idx].detach()
                    if crop_token_valid is not None else None
                )
                if isinstance(teacher_extra_per_image, tuple):
                    tgt_extra = tuple(stream_chunks[b][local_idx].detach() for stream_chunks in teacher_extra_per_image)
                elif teacher_extra_per_image is None:
                    tgt_extra = None
                else:
                    tgt_extra = teacher_extra_per_image[b][local_idx].detach()
                for v in range(num_views):
                    ctx_images.append(context_views[b, m, v])
                    ctx_boxes.append(context_core_boxes[b, m, v])
                    ctx_targets.append(tgt)
                    ctx_group_ids.append(group_id)
                    if tgt_pc is not None:
                        ctx_part_compat.append(tgt_pc)
                    if tgt_vl is not None:
                        ctx_vl_targets.append(tgt_vl)
                        ctx_batch_ids.append(b)
                    if tgt_valid is not None:
                        ctx_token_valid.append(tgt_valid)
                    if isinstance(ctx_targets_extra, tuple):
                        for stream_idx, te in enumerate(tgt_extra):
                            ctx_targets_extra[stream_idx].append(te)
                    elif ctx_targets_extra is not None:
                        ctx_targets_extra.append(tgt_extra)
                group_id += 1

        if not ctx_images:
            zero = teacher_crops.new_zeros(())
            return zero, zero, zero, zero, zero, zero, None

        ctx_images = torch.stack(ctx_images, dim=0)
        ctx_boxes = torch.stack(ctx_boxes, dim=0).float()
        ctx_targets = torch.stack(ctx_targets, dim=0)
        ctx_group_ids = torch.tensor(ctx_group_ids, dtype=torch.long, device=ctx_images.device)
        ctx_part_compat = torch.stack(ctx_part_compat, dim=0) if ctx_part_compat else None
        ctx_token_valid = (
            torch.stack(ctx_token_valid, dim=0)
            if ctx_token_valid else None
        )
        if isinstance(ctx_targets_extra, tuple):
            ctx_targets_extra = tuple(torch.stack(v, dim=0) for v in ctx_targets_extra)
        elif ctx_targets_extra is not None:
            ctx_targets_extra = torch.stack(ctx_targets_extra, dim=0)
        target_hw = (int(ctx_targets.shape[-2]), int(ctx_targets.shape[-1]))
        ctx_sample_weights = self._context_view_scale_weights(
            ctx_boxes=ctx_boxes,
            ctx_group_ids=ctx_group_ids,
            power=ctx_view_scale_weight_power,
        )

        student_ctx_out = student.encode_dense(ctx_images, normalize=True, keep_shape=True, mode=dense_mode)
        student_ctx_dense, student_ctx_extra = _split_dense_output(student_ctx_out)
        student_ctx_extra = self._extra_to_spatial_map(student_ctx_extra, ctx_images.shape[0])
        # Multi-scale overlap views can make the student ROI token size differ from
        # the teacher patch token size; extraction resizes the ROI to target_hw.
        roi_feats = self._extract_core_features(
            feature_map=student_ctx_dense,
            ctx_boxes=ctx_boxes,
            target_hw=target_hw,
        )
        loss_dense_view = self._context_dense_loss(
            student_feat=roi_feats,
            teacher_feat=ctx_targets,
            mode=ctx_dense_align_loss,
            hybrid_alpha=dense_align_hybrid_alpha,
            nce_temperature=ctx_nce_temperature,
            sample_weight=ctx_sample_weights,
            token_valid=ctx_token_valid,
            fn_mask_tau=float(fn_mask_tau),
            part_compat=ctx_part_compat,
            pi_guide_mode=pi_guide_mode,
            pi_tau=float(pi_tau),
            boundary_gamma=float(boundary_gamma),
        )
        loss_rel = loss_dense_view.new_zeros(())
        if float(rel_preserve_weight) > 0.0:
            loss_rel = self._orthogonal_relational_loss(
                student_feat=roi_feats,
                teacher_feat=ctx_targets,
                sample_weight=ctx_sample_weights,
                token_valid=ctx_token_valid,
            )
        loss_ctx_vl = loss_dense_view.new_zeros(())
        if want_ctx_vl and ctx_vl_targets:
            with torch.autocast(device_type=roi_feats.device.type, enabled=False):
                vl_tgt_stack = torch.stack(ctx_vl_targets, dim=0)
                batch_idx_t = torch.tensor(ctx_batch_ids, dtype=torch.long, device=roi_feats.device)
                s_u = F.normalize(roi_feats.float(), dim=1)
                t_bank_k = sgsr_vl_text_bank[batch_idx_t].detach().float()  # [K_v, C_vl, C]
                v_mask_k = sgsr_vl_slot_valid[batch_idx_t].detach() > 0.5     # [K_v, C_vl]
                hub_k = sgsr_vl_hub_shift[batch_idx_t].detach().float()[:, :, None, None]
                w_lex_k = vl_tgt_stack[:, 0].float().clamp(0.0, 1.0)          # [K_v, th, tw]
                if ctx_token_valid is not None:
                    tok_ok_hw = ctx_token_valid.to(device=w_lex_k.device) > 0.5
                    w_lex_k = w_lex_k * tok_ok_hw.to(dtype=w_lex_k.dtype)
                else:
                    tok_ok_hw = torch.ones_like(w_lex_k, dtype=torch.bool)
                has_slots_k = v_mask_k.sum(dim=-1) >= 2
                w_lex_k = w_lex_k * has_slots_k[:, None, None].float()
                tau_cvl = max(float(cisc_vl_temp), 0.01)
                slot_m4 = v_mask_k[:, :, None, None]

                num_pos_c = int(sgsr_vl_num_pos)
                if bool(sgsr_vl_margin) and num_pos_c > 0 and vl_tgt_stack.shape[1] == (2 + num_pos_c):
                    # CISC-VL (fp32): zero-mean-drift reparameterization + positive-only partition CE + negative margin
                    r_raw_k = torch.einsum("kchw,kmc->kmhw", s_u, t_bank_k)
                    kv_b, c_vl_tot, th_v, tw_v = r_raw_k.shape
                    tok_ok_flat = tok_ok_hw.reshape(kv_b, 1, th_v * tw_v)
                    tok_f = tok_ok_flat.float()
                    tok_cnt = tok_f.sum(dim=-1, keepdim=True).clamp_min(1.0)
                    r_flat_k = r_raw_k.reshape(kv_b, c_vl_tot, th_v * tw_v)

                    q_pos_raw = vl_tgt_stack[:, 1 : 1 + num_pos_c].float().clamp_min(0.0)
                    half_sigma_k = vl_tgt_stack[:, 1 + num_pos_c].float().clamp_min(0.0)
                    pos_m4 = v_mask_k[:, :num_pos_c, None, None]
                    q_pos_m = q_pos_raw * pos_m4.float()
                    q_sum_m = q_pos_m.sum(dim=1, keepdim=True)
                    has_q = q_sum_m.squeeze(1) > 1e-5
                    q_pos_k = torch.where(
                        pos_m4 & has_q[:, None, :, :],
                        q_pos_m / q_sum_m.clamp_min(1e-6),
                        torch.zeros_like(q_pos_m),
                    )
                    w_lex_k = w_lex_k * has_q.float()

                    margin_gate_k = None
                    if bool(sgsr_vl_weighted_centered):
                        eps_ls_c = float(max(0.0, min(0.4, sgsr_vl_label_smooth)))
                        pos_cnt_k = v_mask_k[:, :num_pos_c].float().sum(dim=1, keepdim=True).clamp_min(1.0)[:, :, None, None]
                        q_unsm_raw = ((q_pos_k - (eps_ls_c / pos_cnt_k)) / max(1.0 - eps_ls_c, 1e-4)).clamp(0.0, 1.0) * pos_m4.float()
                        q_unsm_sum = q_unsm_raw.sum(dim=1, keepdim=True)
                        q_unsm_k = torch.where(
                            pos_m4 & (q_unsm_sum > 1e-5),
                            q_unsm_raw / q_unsm_sum.clamp_min(1e-6),
                            q_pos_k,
                        )
                        q_peak_k = q_unsm_k.masked_fill(~pos_m4, 0.0).amax(dim=1)  # [K_v, th, tw]
                        multi_pos_k = (pos_cnt_k.squeeze(1).squeeze(-1).squeeze(-1) >= 1.5)[:, None, None]
                        conf_ok_k = torch.where(
                            multi_pos_k,
                            (q_peak_k >= float(sgsr_vl_conf_tau)).float(),
                            (w_lex_k > 0.25).float(),
                        )
                        w_lex_k = w_lex_k * conf_ok_k
                        margin_gate_k = torch.where(
                            multi_pos_k,
                            (q_peak_k >= float(sgsr_vl_margin_conf_tau)).float(),
                            (w_lex_k > 0.45).float(),
                        )
                        half_sigma_k = half_sigma_k.clamp_max(float(sgsr_vl_margin_cap))

                        w_flat_k = torch.where(
                            tok_ok_flat,
                            w_lex_k.reshape(kv_b, 1, th_v * tw_v).clamp_min(0.0),
                            torch.zeros_like(tok_f),
                        )
                        w_flat_sum = w_flat_k.sum(dim=-1, keepdim=True)
                        r_bar_unif_k = (r_flat_k * tok_f).sum(dim=-1, keepdim=True) / tok_cnt
                        r_bar_w_k = (r_flat_k * w_flat_k).sum(dim=-1, keepdim=True) / w_flat_sum.clamp_min(1e-6)
                        r_bar_k = torch.where(w_flat_sum > 1e-6, r_bar_w_k, r_bar_unif_k)
                    else:
                        r_bar_k = (r_flat_k * tok_f).sum(dim=-1, keepdim=True) / tok_cnt

                    r_tilde_flat = torch.where(
                        tok_ok_flat, r_flat_k - r_bar_k + r_bar_k.detach(), torch.zeros_like(r_flat_k)
                    )
                    r_tilde_k = r_tilde_flat.view(kv_b, c_vl_tot, th_v, tw_v) - hub_k

                    stu_l = (r_tilde_k / tau_cvl).masked_fill(~slot_m4, -1e4)
                    log_p_k = F.log_softmax(stu_l, dim=1)
                    ce_map = -(q_pos_k * log_p_k[:, :num_pos_c]).sum(dim=1)

                    if c_vl_tot > num_pos_c and float(sgsr_vl_neg_margin_weight) > 0.0:
                        neg_m4 = v_mask_k[:, num_pos_c:, None, None]
                        k_star_k = q_pos_k.masked_fill(~pos_m4, -1.0).argmax(dim=1, keepdim=True)
                        r_kstar_k = r_tilde_k[:, :num_pos_c].gather(1, k_star_k).squeeze(1)
                        r_neg_k = r_tilde_k[:, num_pos_c:]
                        m_arg_k = torch.where(
                            neg_m4,
                            ((r_neg_k - r_kstar_k[:, None] + half_sigma_k[:, None]) / tau_cvl).clamp(-20.0, 20.0),
                            torch.zeros_like(r_neg_k),
                        )
                        sp_k = F.softplus(m_arg_k) * neg_m4.float()
                        neg_cnt_k = v_mask_k[:, num_pos_c:].float().sum(dim=1)
                        has_neg_k = neg_cnt_k > 0.5
                        margin_map = torch.where(
                            has_neg_k[:, None, None],
                            sp_k.sum(dim=1) / neg_cnt_k[:, None, None].clamp_min(1.0),
                            torch.zeros_like(ce_map),
                        )
                        if margin_gate_k is not None:
                            margin_map = margin_map * margin_gate_k
                        kl_map = ce_map + float(sgsr_vl_neg_margin_weight) * margin_map
                    else:
                        kl_map = ce_map
                else:
                    tgt_r_k = vl_tgt_stack[:, 1:].float()                     # [K_v, C_vl, th, tw]
                    r_stu_k = torch.einsum("kchw,kmc->kmhw", s_u, t_bank_k) - hub_k
                    stu_l = (r_stu_k / tau_cvl).masked_fill(~slot_m4, -1e4)
                    tgt_l = (tgt_r_k / tau_cvl).masked_fill(~slot_m4, -1e4)
                    log_p_k = F.log_softmax(stu_l, dim=1)
                    log_q_k = F.log_softmax(tgt_l, dim=1)
                    q_k = log_q_k.exp() * slot_m4.float()
                    kl_map = (q_k * (log_q_k - log_p_k)).sum(dim=1)            # [K_v, th, tw]

                w_sum_k = w_lex_k.sum(dim=(1, 2))
                view_has_lex = w_sum_k > 1e-4
                per_view_kl = torch.where(
                    view_has_lex,
                    (kl_map * w_lex_k).sum(dim=(1, 2)) / w_sum_k.clamp_min(1e-4),
                    torch.zeros_like(w_sum_k),
                )
                eff_w = ctx_sample_weights.to(per_view_kl.dtype) * view_has_lex.to(per_view_kl.dtype)
                eff_w_sum = eff_w.sum()
                loss_ctx_vl = torch.where(
                    eff_w_sum > 1e-6,
                    (per_view_kl * eff_w).sum() / eff_w_sum.clamp_min(1e-6),
                    loss_ctx_vl.float(),
                ).to(dtype=roi_feats.dtype)
        loss_dense_agg = loss_dense_view.new_zeros(())
        if ctx_view_agg_alpha > 0.0 and ctx_group_ids.numel() > 0:
            k, c, h, w = roi_feats.shape
            n_groups = int(ctx_group_ids.max().item()) + 1
            student_flat = roi_feats.view(k, -1)
            teacher_flat = ctx_targets.view(k, -1)
            agg_student_flat = student_flat.new_zeros((n_groups, student_flat.shape[1]))
            agg_teacher_flat = teacher_flat.new_zeros((n_groups, teacher_flat.shape[1]))
            agg_weights = ctx_sample_weights.to(device=student_flat.device, dtype=student_flat.dtype).view(-1, 1)
            agg_student_flat.index_add_(0, ctx_group_ids, student_flat * agg_weights)
            agg_teacher_flat.index_add_(0, ctx_group_ids, teacher_flat * agg_weights)
            counts = student_flat.new_zeros((n_groups, 1))
            counts.index_add_(0, ctx_group_ids, agg_weights)
            agg_student = (agg_student_flat / counts.clamp_min(1e-6)).view(n_groups, c, h, w)
            agg_teacher = (agg_teacher_flat / counts.clamp_min(1e-6)).view(n_groups, c, h, w)
            loss_dense_agg = self._context_dense_loss(
                student_feat=agg_student,
                teacher_feat=agg_teacher,
                mode=ctx_dense_align_loss,
                hybrid_alpha=dense_align_hybrid_alpha,
                nce_temperature=ctx_nce_temperature,
                token_valid=None,
                fn_mask_tau=float(fn_mask_tau),
            )

        loss_dense = (1.0 - ctx_view_agg_alpha) * loss_dense_view + ctx_view_agg_alpha * loss_dense_agg
        if ctx_scd_weight <= 0.0:
            return loss_dense, loss_dense.new_zeros(()), loss_dense_view, loss_dense_agg, loss_rel, loss_ctx_vl, student_ctx_dense

        if student_ctx_extra is not None and ctx_targets_extra is not None:
            loss_scd = self._scd_loss_with_extra(
                student_extra=student_ctx_extra,
                teacher_extra=ctx_targets_extra,
                ctx_boxes=ctx_boxes,
                temperature=ctx_scd_temperature,
                sample_weight=ctx_sample_weights,
                token_valid=ctx_token_valid,
                part_compat=ctx_part_compat,
                carve_beta=float(scd_carve_beta),
            )
        else:
            loss_scd = self._scd_loss(
                student_feat=roi_feats,
                teacher_feat=ctx_targets,
                temperature=ctx_scd_temperature,
                sample_weight=ctx_sample_weights,
                token_valid=ctx_token_valid,
                part_compat=ctx_part_compat,
                carve_beta=float(scd_carve_beta),
            )
        return loss_dense, loss_scd, loss_dense_view, loss_dense_agg, loss_rel, loss_ctx_vl, student_ctx_dense

    @staticmethod
    def _orthogonal_relational_loss(
        student_feat: torch.Tensor,
        teacher_feat: torch.Tensor,
        sample_weight: torch.Tensor = None,
        token_valid: torch.Tensor = None,
    ):
        if student_feat.numel() == 0:
            return student_feat.new_zeros(())
        s = F.normalize(student_feat.float().flatten(2).transpose(1, 2), dim=-1)  # [K, L, C]
        t = F.normalize(teacher_feat.detach().float().flatten(2).transpose(1, 2), dim=-1)
        k, l, _ = s.shape
        if token_valid is not None:
            vm = token_valid.to(device=s.device, dtype=torch.float32).reshape(k, l, 1)
            vsum = vm.sum(dim=1, keepdim=True).clamp_min(1.0)
            s_bar = F.normalize((s * vm).sum(dim=1, keepdim=True) / vsum, dim=-1)
            t_bar = F.normalize((t * vm).sum(dim=1, keepdim=True) / vsum, dim=-1)
        else:
            vm = torch.ones((k, l, 1), device=s.device, dtype=torch.float32)
            s_bar = F.normalize(s.mean(dim=1, keepdim=True), dim=-1)
            t_bar = F.normalize(t.mean(dim=1, keepdim=True), dim=-1)

        s_res = s - (s * s_bar).sum(dim=-1, keepdim=True) * s_bar
        t_res = t - (t * t_bar).sum(dim=-1, keepdim=True) * t_bar
        t_norm = t_res.norm(p=2, dim=-1)
        salient = (t_norm > 0.12) & (vm.squeeze(-1) > 0.5)
        s_res_u = F.normalize(s_res, dim=-1, eps=1e-6)
        t_res_u = F.normalize(t_res, dim=-1, eps=1e-6)
        cos_err = (1.0 - (s_res_u * t_res_u).sum(dim=-1)) * salient.float()
        per_sample = cos_err.sum(dim=-1) / salient.float().sum(dim=-1).clamp_min(1.0)
        return _weighted_sample_mean(per_sample.to(dtype=student_feat.dtype), sample_weight)

    @staticmethod
    def _scd_loss(
        student_feat: torch.Tensor,
        teacher_feat: torch.Tensor,
        temperature: float,
        sample_weight: torch.Tensor = None,
        token_valid: torch.Tensor = None,
        part_compat: torch.Tensor = None,
        carve_beta: float = 0.0,
    ):
        # student_feat / teacher_feat: [K, C, H, W]
        # Match DeCLIP context branch style: affinity matrix L2 difference.
        # Temperature is kept in signature for backward CLI compatibility.
        _ = temperature
        s = F.normalize(student_feat.flatten(2), dim=1)  # [K, C, L]
        t = F.normalize(teacher_feat.flatten(2), dim=1)  # [K, C, L]
        s_aff = torch.bmm(s.transpose(1, 2), s)  # [K, L, L]
        t_aff = torch.bmm(t.transpose(1, 2), t)  # [K, L, L]
        if part_compat is not None and float(carve_beta) > 0.0 and part_compat.shape == t_aff.shape:
            cb = float(max(0.0, min(0.8, carve_beta)))
            l_tok = t_aff.shape[-1]
            eye_l = torch.eye(l_tok, dtype=torch.bool, device=t_aff.device)[None, :, :]
            pc = part_compat.to(device=t_aff.device, dtype=t_aff.dtype)
            pos_off = (t_aff > 0.0) & (~eye_l)
            t_aff = torch.where(pos_off, t_aff * ((1.0 - cb) + cb * pc), t_aff)
        difference = t_aff - s_aff
        if token_valid is None:
            loss = difference.norm(p=2, dim=-1).mean(dim=1)
        else:
            valid = token_valid.to(device=difference.device, dtype=torch.bool).flatten(1)
            if not bool(valid.any(dim=1).all().item()):
                raise ValueError("Every masked SCD sample must retain at least one valid token.")
            difference = difference * valid[:, None, :].to(difference.dtype)
            row_loss = difference.norm(p=2, dim=-1)
            loss = (row_loss * valid.to(row_loss.dtype)).sum(dim=1) / valid.sum(dim=1)
        return _weighted_sample_mean(loss, sample_weight)

    def _scd_loss_with_extra(
        self,
        student_extra,
        teacher_extra,
        ctx_boxes: torch.Tensor,
        temperature: float,
        sample_weight: torch.Tensor = None,
        token_valid: torch.Tensor = None,
        part_compat: torch.Tensor = None,
        carve_beta: float = 0.0,
    ):
        if isinstance(student_extra, (tuple, list)) and isinstance(teacher_extra, (tuple, list)):
            stream_losses = []
            for s_map, t_map in zip(student_extra, teacher_extra):
                target_hw = (int(t_map.shape[-2]), int(t_map.shape[-1]))
                s_roi = self._extract_core_features(
                    feature_map=s_map,
                    ctx_boxes=ctx_boxes,
                    target_hw=target_hw,
                )
                stream_losses.append(self._scd_loss(
                    s_roi, t_map, temperature, sample_weight, token_valid,
                    part_compat=part_compat, carve_beta=carve_beta,
                ))
            return torch.stack(stream_losses).mean()

        if not (isinstance(student_extra, torch.Tensor) and isinstance(teacher_extra, torch.Tensor)):
            # Fallback for malformed extra features.
            return ctx_boxes.new_zeros(())

        target_hw = (int(teacher_extra.shape[-2]), int(teacher_extra.shape[-1]))
        s_roi = self._extract_core_features(
            feature_map=student_extra,
            ctx_boxes=ctx_boxes,
            target_hw=target_hw,
        )
        return self._scd_loss(
            s_roi, teacher_extra, temperature, sample_weight, token_valid,
            part_compat=part_compat, carve_beta=carve_beta,
        )

    @staticmethod
    def _context_dense_loss(
        student_feat,
        teacher_feat,
        mode: str,
        hybrid_alpha: float,
        nce_temperature: float,
        sample_weight: torch.Tensor = None,
        token_valid: torch.Tensor = None,
        fn_mask_tau: float = 0.0,
        part_compat: torch.Tensor = None,
        pi_guide_mode: str = "none",
        pi_tau: float = 0.68,
        boundary_gamma: float = 0.0,
    ):
        mode = str(mode).lower()
        if mode == "nce":
            return _token_infonce_loss(
                student_feat,
                teacher_feat,
                nce_temperature,
                sample_weight,
                token_valid,
                fn_mask_tau=float(fn_mask_tau),
                part_compat=part_compat,
                pi_guide_mode=pi_guide_mode,
                pi_tau=float(pi_tau),
                boundary_gamma=float(boundary_gamma),
            )
        loss_map = _dense_alignment_map(student_feat, teacher_feat, mode, hybrid_alpha)
        if token_valid is None:
            loss = loss_map.mean(dim=(1, 2))
        else:
            valid = token_valid.to(device=loss_map.device, dtype=loss_map.dtype)
            if not bool(valid.bool().flatten(1).any(dim=1).all().item()):
                raise ValueError(
                    "Every masked dense CISC sample must retain at least one valid token."
                )
            loss = (loss_map * valid).sum(dim=(1, 2)) / valid.sum(dim=(1, 2))
        return _weighted_sample_mean(loss, sample_weight)

    @staticmethod
    def _context_view_scale_weights(ctx_boxes: torch.Tensor, ctx_group_ids: torch.Tensor, power: float):
        if ctx_boxes.numel() == 0:
            return ctx_boxes.new_zeros((0,))
        if power <= 0.0 or ctx_group_ids.numel() == 0:
            return ctx_boxes.new_ones((ctx_boxes.shape[0],))

        widths = (ctx_boxes[:, 2] - ctx_boxes[:, 0]).clamp_min(1e-6)
        heights = (ctx_boxes[:, 3] - ctx_boxes[:, 1]).clamp_min(1e-6)
        sides = torch.sqrt(widths * heights)
        n_groups = int(ctx_group_ids.max().item()) + 1
        group_max = sides.new_zeros((n_groups,))
        for gid in range(n_groups):
            group_sides = sides[ctx_group_ids == gid]
            if group_sides.numel() > 0:
                group_max[gid] = group_sides.max()
        rel = sides / group_max[ctx_group_ids].clamp_min(1e-6)
        return rel.clamp(0.0, 1.0).pow(float(power))

    @staticmethod
    def _extract_core_features(feature_map: torch.Tensor, ctx_boxes: torch.Tensor, target_hw):
        # Prefer exact integer-token slicing (no interpolation). Fallback to ROIAlign when needed.
        k, _, h, w = feature_map.shape
        th, tw = int(target_hw[0]), int(target_hw[1])
        if k == 0:
            return feature_map.new_zeros((0, feature_map.shape[1], th, tw))

        token_native = bool(ctx_boxes.numel() > 0 and ctx_boxes.max().item() > 1.0)
        if token_native:
            x0 = torch.round(ctx_boxes[:, 0]).long()
            y0 = torch.round(ctx_boxes[:, 1]).long()
            x1 = torch.round(ctx_boxes[:, 2]).long()
            y1 = torch.round(ctx_boxes[:, 3]).long()
        else:
            x0 = torch.round(ctx_boxes[:, 0] * w).long()
            y0 = torch.round(ctx_boxes[:, 1] * h).long()
            x1 = torch.round(ctx_boxes[:, 2] * w).long()
            y1 = torch.round(ctx_boxes[:, 3] * h).long()

        x0 = torch.clamp(x0, 0, max(w - 1, 0))
        y0 = torch.clamp(y0, 0, max(h - 1, 0))
        x1 = torch.clamp(x1, 1, max(w, 1))
        y1 = torch.clamp(y1, 1, max(h, 1))
        x1 = torch.maximum(x1, x0 + 1)
        y1 = torch.maximum(y1, y0 + 1)

        can_slice = bool(torch.all((x1 - x0) == tw) and torch.all((y1 - y0) == th))
        if can_slice:
            # Vectorized integer slicing over all ROIs to avoid per-sample Python loops
            # and CPU sync from .item() calls.
            device = feature_map.device
            yy = y0[:, None, None] + torch.arange(th, device=device)[None, :, None]
            xx = x0[:, None, None] + torch.arange(tw, device=device)[None, None, :]
            bb = torch.arange(k, device=device)[:, None, None]
            feat_hwc = feature_map.permute(0, 2, 3, 1)  # [K, H, W, C]
            crops = feat_hwc[bb, yy, xx]  # [K, th, tw, C]
            return crops.permute(0, 3, 1, 2).contiguous()

        if token_native:
            raise ValueError(
                "Token-native CISC boxes must match the teacher token grid exactly."
            )
        roi_boxes = ctx_boxes.new_zeros((k, 5))
        roi_boxes[:, 0] = torch.arange(k, device=ctx_boxes.device, dtype=ctx_boxes.dtype)
        roi_boxes[:, 1] = ctx_boxes[:, 0] * w
        roi_boxes[:, 2] = ctx_boxes[:, 1] * h
        roi_boxes[:, 3] = ctx_boxes[:, 2] * w
        roi_boxes[:, 4] = ctx_boxes[:, 3] * h
        return roi_align(
            feature_map,
            roi_boxes,
            output_size=(th, tw),
            spatial_scale=1.0,
            sampling_ratio=-1,
            aligned=True,
        )

    @staticmethod
    def _extra_to_spatial_map(extra, batch_size: int):
        def _reshape_one(t: torch.Tensor):
            if t is None or not isinstance(t, torch.Tensor):
                return None
            # Fused content+anchor teacher forwards may decode and slice the
            # head-flattened EVA extra once before entering the loss.  Accept
            # that already-spatial representation without a second reshape.
            if t.ndim == 4:
                return t if int(t.shape[0]) == int(batch_size) else None
            if t.ndim != 3:
                return None
            # EVA distill extra is typically [B*heads, N, d]; collapse heads back into channel dim.
            if t.shape[0] == batch_size:
                tokens = t
            else:
                if batch_size <= 0 or (t.shape[0] % batch_size) != 0:
                    return None
                n = t.shape[1]
                tokens = t.transpose(0, 1).contiguous().view(n, batch_size, -1).transpose(0, 1)

            n_tokens = tokens.shape[1]
            n_sqrt = int(round(float(n_tokens) ** 0.5))
            if n_sqrt * n_sqrt != n_tokens:
                return None
            return tokens.transpose(1, 2).contiguous().view(batch_size, -1, n_sqrt, n_sqrt)

        if isinstance(extra, (tuple, list)):
            maps = tuple(_reshape_one(t) for t in extra)
            if any(m is None for m in maps):
                return None
            return maps
        return _reshape_one(extra)

    @staticmethod
    def _split_teacher_features(teacher_crop_features, valid_indices_list):
        chunks = []
        start = 0
        for valid_ids in valid_indices_list:
            n = int(valid_ids.numel())
            chunks.append(teacher_crop_features[start:start + n])
            start += n
        return chunks

    @classmethod
    def _split_teacher_extra_features(cls, teacher_extra_features, valid_indices_list):
        if teacher_extra_features is None:
            return None
        if isinstance(teacher_extra_features, (tuple, list)):
            return tuple(cls._split_teacher_features(s, valid_indices_list) for s in teacher_extra_features)
        return cls._split_teacher_features(teacher_extra_features, valid_indices_list)

    @staticmethod
    def _aggregate_teacher_dense(teacher_dense_per_patch, rois_list, out_hw, bs, channels):
        h, w = out_hw
        device = teacher_dense_per_patch.device
        agg = torch.zeros(bs, channels, h, w, device=device, dtype=teacher_dense_per_patch.dtype)
        valid_mask = torch.zeros(bs, 1, h, w, device=device, dtype=torch.bool)

        offset = 0
        for b, boxes in enumerate(rois_list):
            n = boxes.shape[0]
            if n == 0:
                continue
            feats = teacher_dense_per_patch[offset:offset + n]
            offset += n

            # Aggregate in teacher-native grid first, then resize once to student grid.
            boxes_f = boxes.float()
            ph, pw = feats.shape[-2], feats.shape[-1]
            widths = (boxes_f[:, 2] - boxes_f[:, 0]).clamp_min(1e-6)
            heights = (boxes_f[:, 3] - boxes_f[:, 1]).clamp_min(1e-6)
            kx = max(1, int(round(float((1.0 / widths.mean()).item()))))
            ky = max(1, int(round(float((1.0 / heights.mean()).item()))))

            native_h = ky * ph
            native_w = kx * pw
            native_agg = torch.zeros(channels, native_h, native_w, device=device, dtype=teacher_dense_per_patch.dtype)
            native_cnt = torch.zeros(1, native_h, native_w, device=device, dtype=teacher_dense_per_patch.dtype)

            for i in range(n):
                x0, y0, x1, y1 = boxes_f[i].tolist()
                ix0 = int(round(x0 * kx))
                iy0 = int(round(y0 * ky))
                ix1 = int(round(x1 * kx))
                iy1 = int(round(y1 * ky))

                ix0 = max(0, min(ix0, kx - 1))
                iy0 = max(0, min(iy0, ky - 1))
                ix1 = max(ix0 + 1, min(ix1, kx))
                iy1 = max(iy0 + 1, min(iy1, ky))

                ny0, ny1 = iy0 * ph, iy1 * ph
                nx0, nx1 = ix0 * pw, ix1 * pw
                region_h, region_w = ny1 - ny0, nx1 - nx0

                patch = feats[i:i + 1]
                if region_h != ph or region_w != pw:
                    patch = F.interpolate(
                        patch,
                        size=(region_h, region_w),
                        mode="bilinear",
                        align_corners=False,
                    )
                native_agg[:, ny0:ny1, nx0:nx1] += patch[0]
                native_cnt[:, ny0:ny1, nx0:nx1] += 1.0

            native_agg = native_agg / native_cnt.clamp_min(1.0)
            native_valid = native_cnt > 0

            agg[b] = F.interpolate(
                native_agg.unsqueeze(0),
                size=(h, w),
                mode="bilinear",
                align_corners=False,
            )[0]
            valid_mask[b] = (
                F.interpolate(
                    native_valid.float().unsqueeze(0),
                    size=(h, w),
                    mode="nearest",
                )[0]
                > 0.5
            )
        return agg, valid_mask
