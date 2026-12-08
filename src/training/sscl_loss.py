"""Unified SSCL (Base Self-Distillation + CISC + Operator-Fused SGSR) training loss."""

from __future__ import annotations

import json
import os
import torch
import torch.nn.functional as F
from open_clip import get_tokenizer
from torchvision.ops import roi_align

from .sgsr_operator import (
    OpenVocabConceptGrounder,
    VisualEMA,
    _masked_spatial_moments,
    _strip_distill_mode,
    build_coco_category_embeddings,
    compute_operator_fused_sgsr_loss,
    compute_warmup_scale,
)
from .square_ctx_losses import SquareContextResolutionLoss
from .video_stcisc import AsyncVideoPairStreamer, compute_stcisc_loss


class SSCLLoss:
    """Modular SSCL training objective combining CISC, SGSR, and optional ST-CISC."""

    def __init__(self):
        self.square_ctx_loss = SquareContextResolutionLoss()
        self._text_embed_cache = {}
        self._open_grounder_cache = {}
        self._heldout_vocab_cache = {}
        self.ema_visual: VisualEMA | None = None
        self._teacher_visual_ref = None
        self._video_streamer: AsyncVideoPairStreamer | None = None

    def maybe_init_ema(self, student_model, args) -> None:
        method_name = str(getattr(args, "training_method", "sscl")).lower()
        anchor_source = str(getattr(args, "sgsr_anchor_source", "ema")).lower()
        if method_name in {"sscl", "sgsr_operator"} and anchor_source in {"ema", "ema_student", "tethered_ema"}:
            if self.ema_visual is None:
                raw_student = student_model.module if hasattr(student_model, "module") else student_model
                decay = float(getattr(args, "sgsr_ema_decay", 0.999))
                tether = float(getattr(args, "sgsr_teacher_tether", 0.0))
                if anchor_source == "tethered_ema" and tether <= 0.0:
                    tether = 0.28
                self.ema_visual = VisualEMA(
                    raw_student.visual,
                    base_decay=decay,
                    teacher_tether=tether,
                ).to(args.device)

    @torch.no_grad()
    def update_ema(self, student_model, args) -> None:
        if self.ema_visual is not None:
            raw_student = student_model.module if hasattr(student_model, "module") else student_model
            self.ema_visual.update(raw_student.visual, teacher_visual=self._teacher_visual_ref)

    def _get_text_embeddings(self, teacher_model, args) -> torch.Tensor:
        coco_json = str(getattr(args, "sgsr_category_json", "") or getattr(args, "train_data", ""))
        prompt = str(getattr(args, "sgsr_prompt_template", "a photo of {}"))
        key = (str(args.model), coco_json, prompt, str(args.device))
        if key not in self._text_embed_cache:
            self._text_embed_cache[key] = build_coco_category_embeddings(
                teacher_model=teacher_model,
                model_name=args.model,
                coco_json_path=coco_json,
                prompt_template=prompt,
                device=torch.device(args.device),
            )
        return self._text_embed_cache[key]

    def _get_open_vocab_grounder(self, teacher_model, args) -> OpenVocabConceptGrounder:
        ssa_en = bool(getattr(args, "sgsr_ssa_enable", False))
        syn_guard_only = bool(getattr(args, "sgsr_syn_neg_guard", False)) and (not ssa_en)
        lex_path = str(getattr(args, "sgsr_open_lexicon_path", "") or "").strip()
        if not lex_path:
            meta_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "metadata"))
            syn_cand = os.path.join(meta_dir, "open_visual_lexicon_syn380.json")
            if (ssa_en or syn_guard_only) and os.path.isfile(syn_cand):
                lex_path = syn_cand
            else:
                lex_path = os.path.join(meta_dir, "basic_open_visual_lexicon.json")
        min_p = float(getattr(args, "sgsr_os_min_prob", 0.07))
        min_r = float(getattr(args, "sgsr_os_min_rayleigh", 0.12))
        hub_b = float(getattr(args, "sgsr_os_hub_beta", 0.50))
        role_bal = bool(getattr(args, "sgsr_os_role_balanced", False))
        comp_mode = bool(getattr(args, "sgsr_os_compositional", False))
        syn_cos = float(getattr(args, "sgsr_syn_min_cos", 0.85))
        syn_mrg = float(getattr(args, "sgsr_syn_min_margin", 0.05))
        syn_max = int(getattr(args, "sgsr_syn_max_variants", 8))
        key = (
            str(args.model),
            lex_path,
            str(args.device),
            min_p,
            min_r,
            hub_b,
            role_bal,
            comp_mode,
            ssa_en,
            syn_guard_only,
            syn_cos,
            syn_mrg,
            syn_max,
        )
        if key not in self._open_grounder_cache:
            self._open_grounder_cache[key] = OpenVocabConceptGrounder(
                teacher_model=teacher_model,
                model_name=args.model,
                lexicon_json_path=lex_path,
                device=torch.device(args.device),
                hub_beta=hub_b,
                min_prob=min_p,
                min_rayleigh=min_r,
                role_balanced=role_bal,
                compositional=comp_mode,
                ssa_enable=ssa_en,
                syn_neg_guard_only=syn_guard_only,
                syn_min_cos=syn_cos,
                syn_min_margin=syn_mrg,
                syn_max_variants=syn_max,
            )
        return self._open_grounder_cache[key]

    def _get_heldout_unseen_embeddings(self, teacher_model, args) -> torch.Tensor | None:
        if teacher_model is None or not hasattr(teacher_model, "encode_text"):
            return None
        ho_path = str(getattr(args, "sgsr_heldout_vocab_path", "") or "").strip()
        if not ho_path:
            ho_path = os.path.abspath(
                os.path.join(os.path.dirname(__file__), "..", "..", "metadata", "heldout_unseen_vocab150.json")
            )
        if not os.path.isfile(ho_path):
            return None
        key = (str(args.model), ho_path, str(args.device))
        if key not in self._heldout_vocab_cache:
            with open(ho_path, "r", encoding="utf-8") as handle:
                payload = json.load(handle)
            items = payload.get("concepts", [])
            if not items:
                self._heldout_vocab_cache[key] = None
                return None
            words = [str(it["name"] if isinstance(it, dict) else it).strip() for it in items]
            templates = payload.get("prompt_templates") or [
                "a photo of {}",
                "a photo of {} in the scene",
                "a close-up photo of {}",
            ]
            tokenizer = get_tokenizer(args.model)
            device = torch.device(args.device)
            with torch.no_grad():
                tpl_stack = []
                for tpl in templates:
                    prompts = [str(tpl).format(w) for w in words]
                    toks = tokenizer(prompts).to(device=device)
                    emb = teacher_model.encode_text(toks, normalize=True).float()
                    tpl_stack.append(F.normalize(emb, dim=-1))
                t_ho = F.normalize(torch.stack(tpl_stack, dim=0).mean(dim=0), dim=-1).detach()
            self._heldout_vocab_cache[key] = t_ho
        return self._heldout_vocab_cache[key]

    @staticmethod
    def _roi_pool_from_dense(dense_feats: torch.Tensor, rois_list) -> torch.Tensor:
        if dense_feats.numel() == 0:
            return dense_feats.new_zeros((0, dense_feats.shape[1]))
        bsz, _, h, w = dense_feats.shape
        roi_boxes = []
        for b in range(bsz):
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
            return dense_feats.new_zeros((0, dense_feats.shape[1]))
        roi_boxes = torch.cat(roi_boxes, dim=0)
        pooled = roi_align(
            dense_feats,
            roi_boxes,
            output_size=(1, 1),
            spatial_scale=1.0,
            sampling_ratio=-1,
            aligned=True,
        )[..., 0, 0]
        return F.normalize(pooled, dim=-1)

    @staticmethod
    def get_teacher_context_similarity(vfm_model, proxy_image: torch.Tensor, args):
        vfm_name = str(getattr(args, "use_vfm", ""))
        if "sam" in vfm_name:
            vfm_feats = vfm_model.image_encoder(proxy_image)
        elif "dinov3" in vfm_name or "dinov2" in vfm_name:
            vfm_feats = vfm_model.get_intermediate_layers(proxy_image, reshape=True)[0]
        elif "dino" in vfm_name:
            feat = vfm_model.get_intermediate_layers(proxy_image)[0]
            nb_im = feat.shape[0]
            patch_size = vfm_model.patch_embed.patch_size
            gh = proxy_image[0].shape[-2] // patch_size
            gw = proxy_image[0].shape[-1] // patch_size
            vfm_feats = feat[:, 1:, :].reshape(nb_im, gh, gw, -1).permute(0, 3, 1, 2)
        else:
            raise NotImplementedError(f"VFM '{vfm_name}' is not implemented.")
        teacher_h, teacher_w = int(vfm_feats.shape[-2]), int(vfm_feats.shape[-1])
        vfm_flat = F.normalize(vfm_feats.float().flatten(-2, -1), dim=1)
        vfm_similarity = torch.einsum("bcm,bcn->bmn", vfm_flat, vfm_flat)
        return vfm_similarity, teacher_h, teacher_w

    @staticmethod
    def get_student_context_similarity(images: torch.Tensor, context, teacher_h: int, teacher_w: int, args):
        bsz = images.shape[0]
        mode = str(getattr(args, "mode", "qq_vfm_distill"))

        def _reshape_attn_tokens(tokens: torch.Tensor) -> torch.Tensor:
            # tokens from eva_vit_model.ss_attn: [B * num_heads, N, C_head] -> [B, M, C_total]
            num_tok = tokens.shape[1]
            merged = tokens.transpose(0, 1).contiguous().view(num_tok, bsz, -1).transpose(0, 1)
            cur_n = merged.shape[1]
            n_sqrt = int(round(cur_n ** 0.5))
            if n_sqrt * n_sqrt == cur_n and (n_sqrt != teacher_h or n_sqrt != teacher_w):
                c_dim = merged.shape[-1]
                spatial = merged.transpose(-2, -1).contiguous().view(bsz, c_dim, n_sqrt, n_sqrt)
                resized = F.interpolate(
                    spatial.float(), size=(teacher_h, teacher_w), mode="bilinear", align_corners=False
                )
                merged = resized.flatten(2).transpose(-2, -1).contiguous()
            return F.normalize(merged.float(), dim=-1).transpose(-2, -1)  # [B, C, M]

        if mode in {"qq_vfm_distill", "kk_vfm_distill", "vv_vfm_distill", "sanity_check"}:
            feat = _reshape_attn_tokens(context)
            return torch.einsum("bcm,bcn->bmn", feat, feat)
        if mode == "csa_vfm_distill":
            q_raw, k_raw = context
            q_feat = _reshape_attn_tokens(q_raw)
            k_feat = _reshape_attn_tokens(k_raw)
            sim_q = torch.einsum("bcm,bcn->bmn", q_feat, q_feat)
            sim_k = torch.einsum("bcm,bcn->bmn", k_feat, k_feat)
            return 0.5 * (sim_q + sim_k)
        if mode == "all_vfm_distill":
            q_raw, k_raw, v_raw = context
            q_feat = _reshape_attn_tokens(q_raw)
            k_feat = _reshape_attn_tokens(k_raw)
            v_feat = _reshape_attn_tokens(v_raw)
            return (
                torch.einsum("bcm,bcn->bmn", q_feat, q_feat)
                + torch.einsum("bcm,bcn->bmn", k_feat, k_feat)
                + torch.einsum("bcm,bcn->bmn", v_feat, v_feat)
            ) / 3.0
        raise NotImplementedError(f"Mode '{mode}' is not implemented.")

    def __call__(self, batch, student, teacher, vfm_model, args):
        losses = {}
        if hasattr(student, "module"):
            student = student.module
        if hasattr(teacher, "module"):
            teacher = teacher.module

        dtype_map = {"bf16": torch.bfloat16, "amp": torch.float16}
        input_dtype = dtype_map.get(getattr(args, "precision", "amp"), torch.float32)

        method_name = str(getattr(args, "training_method", "sscl")).lower()
        content_weight = float(getattr(args, "loss_content_weight", 1.0))
        context_weight = float(getattr(args, "loss_context_weight", 0.1))
        cisc_weight = float(getattr(args, "loss_context_paste_weight", 0.0))
        res_weight = float(getattr(args, "loss_resolution_weight", 0.0))

        # Unpack batch cleanly across 4-tuple (baseline), 7-tuple (SGSR), and 14-tuple (CISC+SGSR)
        context_views = context_core_boxes = context_box_indices = context_valid = None
        image_category_indices = image_category_valid = semantic_token_valid = None
        crop_token_valid = independent_anchor_crops = independent_anchor_token_valid = None

        if len(batch) >= 14:
            (
                images,
                normed_boxes,
                image_crops,
                proxy_image,
                context_views,
                context_core_boxes,
                context_box_indices,
                context_valid,
                image_category_indices,
                image_category_valid,
                semantic_token_valid,
                crop_token_valid,
                independent_anchor_crops,
                independent_anchor_token_valid,
            ) = batch[:14]
        elif len(batch) >= 11:
            (
                images,
                normed_boxes,
                image_crops,
                proxy_image,
                context_views,
                context_core_boxes,
                context_box_indices,
                context_valid,
                image_category_indices,
                image_category_valid,
                semantic_token_valid,
            ) = batch[:11]
            if len(batch) >= 12:
                crop_token_valid = batch[11]
        elif len(batch) == 7:
            (
                images,
                normed_boxes,
                image_crops,
                proxy_image,
                image_category_indices,
                image_category_valid,
                semantic_token_valid,
            ) = batch
        elif len(batch) == 10:
            (
                images,
                normed_boxes,
                image_crops,
                proxy_image,
                context_views,
                context_core_boxes,
                context_box_indices,
                context_valid,
                image_category_indices,
                image_category_valid,
            ) = batch
        elif len(batch) >= 8:
            (
                images,
                normed_boxes,
                image_crops,
                proxy_image,
                context_views,
                context_core_boxes,
                context_box_indices,
                context_valid,
            ) = batch[:8]
        else:
            images, normed_boxes, image_crops, proxy_image = batch[:4]

        images = images.to(device=args.device, dtype=input_dtype, non_blocking=True)
        normed_boxes = normed_boxes.to(device=args.device, dtype=input_dtype, non_blocking=True)
        image_crops = image_crops.to(device=args.device, dtype=input_dtype, non_blocking=True)
        if proxy_image.numel() > 0:
            proxy_image = proxy_image.to(device=args.device, dtype=input_dtype, non_blocking=True)

        cisc_active = context_views is not None and (cisc_weight > 0.0 or res_weight > 0.0)
        if cisc_active:
            context_views = context_views.to(device=args.device, dtype=input_dtype, non_blocking=True)
            context_core_boxes = context_core_boxes.to(device=args.device, dtype=input_dtype, non_blocking=True)
            context_box_indices = context_box_indices.to(device=args.device, non_blocking=True)
            context_valid = context_valid.to(device=args.device, dtype=input_dtype, non_blocking=True)
        if image_category_indices is not None:
            image_category_indices = image_category_indices.to(device=args.device, non_blocking=True).long()
            image_category_valid = image_category_valid.to(device=args.device, dtype=torch.float32, non_blocking=True)
        if semantic_token_valid is not None:
            semantic_token_valid = semantic_token_valid.to(device=args.device, dtype=torch.float32, non_blocking=True)
        if crop_token_valid is not None:
            crop_token_valid = crop_token_valid.to(device=args.device, dtype=torch.float32, non_blocking=True)
        if independent_anchor_crops is not None and cisc_active:
            independent_anchor_crops = independent_anchor_crops.to(
                device=args.device, dtype=input_dtype, non_blocking=True
            )
            independent_anchor_token_valid = independent_anchor_token_valid.to(
                device=args.device, dtype=torch.float32, non_blocking=True
            )

        rois_list = []
        crops_list = []
        valid_indices_list = []
        for bboxes_per_image, crops_per_image in zip(normed_boxes, image_crops):
            valid = bboxes_per_image[:, -1] > 0.5
            valid_indices_list.append(torch.where(valid)[0])
            rois_list.append(bboxes_per_image[valid, :4])
            crops_list.append(crops_per_image[valid])
        image_crops_cat = torch.cat(crops_list, dim=0)

        cisc_teacher_crops = image_crops_cat
        cisc_token_valid = crop_token_valid
        cisc_valid_indices_list = valid_indices_list
        if independent_anchor_crops is not None and cisc_active:
            bsz, anchor_count = independent_anchor_crops.shape[:2]
            cisc_teacher_crops = independent_anchor_crops.flatten(0, 1)
            cisc_token_valid = independent_anchor_token_valid
            cisc_valid_indices_list = [
                torch.arange(anchor_count, device=context_box_indices.device) for _ in range(bsz)
            ]

        # ------------------------------------------------------------------
        # Single Student Global Forward (preserved before CISC context views!)
        # ------------------------------------------------------------------
        student_dense_out = student.encode_dense(images, normalize=True, keep_shape=True, mode=args.mode)
        if isinstance(student_dense_out, (tuple, list)):
            student_global_dense, context = student_dense_out
        else:
            student_global_dense, context = student_dense_out, None
        student_roi_features = self._roi_pool_from_dense(student_global_dense, rois_list)

        # ------------------------------------------------------------------
        # Frozen Teacher & VFM Forwards
        # ------------------------------------------------------------------
        with torch.no_grad():
            teacher_res_dense_patches = None
            if cisc_active and hasattr(teacher, "encode_image_and_dense"):
                need_extra = (
                    float(getattr(args, "ctx_scd_weight", 0.0)) > 0.0
                    and cisc_weight > 0.0
                    and "distill" in str(getattr(args, "mode", ""))
                )
                if independent_anchor_crops is None:
                    t_out = teacher.encode_image_and_dense(
                        image_crops_cat,
                        normalize_image=True,
                        normalize_dense=True,
                        dense_keep_shape=True,
                        mode=args.mode,
                        return_dense_extra=need_extra,
                    )
                    if need_extra:
                        teacher_crop_features, teacher_dense_patches, teacher_dense_extra = t_out
                    else:
                        teacher_crop_features, teacher_dense_patches = t_out
                        teacher_dense_extra = None
                    teacher_res_dense_patches = teacher_dense_patches
                else:
                    content_n = int(image_crops_cat.shape[0])
                    anchor_n = int(cisc_teacher_crops.shape[0])
                    fused = torch.cat((image_crops_cat, cisc_teacher_crops), dim=0)
                    t_out = teacher.encode_image_and_dense(
                        fused,
                        normalize_image=True,
                        normalize_dense=True,
                        dense_keep_shape=True,
                        mode=args.mode,
                        return_dense_extra=need_extra,
                    )
                    if need_extra:
                        f_pool, f_dense, f_extra = t_out
                    else:
                        f_pool, f_dense = t_out
                        f_extra = None
                    teacher_crop_features = f_pool[:content_n]
                    teacher_res_dense_patches = f_dense[:content_n]
                    teacher_dense_patches = f_dense[content_n : content_n + anchor_n]
                    if f_extra is not None:
                        spatial_extra = self.square_ctx_loss._extra_to_spatial_map(f_extra, int(fused.shape[0]))
                        if isinstance(spatial_extra, (tuple, list)):
                            teacher_dense_extra = tuple(
                                v[content_n : content_n + anchor_n] for v in spatial_extra
                            )
                        else:
                            teacher_dense_extra = spatial_extra[content_n : content_n + anchor_n]
                    else:
                        teacher_dense_extra = None
            else:
                teacher_crop_features = teacher.encode_image(image_crops_cat, normalize=True)
                teacher_dense_patches = None
                teacher_dense_extra = None

            if getattr(args, "use_vfm", ""):
                vfm_affinity, teacher_h, teacher_w = self.get_teacher_context_similarity(
                    vfm_model, proxy_image, args
                )
            else:
                vfm_affinity = teacher_h = teacher_w = None

        # ------------------------------------------------------------------
        # 1. Base Region Self-Distillation Loss (L_sd)
        # ------------------------------------------------------------------
        if content_weight > 0.0:
            loss_content = 1.0 - (student_roi_features.float() * teacher_crop_features.float()).sum(dim=-1).mean()
            losses["loss_content"] = loss_content * content_weight

        # ------------------------------------------------------------------
        # 2. Structural / Semantic Refinement Path (DeCLIP control vs Operator-Fused SGSR)
        #    Evaluated before CISC so closed-loop SG-CISC can reuse purified global targets.
        # ------------------------------------------------------------------
        sgsr_purified_dense = None
        sgsr_bg_mass_map = None
        sgsr_part_map = None
        sgsr_vl_target_map = None
        sgsr_vl_text_bank = None
        sgsr_vl_slot_valid = None
        sgsr_vl_hub_shift = None
        sgsr_vl_num_pos = 0
        sgsr_sem_optim_loss = None
        frozen_teacher_global_dense = None
        eff_bridge_alpha = 0.0
        raw_bridge_alpha = float(getattr(args, "cisc_sgsr_bridge_alpha", 0.0))
        bg_gated_bridge = bool(getattr(args, "cisc_sgsr_bg_gated", False))
        freq_preserve_bridge = bool(getattr(args, "cisc_sgsr_freq_preserve", True))
        cisc_pi_mode = str(getattr(args, "cisc_pi_guide_mode", "none")).strip().lower()
        cisc_scd_carve = float(getattr(args, "cisc_scd_carve_beta", 0.0))
        crop_debias_beta = float(getattr(args, "sgsr_crop_debias_beta", 0.0))
        vl_dense_w = float(getattr(args, "sgsr_vl_weight", 0.0))
        vl_dense_temp = float(getattr(args, "sgsr_vl_temp", 0.05))
        vl_neg_concepts = int(getattr(args, "sgsr_vl_neg_concepts", 32))
        vl_syn_tau = float(getattr(args, "sgsr_vl_syn_tau", 0.35))
        cisc_vl_w = float(getattr(args, "cisc_vl_weight", 0.0))
        fix_stuff_role = bool(getattr(args, "sgsr_fix_stuff_role", False))
        ssa_enable = bool(getattr(args, "sgsr_ssa_enable", False))
        tea_sem_ref = bool(getattr(args, "sgsr_tea_sem_ref", False))
        sar_kappa = float(getattr(args, "sgsr_sar_kappa", 0.0))
        zhuber_fg_bal = bool(getattr(args, "sgsr_zhuber_fg_balanced", False))
        action_bounded = bool(getattr(args, "sgsr_action_bounded", False))
        action_fg_boost = float(getattr(args, "sgsr_action_fg_boost", 3.0))
        action_std_floor = float(getattr(args, "sgsr_action_std_floor", 0.030))
        action_huber_delta = float(getattr(args, "sgsr_action_huber_delta", 1.0))
        vl_wc_enable = bool(getattr(args, "sgsr_vl_weighted_centered", False))
        vl_margin_enable = bool(getattr(args, "sgsr_vl_margin", False)) or vl_wc_enable
        vl_neg_margin_w = float(getattr(args, "sgsr_vl_neg_margin_weight", 0.50))
        vl_label_smooth = float(getattr(args, "sgsr_vl_label_smooth", 0.10))
        vl_conf_tau = float(getattr(args, "sgsr_vl_conf_tau", 0.60))
        vl_margin_conf_tau = float(getattr(args, "sgsr_vl_margin_conf_tau", 0.70))
        vl_margin_cap = float(getattr(args, "sgsr_vl_margin_cap", 0.020))
        vl_semihard_start = int(getattr(args, "sgsr_vl_semihard_start", 8))
        do_grad_diag = bool(getattr(args, "sgsr_diag_grad_share", False)) and bool(getattr(args, "is_log_step", False))

        if getattr(args, "use_vfm", "") and vfm_affinity is not None:
            student_affinity = self.get_student_context_similarity(
                images, context, teacher_h, teacher_w, args
            )

            if method_name == "declip":
                if context_weight > 0.0:
                    raw_ctx = (vfm_affinity.float() - student_affinity.float()).norm(p=2, dim=-1).mean()
                    losses["loss_context"] = raw_ctx * context_weight
            elif method_name in {"sscl", "sgsr_operator"}:
                if hasattr(teacher, "visual"):
                    self._teacher_visual_ref = teacher.visual
                self.maybe_init_ema(student, args)
                progress = float(getattr(args, "current_train_progress", 0.0))
                w_scale = compute_warmup_scale(
                    progress_epochs=progress,
                    start_epoch=float(getattr(args, "sgsr_start_epoch", 0.25)),
                    ramp_epochs=float(getattr(args, "sgsr_ramp_epochs", 0.75)),
                )

                anchor_source = str(getattr(args, "sgsr_anchor_source", "ema")).lower()
                infer_dense_mode = (
                    _strip_distill_mode(getattr(args, "mode", "qq"))
                    if (fix_stuff_role or ssa_enable or tea_sem_ref)
                    else "qq"
                )
                reference_dense = None
                semantic_ref_dense = None
                use_tea_sem = ssa_enable or tea_sem_ref
                with torch.no_grad():
                    if anchor_source in {"ema", "tethered_ema"} and self.ema_visual is not None:
                        reference_dense = self.ema_visual.encode_dense(images, mode=args.mode)
                    elif anchor_source == "ema_student" and self.ema_visual is not None:
                        ema_dense = self.ema_visual.encode_dense(images, mode=args.mode)
                        reference_dense = F.normalize(
                            0.5 * ema_dense.float() + 0.5 * student_global_dense.detach().float(), dim=1
                        )
                    elif anchor_source == "teacher":
                        t_dense = teacher.encode_dense(
                            images, normalize=True, keep_shape=True, mode=infer_dense_mode
                        )
                        reference_dense = t_dense[0] if isinstance(t_dense, (tuple, list)) else t_dense
                        frozen_teacher_global_dense = reference_dense
                    else:
                        # "student": detached current student dense features
                        reference_dense = student_global_dense.detach()

                    if use_tea_sem and frozen_teacher_global_dense is None and hasattr(teacher, "encode_dense"):
                        t_dense_ssa = teacher.encode_dense(
                            images, normalize=True, keep_shape=True, mode=infer_dense_mode
                        )
                        frozen_teacher_global_dense = (
                            t_dense_ssa[0] if isinstance(t_dense_ssa, (tuple, list)) else t_dense_ssa
                        )
                    semantic_ref_dense = (
                        frozen_teacher_global_dense if (use_tea_sem and frozen_teacher_global_dense is not None) else None
                    )

                    # Closed-Loop CISC -> SGSR (A4): Zero-extra-FLOP local-crop consensus debiasing
                    if (
                        crop_debias_beta > 0.0
                        and teacher_res_dense_patches is not None
                        and teacher_res_dense_patches.numel() > 0
                    ):
                        ref_h, ref_w = int(reference_dense.shape[-2]), int(reference_dense.shape[-1])
                        bsz_r, ch_r = int(reference_dense.shape[0]), int(reference_dense.shape[1])
                        local_agg, local_valid = SquareContextResolutionLoss._aggregate_teacher_dense(
                            teacher_res_dense_patches.detach(),
                            rois_list,
                            (ref_h, ref_w),
                            bsz_r,
                            ch_r,
                        )
                        beta_eff = float(max(0.0, min(0.80, crop_debias_beta))) * local_valid.float()
                        loc_norm = F.normalize(local_agg.float(), dim=1, eps=1e-6)
                        ref_norm = F.normalize(reference_dense.float(), dim=1)
                        reference_dense = F.normalize(
                            (1.0 - beta_eff) * ref_norm + beta_eff * loc_norm, dim=1
                        ).to(dtype=reference_dense.dtype)
                        if semantic_ref_dense is not None and semantic_ref_dense.shape[-2:] == (ref_h, ref_w):
                            sem_norm = F.normalize(semantic_ref_dense.float(), dim=1)
                            semantic_ref_dense = F.normalize(
                                (1.0 - beta_eff) * sem_norm + beta_eff * loc_norm, dim=1
                            ).to(dtype=semantic_ref_dense.dtype)

                sgsr_mode = str(getattr(args, "sgsr_mode", "v1_dual")).lower()
                vocab_mode = str(getattr(args, "sgsr_vocab_mode", "gt_coco")).strip().lower()
                text_embeddings = None
                stu_pos_text_sel = None
                stu_neg_text_sel = None
                stu_pos_hub = None
                stu_neg_hub = None
                eff_cat_indices = image_category_indices
                eff_cat_valid = image_category_valid
                eff_cat_is_stuff = None
                os_count_mean = None
                os_stuff_share = None
                eff_neg_indices = None
                eff_neg_valid = None
                lex_hub_shift = None
                want_vl = (vl_dense_w > 0.0) or (cisc_active and cisc_vl_w > 0.0)

                if vocab_mode == "open_lexicon" and (
                    float(getattr(args, "sgsr_action_weight", 0.15)) > 0.0
                    or want_vl
                    or sgsr_mode in {"sp_omni", "sp_softmax"}
                ):
                    grounder = self._get_open_vocab_grounder(teacher, args)
                    text_embeddings = grounder.text_embeddings
                    crop_counts = [int(b.shape[0]) for b in rois_list]
                    ground_ref = semantic_ref_dense if semantic_ref_dense is not None else reference_dense
                    gb_out = grounder.ground_batch(
                        reference_dense=ground_ref,
                        vfm_affinity=vfm_affinity,
                        vfm_hw=(teacher_h, teacher_w),
                        max_categories=max(1, int(getattr(args, "sgsr_max_categories", 8))),
                        teacher_crop_features=teacher_crop_features,
                        crop_counts_per_image=crop_counts,
                        spatial_valid=semantic_token_valid,
                        num_neg_concepts=vl_neg_concepts if want_vl else 0,
                        neg_syn_tau=vl_syn_tau,
                        return_vl_pack=want_vl,
                        semihard_neg_mining=vl_wc_enable,
                        semihard_start_rank=vl_semihard_start,
                    )
                    if want_vl:
                        eff_cat_indices, eff_cat_valid, os_count_mean, os_stuff_share, vl_pack = gb_out
                        eff_neg_indices = vl_pack["neg_indices"]
                        eff_neg_valid = vl_pack["neg_valid"]
                        lex_hub_shift = vl_pack["hub_shift"]
                    else:
                        eff_cat_indices, eff_cat_valid, os_count_mean, os_stuff_share = gb_out
                    # Pass open-lexicon Stuff/Thing role indicators when enabled:
                    if grounder.role_balanced or fix_stuff_role:
                        eff_cat_is_stuff = grounder.is_stuff[eff_cat_indices]
                    if ssa_enable:
                        stu_pos_text_sel = grounder.sample_student_text_views(eff_cat_indices)
                        stu_pos_hub = grounder.compute_text_hub_shift(stu_pos_text_sel)
                        if eff_neg_indices is not None and eff_neg_indices.numel() > 0:
                            stu_neg_text_sel = grounder.sample_student_text_views(eff_neg_indices)
                            stu_neg_hub = grounder.compute_text_hub_shift(stu_neg_text_sel)
                elif image_category_indices is not None and (
                    float(getattr(args, "sgsr_action_weight", 0.15)) > 0.0
                    or sgsr_mode in {"sp_omni", "sp_softmax"}
                ):
                    text_embeddings = self._get_text_embeddings(teacher, args)

                latent_modes = int(getattr(args, "sgsr_latent_stuff_modes", 0))
                want_purified = cisc_active and (raw_bridge_alpha > 0.0)
                want_part_map = cisc_active and (cisc_pi_mode != "none" or cisc_scd_carve > 0.0)
                loss_sgsr, diag = compute_operator_fused_sgsr_loss(
                    student_dense=student_global_dense,
                    student_affinity=student_affinity,
                    vfm_affinity=vfm_affinity,
                    vfm_hw=(teacher_h, teacher_w),
                    reference_dense=reference_dense,
                    text_embeddings=text_embeddings,
                    category_indices=eff_cat_indices,
                    category_valid=eff_cat_valid,
                    category_is_stuff=eff_cat_is_stuff,
                    spatial_valid=semantic_token_valid,
                    sgsr_mode=sgsr_mode,
                    kernel_weight=float(getattr(args, "sgsr_kernel_weight", context_weight)),
                    action_weight=float(getattr(args, "sgsr_action_weight", 0.15)),
                    omni_weight=float(getattr(args, "sgsr_omni_weight", 0.0)),
                    warmup_scale=w_scale,
                    kernel_salience_gamma=float(getattr(args, "sgsr_kernel_gamma", 0.5)),
                    kernel_boundary_beta=float(getattr(args, "sgsr_kernel_boundary_beta", 0.25)),
                    mask_kernel_padding=bool(getattr(args, "sgsr_mask_kernel_padding", True)),
                    topk_pos=int(getattr(args, "sgsr_topk_pos", 7)),
                    topk_neg=int(getattr(args, "sgsr_topk_neg", 7)),
                    seed_pos_temp=float(getattr(args, "sgsr_seed_pos_temp", 0.35)),
                    seed_neg_temp=float(getattr(args, "sgsr_seed_neg_temp", 0.50)),
                    neg_anchor_beta=float(getattr(args, "sgsr_neg_beta", 0.5)),
                    spatial_blend_alpha=float(getattr(args, "sgsr_spatial_alpha", 0.35)),
                    coherence_tau=float(getattr(args, "sgsr_coherence_tau", 0.20)),
                    coherence_min_gate=float(getattr(args, "sgsr_coherence_min_gate", 0.05)),
                    dist_temperature=float(getattr(args, "sgsr_dist_temperature", 0.04)),
                    kl_weight=float(getattr(args, "sgsr_kl_weight", 1.0)),
                    zhuber_weight=float(getattr(args, "sgsr_zhuber_weight", 0.5)),
                    zhuber_delta=float(getattr(args, "sgsr_zhuber_delta", 0.5)),
                    part_fg_tau=float(getattr(args, "sgsr_part_fg_tau", 0.65)),
                    part_fg_temp=float(getattr(args, "sgsr_part_fg_temp", 0.35)),
                    omni_vfm_tau=float(getattr(args, "sgsr_omni_vfm_tau", 0.40)),
                    omni_topk=int(getattr(args, "sgsr_omni_topk", 12)),
                    markov_temp=float(getattr(args, "sgsr_markov_temp", 0.10)),
                    omni_alpha=float(getattr(args, "sgsr_omni_alpha", 0.35)),
                    omni_nce_temp=float(getattr(args, "sgsr_omni_nce_temp", 0.15)),
                    omni_cos_mix=float(getattr(args, "sgsr_omni_cos_mix", 0.5)),
                    latent_stuff_modes=latent_modes,
                    stuff_proto_beta=float(getattr(args, "sgsr_stuff_proto_beta", 0.0)),
                    stuff_mode_temp=float(getattr(args, "sgsr_stuff_mode_temp", 0.15)),
                    stuff_min_sep=float(getattr(args, "sgsr_stuff_min_sep", 0.25)),
                    export_purified_dense=want_purified,
                    export_part_map=want_part_map,
                    vl_dense_weight=vl_dense_w,
                    vl_dense_temp=vl_dense_temp,
                    neg_category_indices=eff_neg_indices,
                    neg_category_valid=eff_neg_valid,
                    lexicon_hub_shift=lex_hub_shift,
                    export_vl_targets=(cisc_active and cisc_vl_w > 0.0),
                    semantic_reference_dense=semantic_ref_dense,
                    student_pos_text_sel=stu_pos_text_sel,
                    student_neg_text_sel=stu_neg_text_sel,
                    student_pos_hub_shift=stu_pos_hub,
                    student_neg_hub_shift=stu_neg_hub,
                    sar_kappa=sar_kappa,
                    zhuber_fg_balanced=zhuber_fg_bal,
                    vl_margin=vl_margin_enable,
                    vl_neg_margin_weight=vl_neg_margin_w,
                    vl_label_smooth=vl_label_smooth,
                    action_bounded=action_bounded,
                    action_fg_boost=action_fg_boost,
                    action_std_floor=action_std_floor,
                    action_huber_delta=action_huber_delta,
                    vl_weighted_centered=vl_wc_enable,
                    vl_conf_tau=vl_conf_tau,
                    vl_margin_conf_tau=vl_margin_conf_tau,
                    vl_margin_cap=vl_margin_cap,
                )
                losses["loss_sgsr"] = loss_sgsr
                sgsr_sem_optim_loss = diag.sem_optim_loss
                if diag.vl_coverage_mean is not None:
                    losses["diag_vl_cov"] = diag.vl_coverage_mean
                if want_purified and diag.purified_dense is not None:
                    sgsr_purified_dense = diag.purified_dense
                    sgsr_bg_mass_map = diag.bg_mass_map
                    eff_bridge_alpha = raw_bridge_alpha * w_scale
                if want_part_map and diag.part_map is not None:
                    sgsr_part_map = diag.part_map
                if cisc_active and cisc_vl_w > 0.0 and diag.vl_target_map is not None:
                    sgsr_vl_target_map = diag.vl_target_map
                    sgsr_vl_text_bank = diag.vl_text_bank
                    sgsr_vl_slot_valid = diag.vl_slot_valid
                    sgsr_vl_hub_shift = diag.vl_hub_shift
                    sgsr_vl_num_pos = int(diag.vl_num_pos_slots)
                # Detached diagnostics (never differentiated; prefixed without grad)
                losses["diag_sgsr_kernel"] = diag.loss_kernel
                losses["diag_sgsr_action"] = diag.loss_action
                losses["diag_sgsr_omni"] = diag.loss_omni
                if vl_dense_w > 0.0 and diag.loss_vl_dense is not None:
                    losses["diag_sgsr_vl"] = diag.loss_vl_dense
                losses["diag_sgsr_kl"] = diag.loss_action_kl
                losses["diag_sgsr_zhuber"] = diag.loss_action_zhuber
                losses["diag_sgsr_warmup"] = diag.warmup_scale
                losses["diag_sgsr_coh"] = diag.coherence_mean
                losses["diag_sgsr_fg"] = diag.fg_fraction_mean
                losses["diag_sgsr_ref_std"] = diag.ref_std_mean
                if os_count_mean is not None and os_stuff_share is not None:
                    losses["diag_os_concepts"] = os_count_mean
                    losses["diag_os_stuff_share"] = os_stuff_share
                if eff_neg_valid is not None and eff_neg_valid.numel() > 0:
                    losses["diag_vl_neg_valid"] = eff_neg_valid.sum(dim=-1).mean().detach()
                if latent_modes > 1 and diag.stuff_modes_mean is not None:
                    losses["diag_sgsr_stuff_modes"] = diag.stuff_modes_mean
            else:
                raise ValueError(f"Unknown --training-method '{method_name}'.")

        # ------------------------------------------------------------------
        # 3. CISC Objective (L_CISC; optionally closed-loop guided by SGSR)
        # ------------------------------------------------------------------
        probe_ctx_dense = None
        probe_cisc_vl = None
        if cisc_active:
            cisc_losses = self.square_ctx_loss(
                student=student,
                teacher=teacher,
                args=args,
                images=images,
                rois_list=rois_list,
                student_global_dense=student_global_dense,
                teacher_crops=cisc_teacher_crops,
                teacher_crop_features=teacher_crop_features,
                teacher_dense_patches=teacher_dense_patches,
                teacher_dense_extra=teacher_dense_extra,
                context_views=context_views,
                context_core_boxes=context_core_boxes,
                context_box_indices=context_box_indices,
                context_valid=context_valid,
                valid_indices_list=cisc_valid_indices_list,
                crop_token_valid=cisc_token_valid,
                teacher_res_crops=image_crops_cat,
                teacher_res_dense_patches=teacher_res_dense_patches,
                sgsr_purified_dense=sgsr_purified_dense,
                sgsr_bridge_alpha=eff_bridge_alpha,
                sgsr_bg_mass_map=sgsr_bg_mass_map,
                sgsr_bg_gated=bg_gated_bridge,
                sgsr_part_map=sgsr_part_map,
                sgsr_freq_preserve=freq_preserve_bridge,
                sgsr_vl_target_map=sgsr_vl_target_map,
                sgsr_vl_text_bank=sgsr_vl_text_bank,
                sgsr_vl_slot_valid=sgsr_vl_slot_valid,
                sgsr_vl_hub_shift=sgsr_vl_hub_shift,
                sgsr_vl_num_pos=sgsr_vl_num_pos,
                sgsr_vl_margin=vl_margin_enable,
                sgsr_vl_weighted_centered=vl_wc_enable,
                sgsr_vl_neg_margin_weight=vl_neg_margin_w,
                sgsr_vl_conf_tau=vl_conf_tau,
                sgsr_vl_margin_conf_tau=vl_margin_conf_tau,
                sgsr_vl_margin_cap=vl_margin_cap,
                sgsr_vl_label_smooth=vl_label_smooth,
                export_grad_probe=do_grad_diag,
            )
            probe_ctx_dense = cisc_losses.pop("_probe_student_ctx_dense", None)
            probe_cisc_vl = cisc_losses.pop("_probe_cisc_vl_optim", None)
            losses.update(cisc_losses)

        # ------------------------------------------------------------------
        # 4. Optional Unlabeled Video Spatiotemporal Consistency (ST-CISC)
        # ------------------------------------------------------------------
        stcisc_w = float(getattr(args, "stcisc_weight", 0.0))
        stcisc_idx = str(getattr(args, "stcisc_video_index", "") or "").strip()
        if stcisc_w > 0.0 and stcisc_idx and vfm_model is not None:
            every_n = max(1, int(getattr(args, "stcisc_every_n_steps", 4)))
            cur_step = int(getattr(args, "step", 0))
            if cur_step % every_n == 0:
                if self._video_streamer is None:
                    clip_sz = int(getattr(args, "stcisc_clip_size", 560))
                    ds_fac = max(1, int(getattr(args, "downsample_factor", 16)))
                    grid_g = clip_sz // ds_fac
                    vfm_ps = 14 if "dinov2" in str(getattr(args, "use_vfm", "")) else 16
                    vfm_sz = grid_g * vfm_ps
                    self._video_streamer = AsyncVideoPairStreamer(
                        index_json_path=stcisc_idx,
                        batch_size=int(getattr(args, "stcisc_batch_size", 2)),
                        clip_size=clip_sz,
                        vfm_size=vfm_sz,
                        dt_min=int(getattr(args, "stcisc_dt_min", 2)),
                        dt_max=int(getattr(args, "stcisc_dt_max", 8)),
                        workers=2,
                        seed=int(getattr(args, "seed", 0)),
                        rank=int(getattr(args, "rank", 0)),
                    )
                c_t, c_tp, v_t_img, v_tp_img = self._video_streamer.next_batch()
                c_t = c_t.to(device=args.device, dtype=input_dtype, non_blocking=True)
                c_tp = c_tp.to(device=args.device, dtype=input_dtype, non_blocking=True)
                v_t_img = v_t_img.to(device=args.device, dtype=input_dtype, non_blocking=True)
                v_tp_img = v_tp_img.to(device=args.device, dtype=input_dtype, non_blocking=True)

                def _ema_or_tea_fn(inp: torch.Tensor) -> torch.Tensor:
                    if self.ema_visual is not None:
                        return self.ema_visual.encode_dense(inp, mode=args.mode)
                    t_d = teacher.encode_dense(inp, normalize=True, keep_shape=True, mode="qq")
                    return t_d[0] if isinstance(t_d, (tuple, list)) else t_d

                def _vfm_fn(v_inp: torch.Tensor, tgt_hw) -> torch.Tensor:
                    vfm_name = str(getattr(args, "use_vfm", ""))
                    if "sam" in vfm_name:
                        vf = vfm_model.image_encoder(v_inp)
                    elif "dinov3" in vfm_name or "dinov2" in vfm_name:
                        vf = vfm_model.get_intermediate_layers(v_inp, reshape=True)[0]
                    elif "dino" in vfm_name:
                        feat = vfm_model.get_intermediate_layers(v_inp)[0]
                        nb = feat.shape[0]
                        ps = vfm_model.patch_embed.patch_size
                        gh, gw = v_inp.shape[-2] // ps, v_inp.shape[-1] // ps
                        vf = feat[:, 1:, :].reshape(nb, gh, gw, -1).permute(0, 3, 1, 2)
                    else:
                        raise NotImplementedError(vfm_name)
                    vf = vf.float()
                    if vf.shape[-2:] != tgt_hw:
                        vf = F.interpolate(vf, size=tgt_hw, mode="bilinear", align_corners=False)
                    return F.normalize(vf, dim=1)

                loss_st, diag_st = compute_stcisc_loss(
                    student=student,
                    ema_or_teacher_dense_fn=_ema_or_tea_fn,
                    vfm_extract_fn=_vfm_fn,
                    clip_t=c_t,
                    clip_tp=c_tp,
                    vfm_t=v_t_img,
                    vfm_tp=v_tp_img,
                    dense_mode=args.mode,
                    stcisc_mode=str(getattr(args, "stcisc_mode", "sst_corr")),
                    stcisc_temp=float(getattr(args, "stcisc_temp", 0.25)),
                    transport_temp=float(getattr(args, "stcisc_transport_temp", 0.07)),
                    occ_min_gate=float(getattr(args, "stcisc_occ_min_gate", 0.15)),
                )
                losses["loss_stcisc"] = loss_st * stcisc_w
                losses.update(diag_st)

        # ------------------------------------------------------------------
        # 5. Optional Diagnostics: Dense Feature Gradient Share,
        #    Held-Out Unseen Contrast Retention, & Deep Weight Angle
        # ------------------------------------------------------------------
        if do_grad_diag and method_name in {"sscl", "sgsr_operator"}:
            vis_mod = getattr(student, "visual", None)
            vis_tr = getattr(vis_mod, "transformer", None) if vis_mod is not None else None
            grad_ckpt_active = (
                bool(getattr(args, "grad_checkpointing", False))
                or bool(getattr(student, "grad_checkpointing", False))
                or bool(getattr(vis_mod, "grad_checkpointing", False))
                or bool(getattr(vis_tr, "grad_checkpointing", False))
            )
            if torch.is_grad_enabled() and student_global_dense.requires_grad:
                # Single-pass dual-space gradient probe:
                # 1) `param_targets` (top-block trainable parameters `blocks[-1] + norm + head`, skipped safely
                #    when reentrant `grad_checkpointing` is enabled) captures L_kernel/L_ctx_scd (q_proj, k_proj)
                #    + dense/SGSR terms in AdamW parameter space without 1/sqrt(|F_k|) sparsity bias.
                # 2) `feat_targets` (`[student_global_dense, probe_ctx_dense]`, strictly downstream of `encode_dense`
                #    so it never traverses checkpointed ViT blocks) logs dense activation gradient ratios.
                param_targets = []
                if vis_mod is not None and not grad_ckpt_active:
                    if hasattr(vis_mod, "blocks") and len(vis_mod.blocks) > 0:
                        for sub_m in (vis_mod.blocks[-1], getattr(vis_mod, "norm", None), getattr(vis_mod, "head", None)):
                            if sub_m is not None:
                                param_targets.extend(p for p in sub_m.parameters() if p.requires_grad)
                    if not param_targets:
                        vis_trainable = [p for p in vis_mod.parameters() if p.requires_grad]
                        if len(vis_trainable) <= 12:
                            param_targets = vis_trainable
                has_ctx_probe = (
                    probe_ctx_dense is not None and torch.is_tensor(probe_ctx_dense) and probe_ctx_dense.requires_grad
                )
                feat_targets = [student_global_dense] + ([probe_ctx_dense] if has_ctx_probe else [])

                n_param_t = len(param_targets)
                combined_targets = param_targets + feat_targets
                optim_terms = [
                    val
                    for key, val in losses.items()
                    if not key.startswith("diag_") and torch.is_tensor(val) and val.requires_grad
                ]
                sem_terms = [
                    val
                    for val in (sgsr_sem_optim_loss, probe_cisc_vl)
                    if val is not None and torch.is_tensor(val) and val.requires_grad
                ]
                if optim_terms and combined_targets:
                    zero_f = student_global_dense.new_zeros((), dtype=torch.float32)
                    total_optim = sum(optim_terms)
                    g_tot = torch.autograd.grad(
                        total_optim, combined_targets, retain_graph=True, allow_unused=True
                    )
                    tot_param_sq = sum(
                        (g.detach().float().pow(2).sum() for g in g_tot[:n_param_t] if g is not None), zero_f
                    )
                    g_tot_glob = g_tot[n_param_t]
                    g_tot_ctx = g_tot[n_param_t + 1] if has_ctx_probe else None
                    tot_glob_sq = g_tot_glob.detach().float().pow(2).sum() if g_tot_glob is not None else zero_f
                    tot_ctx_sq = g_tot_ctx.detach().float().pow(2).sum() if g_tot_ctx is not None else zero_f
                    tot_feat_sq = tot_glob_sq + tot_ctx_sq
                    if sem_terms:
                        sem_sum = sum(sem_terms)
                        g_sem = torch.autograd.grad(
                            sem_sum, combined_targets, retain_graph=True, allow_unused=True
                        )
                        sem_param_sq = sum(
                            (g.detach().float().pow(2).sum() for g in g_sem[:n_param_t] if g is not None), zero_f
                        )
                        g_sem_glob = g_sem[n_param_t]
                        g_sem_ctx = g_sem[n_param_t + 1] if has_ctx_probe else None
                        sem_glob_sq = g_sem_glob.detach().float().pow(2).sum() if g_sem_glob is not None else zero_f
                        sem_ctx_sq = g_sem_ctx.detach().float().pow(2).sum() if g_sem_ctx is not None else zero_f
                        sem_feat_sq = sem_glob_sq + sem_ctx_sq
                        rho_feat = (sem_feat_sq.sqrt() / tot_feat_sq.sqrt().clamp_min(1e-8)).detach()
                        rho_glob = (sem_glob_sq.sqrt() / tot_glob_sq.sqrt().clamp_min(1e-8)).detach()
                        rho_ctx = (
                            (sem_ctx_sq.sqrt() / tot_ctx_sq.sqrt().clamp_min(1e-8)).detach()
                            if has_ctx_probe
                            else zero_f.detach()
                        )
                        if g_sem_glob is not None:
                            tok_norms = g_sem_glob.detach().float().flatten(2).norm(p=2, dim=1).reshape(-1)
                            nz_tok = tok_norms[tok_norms > 1e-10]
                            spike_ratio = (
                                (tok_norms.max() / nz_tok.median().clamp_min(1e-10)).detach()
                                if nz_tok.numel() > 0
                                else zero_f.detach()
                            )
                        else:
                            spike_ratio = zero_f.detach()
                        if n_param_t > 0:
                            rho_param = (sem_param_sq.sqrt() / tot_param_sq.sqrt().clamp_min(1e-8)).detach()
                            losses["diag_sgsr_grad_share"] = rho_param
                            losses["diag_sgsr_grad_probe_param"] = student_global_dense.new_ones((), dtype=torch.float32).detach()
                        else:
                            losses["diag_sgsr_grad_share"] = rho_feat
                            losses["diag_sgsr_grad_probe_param"] = zero_f.detach()
                        losses["diag_sgsr_feat_grad_share"] = rho_feat
                        losses["diag_sgsr_global_feat_grad_share"] = rho_glob
                        losses["diag_sgsr_ctx_feat_grad_share"] = rho_ctx
                        losses["diag_sgsr_tok_spike_ratio"] = spike_ratio
                    else:
                        losses["diag_sgsr_grad_share"] = zero_f.detach()
                        losses["diag_sgsr_feat_grad_share"] = zero_f.detach()
                        losses["diag_sgsr_global_feat_grad_share"] = zero_f.detach()
                        losses["diag_sgsr_ctx_feat_grad_share"] = zero_f.detach()
                        losses["diag_sgsr_tok_spike_ratio"] = zero_f.detach()
                        losses["diag_sgsr_grad_probe_param"] = (
                            student_global_dense.new_ones((), dtype=torch.float32) if n_param_t > 0 else zero_f
                        ).detach()

            with torch.no_grad():
                t_ho = self._get_heldout_unseen_embeddings(teacher, args)
                if t_ho is not None and hasattr(teacher, "encode_dense"):
                    if frozen_teacher_global_dense is None:
                        infer_ho_mode = _strip_distill_mode(getattr(args, "mode", "qq"))
                        td_ho = teacher.encode_dense(images, normalize=True, keep_shape=True, mode=infer_ho_mode)
                        frozen_teacher_global_dense = td_ho[0] if isinstance(td_ho, (tuple, list)) else td_ho
                    s_ho = F.normalize(student_global_dense.detach().float(), dim=1)
                    t_ho_dense = F.normalize(frozen_teacher_global_dense.detach().float(), dim=1)
                    if t_ho_dense.shape[-2:] != s_ho.shape[-2:]:
                        t_ho_dense = F.normalize(
                            F.interpolate(t_ho_dense, size=s_ho.shape[-2:], mode="bilinear", align_corners=False),
                            dim=1,
                        )
                    r_stu_ho = torch.einsum("bchw,vc->bvhw", s_ho, t_ho).flatten(2)
                    r_tea_ho = torch.einsum("bchw,vc->bvhw", t_ho_dense, t_ho).flatten(2)
                    n_ho_tok = int(r_stu_ho.shape[-1])
                    if semantic_token_valid is not None and int(semantic_token_valid.shape[-1]) == n_ho_tok:
                        raw_vp = semantic_token_valid.to(device=s_ho.device) > 0.5
                        empty_vp = ~raw_vp.any(dim=-1, keepdim=True)
                        vp_ho = torch.where(empty_vp, torch.ones_like(raw_vp), raw_vp)
                    else:
                        vp_ho = torch.ones((s_ho.shape[0], n_ho_tok), dtype=torch.bool, device=s_ho.device)
                    sup_ho = vp_ho[:, None, :].expand_as(r_stu_ho)
                    _, std_s_ho, _ = _masked_spatial_moments(r_stu_ho, sup_ho)
                    _, std_t_ho, _ = _masked_spatial_moments(r_tea_ho, sup_ho)
                    losses["diag_unseen_std_ratio"] = (
                        std_s_ho.mean() / std_t_ho.mean().clamp_min(1e-6)
                    ).detach()

                if hasattr(student, "visual") and hasattr(teacher, "visual"):
                    t_vis_params = dict(teacher.visual.named_parameters())
                    dot_sum = student_global_dense.new_zeros((), dtype=torch.float64)
                    s_norm_sq = student_global_dense.new_zeros((), dtype=torch.float64)
                    t_norm_sq = student_global_dense.new_zeros((), dtype=torch.float64)
                    for p_name, s_p in student.visual.named_parameters():
                        if not s_p.requires_grad or s_p.ndim < 2:
                            continue
                        t_p = t_vis_params.get(p_name)
                        if t_p is None or t_p.shape != s_p.shape:
                            continue
                        sf = s_p.detach().double().reshape(-1)
                        tf = t_p.detach().double().reshape(-1)
                        dot_sum = dot_sum + torch.dot(sf, tf)
                        s_norm_sq = s_norm_sq + torch.dot(sf, sf)
                        t_norm_sq = t_norm_sq + torch.dot(tf, tf)
                    denom_w = (s_norm_sq.sqrt() * t_norm_sq.sqrt()).clamp_min(1e-12)
                    if float(denom_w.item()) > 1e-11:
                        losses["diag_weight_cos"] = (dot_sum / denom_w).float().detach()

        return losses, len(images)
