#!/usr/bin/env python
# ==============================================================================
# Copyright (c) 2026 laugh12321 Authors. All Rights Reserved.
#
# Licensed under the GNU General Public License v3.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.gnu.org/licenses/gpl-3.0.html
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Handlers for modern NMS-free postprocess export graphs."""

from __future__ import annotations

from typing import Optional

from ..plugins import (
    append_pro_segment_mask_plugin,
    append_segment_mask_outputs,
    ensure_mask_coeffs_bnm,
    resolve_mask_spatial_dims,
)
from ..types import GraphContext, MatchResult, RewriteResult
from ..utils import get_static_dim
from .handler_base import BaseHandler
from .handler_common import (
    build_nms_free_common_outputs,
    match_nms_free_obb_postprocess_inputs,
    match_nms_free_pose_postprocess_inputs,
    match_nms_free_segment_postprocess_inputs,
    reshape_pose_kpts,
    resolve_mask_protos,
    resolve_nms_free_detect_inputs,
    resolve_nms_free_obb_inputs,
    resolve_nms_free_pose_inputs,
    resolve_nms_free_segment_inputs,
    resolve_pose_kpts_shape_source,
)


class NmsFreePoseHandler(BaseHandler):
    """Handle NMS-free pose outputs."""

    name = "nms_free_pose"

    def match(self, ctx: GraphContext) -> Optional[MatchResult]:
        """Match NMS-free pose postprocess graphs."""
        if match_nms_free_pose_postprocess_inputs(ctx.final_concat) is None:
            return None
        return MatchResult(score=95, reason="NMS-free pose postprocess pattern")

    def rewrite(self, ctx: GraphContext) -> RewriteResult:
        """Expose NMS-free pose detections and keypoints."""
        boxes_out, kpts_out, score_out, class_out = (
            resolve_nms_free_pose_inputs(ctx.final_concat)
        )
        boxes_out.name = "det_boxes"

        num_dets, det_scores, det_classes = build_nms_free_common_outputs(
            ctx.graph,
            score_out,
            class_out,
            score_thresh=ctx.score_thresh,
        )
        det_kpts = reshape_pose_kpts(
            ctx.graph, kpts_out, resolve_pose_kpts_shape_source(ctx.graph)
        )
        ctx.graph.outputs = [
            num_dets,
            boxes_out,
            det_scores,
            det_classes,
            det_kpts,
        ]
        return RewriteResult(handler_name=self.name, plugin_op=None)


class NmsFreeSegmentHandler(BaseHandler):
    """Handle NMS-free segmentation outputs."""

    name = "nms_free_segment"

    def match(self, ctx: GraphContext) -> Optional[MatchResult]:
        """Match NMS-free segment postprocess graphs."""
        if ctx.mask_protos is None:
            return None
        mask_dim = get_static_dim(ctx.mask_protos.shape, 1)
        if (
            match_nms_free_segment_postprocess_inputs(
                ctx.final_concat, mask_dim
            )
            is None
        ):
            return None
        return MatchResult(
            score=96, reason="NMS-free segment postprocess pattern"
        )

    def rewrite(self, ctx: GraphContext) -> RewriteResult:
        """Expose NMS-free detections together with generated masks."""
        mask_protos = resolve_mask_protos(ctx)
        mask_dim = get_static_dim(mask_protos.shape, 1)
        if mask_dim is None:
            raise ValueError("Mask protos channel dim is not available")

        boxes_out, mask_coeffs, score_out, class_out = (
            resolve_nms_free_segment_inputs(ctx.final_concat, mask_dim)
        )
        boxes_out.name = "det_boxes"
        num_dets, det_scores, det_classes = build_nms_free_common_outputs(
            ctx.graph,
            score_out,
            class_out,
            score_thresh=ctx.score_thresh,
        )

        if ctx.pro:
            det_masks = append_pro_segment_mask_plugin(
                ctx.graph,
                mask_protos,
                mask_coeffs,
                boxes_out,
                num_dets,
                is_dynamic=ctx.model_info.is_dynamic,
                batch_size=ctx.model_info.batch_size,
                max_dets=get_static_dim(boxes_out.shape, 1),
            )
        else:
            mask_h, mask_w = resolve_mask_spatial_dims(mask_protos, ctx.graph)

            mask_coeffs_bnm = ensure_mask_coeffs_bnm(
                ctx.graph, mask_coeffs, mask_dim, name_suffix="NMSFree"
            )
            det_masks = append_segment_mask_outputs(
                ctx.graph,
                boxes_out,
                mask_coeffs_bnm,
                mask_protos,
                mask_dim,
                mask_h,
                mask_w,
                name_suffix="NMSFree",
                is_dynamic=ctx.model_info.is_dynamic,
                batch_size=ctx.model_info.batch_size,
                max_dets=get_static_dim(boxes_out.shape, 1),
            )

        ctx.graph.outputs = [
            num_dets,
            boxes_out,
            det_scores,
            det_classes,
            det_masks,
        ]
        return RewriteResult(handler_name=self.name, plugin_op=None)


class NmsFreeDetectHandler(BaseHandler):
    """Handle NMS-free detection outputs."""

    name = "nms_free_detect"

    def match(self, ctx: GraphContext) -> Optional[MatchResult]:
        """Match NMS-free detect graphs using GatherElements/Unsqueeze/Cast."""
        concat = ctx.final_concat
        if len(concat.inputs) != 3:
            return None

        names = {inp.name or "" for inp in concat.inputs}
        keys = {"/GatherElements", "/Unsqueeze", "/Cast"}
        hits = {key for key in keys for name in names if key in name}
        if hits == keys:
            return MatchResult(
                score=90, reason="GatherElements+Unsqueeze+Cast inputs"
            )
        return None

    def rewrite(self, ctx: GraphContext) -> RewriteResult:
        """Expose NMS-free boxes, scores, and classes."""
        boxes_out, score_out, class_out = resolve_nms_free_detect_inputs(
            ctx.final_concat
        )
        boxes_out.name = "det_boxes"

        num_dets, det_scores, det_classes = build_nms_free_common_outputs(
            ctx.graph,
            score_out,
            class_out,
            score_thresh=ctx.score_thresh,
        )
        ctx.graph.outputs = [num_dets, boxes_out, det_scores, det_classes]
        return RewriteResult(handler_name=self.name, plugin_op=None)


class NmsFreeObbHandler(BaseHandler):
    """Handle NMS-free oriented bounding box outputs."""

    name = "nms_free_obb"

    def match(self, ctx: GraphContext) -> Optional[MatchResult]:
        """Match NMS-free OBB postprocess graphs."""
        if match_nms_free_obb_postprocess_inputs(ctx.final_concat) is None:
            return None
        return MatchResult(score=95, reason="NMS-free OBB postprocess pattern")

    def rewrite(self, ctx: GraphContext) -> RewriteResult:
        """Expose NMS-free rotated boxes, scores, and classes."""
        boxes_out, score_out, class_out = resolve_nms_free_obb_inputs(
            ctx.graph, ctx.final_concat
        )
        num_dets, det_scores, det_classes = build_nms_free_common_outputs(
            ctx.graph,
            score_out,
            class_out,
            score_thresh=ctx.score_thresh,
        )
        ctx.graph.outputs = [num_dets, boxes_out, det_scores, det_classes]
        return RewriteResult(handler_name=self.name, plugin_op=None)
