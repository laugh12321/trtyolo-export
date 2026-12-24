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
"""Helpers for appending TensorRT plugin nodes to rewritten graphs."""

from __future__ import annotations

from collections import OrderedDict
from typing import Optional, Tuple

import numpy as np
import onnx_graphsurgeon as gs
from onnx import TensorProto

from .utils import (
    get_static_dim,
    make_const_int64,
    make_const_int64_scalar,
)


def _name(base: str, suffix: str) -> str:
    return f"{base}{suffix}" if suffix else base


def _slice_shape_dim(
    onnx_graph: gs.Graph, shape_1d: gs.Variable, index: int, name: str
) -> gs.Variable:
    """Return shape[index:index+1] as a rank-1 int64 vector."""
    out = gs.Variable(name=name, dtype=TensorProto.INT64)
    onnx_graph.layer(
        op="Slice",
        name=name,
        inputs=[
            shape_1d,
            make_const_int64(f"{name}_start", [index]),
            make_const_int64(f"{name}_end", [index + 1]),
            make_const_int64(f"{name}_axes", [0]),
        ],
        outputs=[out],
    )
    return out


def _squeeze_to_scalar(
    onnx_graph: gs.Graph, tensor: gs.Variable, name: str
) -> gs.Variable:
    """Squeeze axis 0 of a size-1 vector to a 0-D scalar."""
    out = gs.Variable(name=name, dtype=TensorProto.INT64)
    onnx_graph.layer(
        op="Squeeze",
        name=name,
        inputs=[tensor, make_const_int64(f"{name}_axis", [0])],
        outputs=[out],
    )
    return out


def _unsqueeze_scalar(
    onnx_graph: gs.Graph, scalar: gs.Variable, name: str
) -> gs.Variable:
    """Turn a 0-D int64 scalar into a rank-1 vector of length 1."""
    out = gs.Variable(name=name, dtype=TensorProto.INT64)
    onnx_graph.layer(
        op="Unsqueeze",
        name=name,
        inputs=[scalar, make_const_int64(f"{name}_axis", [0])],
        outputs=[out],
    )
    return out


def ensure_mask_coeffs_bnm(
    onnx_graph: gs.Graph,
    mask_coeffs: gs.Variable,
    mask_dim: int,
    name_suffix: str = "",
) -> gs.Variable:
    """Return mask coefficients as [B, anchors, C].

    Ultralytics heads emit [B, C, anchors]. Intermediate shapes are often
    stripped, so only skip the transpose when axis 2 is already C.
    """
    if get_static_dim(mask_coeffs.shape, 2) == mask_dim:
        return mask_coeffs

    out_shape = None
    in_shape = mask_coeffs.shape
    if in_shape is not None and len(in_shape) >= 3:
        out_shape = [in_shape[0], in_shape[2], in_shape[1]]

    mask_coeffs_bnm = gs.Variable(
        name=_name("mask_coeffs_bnm", name_suffix),
        dtype=mask_coeffs.dtype,
        shape=out_shape,
    )
    onnx_graph.layer(
        op="Transpose",
        name=_name("TransposeMaskCoeff", name_suffix),
        inputs=[mask_coeffs],
        outputs=[mask_coeffs_bnm],
        attrs=OrderedDict(perm=[0, 2, 1]),
    )
    return mask_coeffs_bnm


def resolve_mask_spatial_dims(
    mask_protos: gs.Variable, onnx_graph: gs.Graph
) -> Tuple[int, int]:
    """Return static proto H/W, inferring from a static input image if needed.

    ``ROIAlign_TRT`` takes output_height/width as attributes, so symbolic
    proto spatial dims cannot be forwarded. YOLO proto is input/4.
    """
    mask_h = get_static_dim(mask_protos.shape, 2)
    mask_w = get_static_dim(mask_protos.shape, 3)
    if mask_h is not None and mask_w is not None:
        return mask_h, mask_w

    if onnx_graph.inputs:
        in_h = get_static_dim(onnx_graph.inputs[0].shape, 2)
        in_w = get_static_dim(onnx_graph.inputs[0].shape, 3)
        if in_h is not None and in_w is not None:
            return in_h // 4, in_w // 4

    raise ValueError(
        "Segment ROIAlign needs static proto H/W. Export with a fixed "
        "imgsz (dynamic batch is OK, e.g. images=[batch,3,640,640])."
    )


def resolve_spatial_scale(
    mask_protos: gs.Variable, onnx_graph: gs.Graph
) -> float:
    """Compute proto-to-input spatial scale when static heights are known."""
    proto_h = get_static_dim(mask_protos.shape, 2)
    if proto_h is not None and proto_h > 0 and onnx_graph.inputs:
        in_h = get_static_dim(onnx_graph.inputs[0].shape, 2)
        if in_h is not None and in_h > 0:
            return float(proto_h) / float(in_h)
    return 0.25


def append_pro_segment_mask_plugin(
    onnx_graph: gs.Graph,
    mask_protos: gs.Variable,
    mask_coeffs: gs.Variable,
    det_boxes: gs.Variable,
    num_dets: gs.Variable,
    det_indices: Optional[gs.Variable] = None,
    *,
    is_dynamic: bool = False,
    batch_size: Optional[int] = None,
    max_dets: Optional[int] = None,
) -> gs.Variable:
    """Emit a single EfficientMask_TRT node for --pro segment export."""
    dets_out = max_dets if max_dets is not None else get_static_dim(det_boxes.shape, 1)
    if is_dynamic:
        batch_out: object = "batch"
    elif batch_size is not None and batch_size > 0:
        batch_out = batch_size
    else:
        batch_out = get_static_dim(det_boxes.shape, 0) or "batch"

    mask_h = get_static_dim(mask_protos.shape, 2)
    mask_w = get_static_dim(mask_protos.shape, 3)
    if (mask_h is None or mask_w is None) and onnx_graph.inputs:
        in_h = get_static_dim(onnx_graph.inputs[0].shape, 2)
        in_w = get_static_dim(onnx_graph.inputs[0].shape, 3)
        if mask_h is None and in_h is not None:
            mask_h = in_h // 4
        if mask_w is None and in_w is not None:
            mask_w = in_w // 4

    det_masks = gs.Variable(
        name="det_masks",
        dtype=TensorProto.FLOAT,
        shape=[
            batch_out,
            dets_out if dets_out is not None else "dets",
            mask_h if mask_h is not None else "mask_h",
            mask_w if mask_w is not None else "mask_w",
        ],
    )
    plugin_inputs = [mask_protos, mask_coeffs, det_boxes, num_dets]
    if det_indices is not None:
        plugin_inputs.append(det_indices)

    onnx_graph.layer(
        op="EfficientMask_TRT",
        name="EfficientMask_TRT",
        inputs=plugin_inputs,
        outputs=[det_masks],
        attrs=OrderedDict(
            plugin_version="1",
            spatial_scale=resolve_spatial_scale(mask_protos, onnx_graph),
        ),
    )
    return det_masks


def append_segment_mask_outputs(
    onnx_graph: gs.Graph,
    det_boxes: gs.Variable,
    selected_mc: gs.Variable,
    mask_protos: gs.Variable,
    mask_dim: int,
    mask_h: int,
    mask_w: int,
    *,
    name_suffix: str = "",
    is_dynamic: bool = False,
    batch_size: Optional[int] = None,
    max_dets: Optional[int] = None,
) -> gs.Variable:
    """Build ROIAlign + 4D MatMul masks using one shared (B, N, num_rois).

    All Flatten / Tile / MatMul reshapes take leading dims from
    ``Shape(det_boxes)`` so TensorRT sees the same symbols on both MatMul
    operands. Works for static and dynamic batch.
    """
    boxes_shape = gs.Variable(
        name=_name("det_boxes_shape", name_suffix), dtype=TensorProto.INT64
    )
    onnx_graph.layer(
        op="Shape",
        name=_name("ShapeDetBoxes", name_suffix),
        inputs=[det_boxes],
        outputs=[boxes_shape],
    )

    batch_dim = _slice_shape_dim(
        onnx_graph, boxes_shape, 0, _name("det_boxes_batch_dim", name_suffix)
    )
    dets_dim = _slice_shape_dim(
        onnx_graph, boxes_shape, 1, _name("det_boxes_dets_dim", name_suffix)
    )
    batch_scalar = _squeeze_to_scalar(
        onnx_graph, batch_dim, _name("det_boxes_batch_scalar", name_suffix)
    )
    dets_scalar = _squeeze_to_scalar(
        onnx_graph, dets_dim, _name("det_boxes_dets_scalar", name_suffix)
    )

    num_rois = gs.Variable(
        name=_name("det_num_rois", name_suffix), dtype=TensorProto.INT64
    )
    onnx_graph.layer(
        op="Mul",
        name=_name("MulDetNumRois", name_suffix),
        inputs=[batch_scalar, dets_scalar],
        outputs=[num_rois],
    )
    num_rois_vec = _unsqueeze_scalar(
        onnx_graph, num_rois, _name("det_num_rois_vec", name_suffix)
    )

    boxes_flat_shape = gs.Variable(
        name=_name("det_boxes_flat_shape", name_suffix),
        dtype=TensorProto.INT64,
    )
    onnx_graph.layer(
        op="Concat",
        name=_name("ConcatDetBoxesFlatShape", name_suffix),
        inputs=[
            num_rois_vec,
            make_const_int64(_name("det_boxes_flat_last", name_suffix), [4]),
        ],
        outputs=[boxes_flat_shape],
        attrs=OrderedDict(axis=0),
    )

    det_boxes_flat = gs.Variable(
        name=_name("det_boxes_flat", name_suffix), dtype=det_boxes.dtype
    )
    onnx_graph.layer(
        op="Reshape",
        name=_name("ReshapeDetBoxesFlat", name_suffix),
        inputs=[det_boxes, boxes_flat_shape],
        outputs=[det_boxes_flat],
    )

    batch_range = gs.Variable(
        name=_name("det_batch_range", name_suffix), dtype=TensorProto.INT64
    )
    onnx_graph.layer(
        op="Range",
        name=_name("RangeDetBatch", name_suffix),
        inputs=[
            make_const_int64_scalar(
                _name("det_batch_range_start", name_suffix), 0
            ),
            batch_scalar,
            make_const_int64_scalar(
                _name("det_batch_range_step", name_suffix), 1
            ),
        ],
        outputs=[batch_range],
    )

    batch_range_unsq = gs.Variable(
        name=_name("det_batch_range_unsq", name_suffix), dtype=TensorProto.INT64
    )
    onnx_graph.layer(
        op="Unsqueeze",
        name=_name("UnsqueezeDetBatchRange", name_suffix),
        inputs=[
            batch_range,
            make_const_int64(_name("det_batch_unsq_axis", name_suffix), [1]),
        ],
        outputs=[batch_range_unsq],
    )

    tile_repeats = gs.Variable(
        name=_name("det_batch_tile_repeats", name_suffix),
        dtype=TensorProto.INT64,
    )
    onnx_graph.layer(
        op="Concat",
        name=_name("ConcatDetBatchTileRepeats", name_suffix),
        inputs=[
            make_const_int64(_name("det_batch_tile_ones", name_suffix), [1]),
            dets_dim,
        ],
        outputs=[tile_repeats],
        attrs=OrderedDict(axis=0),
    )

    batch_tiled = gs.Variable(
        name=_name("det_batch_tiled", name_suffix), dtype=TensorProto.INT64
    )
    onnx_graph.layer(
        op="Tile",
        name=_name("TileDetBatch", name_suffix),
        inputs=[batch_range_unsq, tile_repeats],
        outputs=[batch_tiled],
    )

    batch_indices = gs.Variable(
        name=_name("det_batch_indices", name_suffix), dtype=TensorProto.INT64
    )
    onnx_graph.layer(
        op="Reshape",
        name=_name("ReshapeDetBatchIndices", name_suffix),
        inputs=[batch_tiled, num_rois_vec],
        outputs=[batch_indices],
    )

    pooled_proto = gs.Variable(
        name=_name("pooled_proto", name_suffix), dtype=mask_protos.dtype
    )
    onnx_graph.layer(
        op="ROIAlign_TRT",
        name=_name("ROIAlignMaskProto", name_suffix),
        inputs=[mask_protos, det_boxes_flat, batch_indices],
        outputs=[pooled_proto],
        attrs=OrderedDict(
            output_height=mask_h,
            output_width=mask_w,
            coordinate_transformation_mode=1,
            mode=1,
            sampling_ratio=0,
            spatial_scale=0.25,
        ),
    )

    selected_4d = gs.Variable(
        name=_name("selected_mask_coeffs_4d", name_suffix),
        dtype=selected_mc.dtype,
    )
    onnx_graph.layer(
        op="Unsqueeze",
        name=_name("UnsqueezeSelectedMaskCoeff", name_suffix),
        inputs=[
            selected_mc,
            make_const_int64(_name("mask_coeffs_unsq_axis", name_suffix), [2]),
        ],
        outputs=[selected_4d],
    )

    mask_hw = mask_h * mask_w
    pooled_shape = gs.Variable(
        name=_name("pooled_proto_shape", name_suffix), dtype=TensorProto.INT64
    )
    onnx_graph.layer(
        op="Concat",
        name=_name("ConcatPooledProtoShape", name_suffix),
        inputs=[
            batch_dim,
            dets_dim,
            make_const_int64(_name("pooled_proto_c", name_suffix), [mask_dim]),
            make_const_int64(_name("pooled_proto_hw", name_suffix), [mask_hw]),
        ],
        outputs=[pooled_shape],
        attrs=OrderedDict(axis=0),
    )

    pooled_4d = gs.Variable(
        name=_name("pooled_proto_4d", name_suffix), dtype=mask_protos.dtype
    )
    onnx_graph.layer(
        op="Reshape",
        name=_name("ReshapePooledProto", name_suffix),
        inputs=[pooled_proto, pooled_shape],
        outputs=[pooled_4d],
    )

    mask_logits = gs.Variable(
        name=_name("det_mask_logits", name_suffix), dtype=mask_protos.dtype
    )
    onnx_graph.layer(
        op="MatMul",
        name=_name("MatMulMask", name_suffix),
        inputs=[selected_4d, pooled_4d],
        outputs=[mask_logits],
    )

    mask_logits_sq = gs.Variable(
        name=_name("det_mask_logits_sq", name_suffix), dtype=mask_protos.dtype
    )
    onnx_graph.layer(
        op="Squeeze",
        name=_name("SqueezeMaskLogits", name_suffix),
        inputs=[
            mask_logits,
            make_const_int64(_name("mask_logits_axis", name_suffix), [2]),
        ],
        outputs=[mask_logits_sq],
    )

    mask_sigmoid = gs.Variable(
        name=_name("det_masks_sigmoid", name_suffix), dtype=mask_protos.dtype
    )
    onnx_graph.layer(
        op="Sigmoid",
        name=_name("SigmoidDetMasks", name_suffix),
        inputs=[mask_logits_sq],
        outputs=[mask_sigmoid],
    )

    mask_shape = gs.Variable(
        name=_name("det_masks_shape", name_suffix), dtype=TensorProto.INT64
    )
    onnx_graph.layer(
        op="Concat",
        name=_name("ConcatDetMaskShape", name_suffix),
        inputs=[
            batch_dim,
            dets_dim,
            make_const_int64(_name("det_masks_h", name_suffix), [mask_h]),
            make_const_int64(_name("det_masks_w", name_suffix), [mask_w]),
        ],
        outputs=[mask_shape],
        attrs=OrderedDict(axis=0),
    )

    dets_out = max_dets
    if dets_out is None:
        dets_out = get_static_dim(det_boxes.shape, 1)
    batch_out: object
    if is_dynamic:
        batch_out = "batch"
    elif batch_size is not None and batch_size > 0:
        batch_out = batch_size
    else:
        batch_out = get_static_dim(det_boxes.shape, 0) or "batch"

    det_masks = gs.Variable(
        name="det_masks",
        dtype=mask_protos.dtype,
        shape=[
            batch_out,
            dets_out if dets_out is not None else "dets",
            mask_h,
            mask_w,
        ],
    )
    onnx_graph.layer(
        op="Reshape",
        name=_name("ReshapeDetMasks", name_suffix),
        inputs=[mask_sigmoid, mask_shape],
        outputs=[det_masks],
    )
    return det_masks


def append_trt_nms_plugin(
    onnx_graph: gs.Graph,
    is_dynamic: bool,
    batch_size: int,
    max_dets: int,
    score_thresh: float,
    iou_thresh: float,
    plugin_op: str,
    output_index: bool = False,
    rotated: bool = False,
    pro: bool = False,
) -> None:
    """Append a TensorRT NMS plugin and replace graph outputs."""
    del plugin_op
    if not pro and output_index and rotated:
        raise ValueError(
            "Community NMS plugins do not support output_index and rotated "
            "simultaneously."
        )

    is_idx = output_index
    box_dim = 5 if rotated else 4

    nms_inputs = list(onnx_graph.outputs)
    kpts_input = None
    mask_coeffs = None
    mask_protos = None
    is_segment = False
    if is_idx:
        if len(nms_inputs) < 3:
            raise ValueError(
                "output_index=True requires [boxes, scores, kpts] or "
                "[boxes, scores, mask_coeffs, mask_protos]"
            )
        if len(nms_inputs) >= 4:
            is_segment = True
            mask_coeffs = nms_inputs[2]
            mask_protos = nms_inputs[3]
        else:
            kpts_input = nms_inputs[2]
        nms_inputs = nms_inputs[:2]

    op_outputs = [
        gs.Variable(
            name="num_dets",
            dtype=np.int32,
            shape=["batch" if is_dynamic else batch_size, 1],
        ),
        gs.Variable(
            name="det_boxes",
            dtype=np.float32,
            shape=["batch" if is_dynamic else batch_size, max_dets, box_dim],
        ),
        gs.Variable(
            name="det_scores",
            dtype=np.float32,
            shape=["batch" if is_dynamic else batch_size, max_dets],
        ),
        gs.Variable(
            name="det_classes",
            dtype=np.int32,
            shape=["batch" if is_dynamic else batch_size, max_dets],
        ),
    ]

    if is_idx:
        op_outputs.append(
            gs.Variable(
                name="det_indices",
                dtype=np.int32,
                shape=["batch" if is_dynamic else batch_size, max_dets],
            )
        )

    if pro:
        resolved_op = "EfficientNMS_TRT"
        attrs = OrderedDict(
            plugin_version="3",
            background_class=-1,
            max_output_boxes=max_dets,
            score_threshold=score_thresh,
            iou_threshold=iou_thresh,
            score_activation=False,
            class_agnostic=False,
            box_coding=True,
            output_index=bool(output_index),
            rotated=bool(rotated),
        )
    else:
        if output_index:
            resolved_op = "EfficientIdxNMS_TRT"
        elif rotated:
            resolved_op = "EfficientRotatedNMS_TRT"
        else:
            resolved_op = "EfficientNMS_TRT"
        attrs = OrderedDict(
            plugin_version="1",
            background_class=-1,
            max_output_boxes=max_dets,
            score_threshold=score_thresh,
            iou_threshold=iou_thresh,
            score_activation=False,
            class_agnostic=False,
            box_coding=True,
        )

    onnx_graph.layer(
        op=resolved_op,
        name=resolved_op,
        inputs=nms_inputs,
        outputs=op_outputs,
        attrs=attrs,
    )

    if not is_idx:
        onnx_graph.outputs = op_outputs
        return

    if is_segment and pro:
        if mask_coeffs is None or mask_protos is None:
            raise ValueError(
                "Segment NMS requires mask coeffs and protos outputs"
            )
        det_masks = append_pro_segment_mask_plugin(
            onnx_graph,
            mask_protos,
            mask_coeffs,
            op_outputs[1],
            op_outputs[0],
            op_outputs[-1],
            is_dynamic=is_dynamic,
            batch_size=batch_size,
            max_dets=max_dets,
        )
        onnx_graph.outputs = [
            op_outputs[0],
            op_outputs[1],
            op_outputs[2],
            op_outputs[3],
            det_masks,
        ]
        return

    det_indices = op_outputs[-1]
    indices_int64 = gs.Variable(
        name="det_indices_int64", dtype=TensorProto.INT64
    )
    onnx_graph.layer(
        op="Cast",
        name="CastDetIndicesToInt64",
        inputs=[det_indices],
        outputs=[indices_int64],
        attrs={"to": TensorProto.INT64},
    )

    indices_expanded = gs.Variable(
        name="det_indices_expanded", dtype=TensorProto.INT64
    )
    onnx_graph.layer(
        op="Unsqueeze",
        name="UnsqueezeDetIndices",
        inputs=[indices_int64, make_const_int64("det_indices_axis", [2])],
        outputs=[indices_expanded],
    )

    if is_segment:
        if mask_coeffs is None or mask_protos is None:
            raise ValueError(
                "Segment NMS requires mask coeffs and protos outputs"
            )

        mask_dim = get_static_dim(mask_protos.shape, 1)
        if mask_dim is None:
            raise ValueError("Mask protos channel dim is not available")

        mask_h, mask_w = resolve_mask_spatial_dims(mask_protos, onnx_graph)

        mask_coeffs_bnm = ensure_mask_coeffs_bnm(
            onnx_graph, mask_coeffs, mask_dim
        )
        selected_mc = gs.Variable(
            name="selected_mask_coeffs", dtype=mask_coeffs_bnm.dtype
        )
        onnx_graph.layer(
            op="GatherND",
            name="GatherMaskCoeff",
            inputs=[mask_coeffs_bnm, indices_expanded],
            outputs=[selected_mc],
            attrs={"batch_dims": 1},
        )

        det_masks = append_segment_mask_outputs(
            onnx_graph,
            op_outputs[1],
            selected_mc,
            mask_protos,
            mask_dim,
            mask_h,
            mask_w,
            is_dynamic=is_dynamic,
            batch_size=batch_size,
            max_dets=max_dets,
        )
        onnx_graph.outputs = [
            op_outputs[0],
            op_outputs[1],
            op_outputs[2],
            op_outputs[3],
            det_masks,
        ]
        return

    if kpts_input is None:
        raise ValueError("Pose NMS requires keypoints output")

    kpts_anchor_first = gs.Variable(
        name="kpts_anchor_first", dtype=kpts_input.dtype
    )
    onnx_graph.layer(
        op="Transpose",
        name="TransposeKptsAnchorFirst",
        inputs=[kpts_input],
        outputs=[kpts_anchor_first],
        attrs=OrderedDict(perm=[0, 3, 1, 2]),
    )

    det_kpts_shape = None
    if kpts_input.shape is not None and len(kpts_input.shape) >= 4:
        det_kpts_shape = [
            "batch" if is_dynamic else batch_size,
            max_dets,
            kpts_input.shape[1],
            kpts_input.shape[2],
        ]

    det_kpts = gs.Variable(
        name="det_kpts", dtype=kpts_input.dtype, shape=det_kpts_shape
    )
    onnx_graph.layer(
        op="GatherND",
        name="GatherDetKpts",
        inputs=[kpts_anchor_first, indices_expanded],
        outputs=[det_kpts],
        attrs={"batch_dims": 1},
    )

    onnx_graph.outputs = [
        op_outputs[0],
        op_outputs[1],
        op_outputs[2],
        op_outputs[3],
        det_kpts,
    ]
