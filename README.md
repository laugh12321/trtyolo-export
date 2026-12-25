<div align="center">
  <a href="https://github.com/laugh12321/trtyolo-export">
    <img src="https://github.com/laugh12321/TensorRT-YOLO/raw/main/assets/logo.png" alt="TensorRT-YOLO" width="520">
  </a>

  <p>Official <strong>ONNX conversion tool</strong> for <a href="https://github.com/laugh12321/TensorRT-YOLO">TensorRT-YOLO</a>.</p>
  <p>Adapts exported YOLO-family ONNX graphs and attaches TensorRT plugins for Detect, Segment, Pose, OBB, and Classify with a single CLI command.</p>

  <p>
    <a href="https://pypi.org/project/trtyolo-export/"><img src="https://img.shields.io/pypi/v/trtyolo-export?style=flat-square&color=0074d8&logo=pypi&logoColor=white&label=pypi" alt="PyPI version"></a>
    <a href="https://github.com/laugh12321/TensorRT-YOLO"><img src="https://img.shields.io/github/stars/laugh12321/TensorRT-YOLO?style=flat-square&color=B88718&logo=github&label=stars" alt="GitHub stars"></a>
    <img src="https://img.shields.io/badge/Python-3.8%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.8+">
    <img src="https://img.shields.io/badge/ONNX-Graph-005CED?style=flat-square&logo=onnx&logoColor=white" alt="ONNX">
    <img src="https://img.shields.io/badge/NVIDIA-TensorRT-76B900?style=flat-square&logo=nvidia&logoColor=white" alt="NVIDIA TensorRT">
    <img src="https://img.shields.io/badge/Linux-Windows-2496ED?style=flat-square&logo=linux&logoColor=white" alt="Linux and Windows">
  </p>

  <p>
    <a href="#key-features">Key features</a> ·
    <a href="#quick-start">Quick start</a> ·
    <a href="#parameters">Parameters</a> ·
    <a href="#conversion-structure">Conversion structure</a> ·
    <a href="#model-support-list">Model support list</a> ·
    <a href="#faq">FAQ</a>
  </p>
  <p>English · <a href="README.cn.md">中文</a> · <a href="LICENSE">GPL-3.0</a></p>
</div>

## Key features

- **Broad model coverage**: supports exported ONNX graphs from YOLOv3 through YOLO26, plus YOLO-World, YOLOE, and YOLO-Master across Detect, Segment, Pose, OBB, and Classify. See [Model support list](#model-support-list).
- **Pre-integrated TensorRT plugins**: attaches official and custom TensorRT NMS plugins automatically, with `--pro` selecting `EfficientNMS_TRT` v3 (and `EfficientMask_TRT` for Segment models) for TensorRT-YOLO Pro.
- **Dynamic batch support**: supports dynamic-batch exports across tasks, including Segmentation models with fixed input spatial dimensions (`imgsz`).
- **Simple CLI workflow**: automatically detects the graph pattern and offers target opset conversion, threshold tuning, max detections, and optional `onnxslim` simplification.

## Quick start

Install `trtyolo-export`, convert an exported ONNX model, and build the TensorRT engine.

<details>
<summary><strong>1. Install trtyolo-export</strong></summary>

Requires Python ≥ 3.8. Install from PyPI:

```bash
pip install trtyolo-export
```

Verify the installation:

```bash
trtyolo-export --version
trtyolo-export --help
```

Or query the version from Python:

```bash
python -c "import trtyolo_export; print(trtyolo_export.__version__)"
```

</details>

<details>
<summary><strong>2. Convert ONNX</strong></summary>

```bash
# Convert a standard ONNX model (Community Edition)
trtyolo-export -i yolov8s.onnx -o output/yolov8s-trtyolo.onnx

# Export for TensorRT-YOLO Pro (EfficientNMS_TRT v3 / EfficientMask_TRT)
trtyolo-export -i yolo11n.onnx -o output/yolo11n-pro.onnx --pro

# Convert with a target opset
trtyolo-export -i yolov10s.onnx -o output/yolov10s-trtyolo.onnx --opset 12

# Tune TensorRT NMS plugin parameters
trtyolo-export -i yolo11n-obb.onnx -o output/yolo11n-obb-trtyolo.onnx --max-dets 100 --iou-thres 0.45 --conf-thres 0.25

# Simplify the converted ONNX with onnxslim
trtyolo-export -i yolo12n-seg.onnx -o output/yolo12n-seg-trtyolo.onnx -s

# Convert quietly
trtyolo-export --quiet -i model.onnx -o output/model-trtyolo.onnx

# Avoid overwriting the source file
# If -o matches -i, the output is automatically renamed to yolo11n-pose-trtyolo.onnx
trtyolo-export -i yolo11n-pose.onnx -o yolo11n-pose.onnx
```

</details>

<details>
<summary><strong>3. Build a TensorRT engine</strong></summary>

Build the converted ONNX graph into a TensorRT engine with `trtexec`:

```bash
# Static batch (Community Detect)
trtexec --onnx=model.onnx --saveEngine=model.engine --fp16

# Dynamic batch (Community Detect)
trtexec --onnx=model.onnx --saveEngine=model.engine \
  --minShapes=images:1x3x640x640 \
  --optShapes=images:4x3x640x640 \
  --maxShapes=images:8x3x640x640 \
  --fp16

# Segment / Pose / OBB (Community) or any model exported with --pro (including Segment)
# Requires loading custom_plugins compiled by TensorRT-YOLO
trtexec --onnx=yolov8n-obb.onnx --saveEngine=yolov8n-obb.engine --fp16 \
  --staticPlugins=/your/tensorrt-yolo/install/dir/lib/libcustom_plugins.so \
  --setPluginsToSerialize=/your/tensorrt-yolo/install/dir/lib/libcustom_plugins.so

# Windows DLL with dynamic batch
trtexec --onnx=yolo11n-obb.onnx --saveEngine=yolo11n-obb.engine --fp16 \
  --minShapes=images:1x3x640x640 \
  --optShapes=images:4x3x640x640 \
  --maxShapes=images:8x3x640x640 \
  --staticPlugins=/your/tensorrt-yolo/install/dir/lib/custom_plugins.dll \
  --setPluginsToSerialize=/your/tensorrt-yolo/install/dir/lib/custom_plugins.dll
```

</details>

<details>
<summary><strong>Build from source</strong></summary>

```bash
git clone https://github.com/laugh12321/trtyolo-export.git
cd trtyolo-export

pip install build
python -m build
pip install dist/*.whl
```

</details>

## Parameters

<div align="center">

| Parameter | Description | Default | Notes |
|---|---|---|---|
| `--version` | Show the installed package version and exit | - | Verify the CLI version |
| `--verbose, --quiet` | Show or hide conversion progress logs | `--verbose` | Control CLI logging verbosity |
| `-i, --input` | Source ONNX file path | - | **Required**; must be an existing `.onnx` file |
| `-o, --output` | Converted ONNX output path | - | **Required**; must end with `.onnx`; appends `-trtyolo` if it matches `-i` |
| `--opset` | Target ONNX opset version | Preserve source | Convert opset before saving |
| `--max-dets` | Maximum detections | `100` | Controls output size for TensorRT NMS plugins |
| `--conf-thres` | Confidence threshold | `0.25` | Used by plugin-based and NMS-free outputs |
| `--iou-thres` | IoU threshold | `0.45` | Used when appending TensorRT NMS plugins |
| `-s, --simplify` | Run `onnxslim` after conversion | `False` | Slim the converted ONNX graph |
| `--pro` | Export for TensorRT-YOLO Pro (`EfficientNMS_TRT` v3 / `EfficientMask_TRT`) | `False` | Requires loading `custom_plugins` when building the engine |

</div>

> [!NOTE]
> - `trtyolo-export` only converts already-exported ONNX files; it does not export directly from `.pt`, `.pth`, `.pdmodel`, or `.pdiparams`.
> - Segmentation models support dynamic-batch export when input spatial dimensions (`imgsz`) are fixed.
> - With `--pro`, Detect / Pose / Segment / OBB models emit custom `EfficientNMS_TRT` v3 (`plugin_version="3"`), and Segment models (including NMS-free segment models) also emit custom `EfficientMask_TRT` (`plugin_version="1"`), both requiring `libcustom_plugins.so` / `custom_plugins.dll` during engine construction; Classify and other NMS-free models pass through unchanged.
> - Official repositories such as [YOLOv6](https://github.com/meituan/YOLOv6/tree/main/deploy/ONNX#tensorrt-backend-tensorrt-version-800), [YOLOv7](https://github.com/WongKinYiu/yolov7#export), and [YOLOv9](https://github.com/WongKinYiu/yolov9/issues/130#issue-2162045461) already provide ONNX export with `EfficientNMS_TRT` v1 plugins. If those outputs already meet your Community Edition needs, an extra conversion step may be unnecessary.

## Conversion structure

The converted ONNX graphs are adapted for TensorRT inference and integrate the corresponding plugins across tasks:

<div align="center">
  <img src="https://github.com/laugh12321/TensorRT-YOLO/raw/main/assets/model-banner.png" alt="Converted ONNX model structures across YOLO tasks" width="100%" style="display:block;margin:0 auto;">
</div>

<a id="support-models"></a>

## Model support list

<div align="center">

| YOLO Series | Source Repo | Detect | Segment | Classify | Pose | OBB |
|---|---|---|---|---|---|---|
| YOLOv3 | [ultralytics/yolov3](https://github.com/ultralytics/yolov3) | ✅ | ✅ | ✅ | - | - |
| YOLOv3 | [ultralytics/ultralytics](https://github.com/ultralytics/ultralytics) | ✅ | - | - | - | - |
| YOLOv5 | [ultralytics/yolov5](https://github.com/ultralytics/yolov5) | ✅ | ✅ | ✅ | - | - |
| YOLOv5 | [ultralytics/ultralytics](https://github.com/ultralytics/ultralytics) | ✅ | - | - | - | - |
| YOLOv6 | [meituan/YOLOv6](https://github.com/meituan/YOLOv6) | 🟢 | - | - | - | - |
| YOLOv6 | [ultralytics/ultralytics](https://github.com/ultralytics/ultralytics) | ✅ | - | - | - | - |
| YOLOv7 | [WongKinYiu/yolov7](https://github.com/WongKinYiu/yolov7) | 🟢 | - | - | - | - |
| YOLOv8 | [ultralytics/ultralytics](https://github.com/ultralytics/ultralytics) | ✅ | ✅ | ✅ | ✅ | ✅ |
| YOLOv9 | [WongKinYiu/yolov9](https://github.com/WongKinYiu/yolov9) | 🟢 | ✅ | - | - | - |
| YOLOv9 | [ultralytics/ultralytics](https://github.com/ultralytics/ultralytics) | ✅ | ✅ | - | - | - |
| YOLOv10 | [THU-MIG/yolov10](https://github.com/THU-MIG/yolov10) | ✅ | - | - | - | - |
| YOLOv10 | [ultralytics/ultralytics](https://github.com/ultralytics/ultralytics) | ✅ | - | - | - | - |
| YOLO11 | [ultralytics/ultralytics](https://github.com/ultralytics/ultralytics) | ✅ | ✅ | ✅ | ✅ | ✅ |
| YOLO12 | [sunsmarterjie/yolov12](https://github.com/sunsmarterjie/yolov12) | ✅ | ✅ | ✅ | - | - |
| YOLO12 | [ultralytics/ultralytics](https://github.com/ultralytics/ultralytics) | ✅ | ✅ | ✅ | ✅ | ✅ |
| YOLO13 | [iMoonLab/yolov13](https://github.com/iMoonLab/yolov13) | ✅ | - | - | - | - |
| YOLO26 | [ultralytics/ultralytics](https://github.com/ultralytics/ultralytics) | ✅ | ✅ | ✅ | ✅ | ✅ |
| YOLO-World | [ultralytics/ultralytics](https://github.com/ultralytics/ultralytics) | ✅ | - | - | - | - |
| YOLOE | [THU-MIG/yoloe](https://github.com/THU-MIG/yoloe) | ✅ | ✅ | - | - | - |
| YOLOE | [ultralytics/ultralytics](https://github.com/ultralytics/ultralytics) | ✅ | ✅ | - | - | - |
| YOLO-Master | [isLinXu/YOLO-Master](https://github.com/isLinXu/YOLO-Master) | ✅ | ✅ | ✅ | - | - |

</div>

- `✅`: supported by `trtyolo-export` and ready for inference.
- `🟢`: upstream export path can be used directly for inference.
- `-`: task not provided by upstream.
- `❎`: not supported.

## FAQ

<details>
<summary><strong>1. Why do some models refer to official export tutorials?</strong></summary>

Official repositories for YOLOv6, YOLOv7, and YOLOv9 already provide ONNX export with EfficientNMS plugins. If those outputs satisfy your deployment requirements, an extra conversion step may not be necessary.

</details>

<details>
<summary><strong>2. Which conversion parameters should be adjusted first?</strong></summary>

- `--max-dets`: limits the number of final detections produced by appended TensorRT NMS plugins.
- `--conf-thres`: filters low-confidence predictions in plugin-based and NMS-free outputs.
- `--iou-thres`: controls overlap suppression when TensorRT NMS plugins are appended.
- `-s, --simplify`: runs `onnxslim`; if your downstream toolchain is sensitive, retry without it.
- `--opset`: only needed when your downstream runtime requires a specific ONNX opset version.
- `--pro`: enables `EfficientNMS_TRT` v3 (and `EfficientMask_TRT` for Segment models) for TensorRT-YOLO Pro.

</details>

<details>
<summary><strong>3. What to check if conversion fails?</strong></summary>

- Confirm that the required dependencies are installed in the active Python environment.
- Verify that the input ONNX file exists and the output path ends with `.onnx`.
- Check that the exported ONNX graph belongs to a supported model family in [Model support list](#model-support-list).
- If opset conversion fails, retry without `--opset` or choose a compatible opset version.
- For custom-modified heads, make sure the exported graph still matches one of the supported patterns.

</details>
