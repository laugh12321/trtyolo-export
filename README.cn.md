<div align="center">
  <a href="https://github.com/laugh12321/trtyolo-export">
    <img src="https://github.com/laugh12321/TensorRT-YOLO/raw/main/assets/logo.png" alt="TensorRT-YOLO" width="520">
  </a>

  <p><a href="https://github.com/laugh12321/TensorRT-YOLO">TensorRT-YOLO</a> 官方 <strong>ONNX 模型转换工具</strong>。</p>
  <p>一条命令完成 YOLO 系列 ONNX 输出结构适配与 TensorRT 插件集成，覆盖检测、分割、姿态估计、旋转框与分类任务。</p>

  <p>
    <a href="https://pypi.org/project/trtyolo-export/"><img src="https://img.shields.io/pypi/v/trtyolo-export?style=flat-square&color=0074d8&logo=pypi&logoColor=white&label=pypi" alt="PyPI version"></a>
    <a href="https://github.com/laugh12321/TensorRT-YOLO"><img src="https://img.shields.io/github/stars/laugh12321/TensorRT-YOLO?style=flat-square&color=B88718&logo=github&label=stars" alt="GitHub stars"></a>
    <img src="https://img.shields.io/badge/Python-3.8%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.8+">
    <img src="https://img.shields.io/badge/ONNX-Graph-005CED?style=flat-square&logo=onnx&logoColor=white" alt="ONNX">
    <img src="https://img.shields.io/badge/NVIDIA-TensorRT-76B900?style=flat-square&logo=nvidia&logoColor=white" alt="NVIDIA TensorRT">
    <img src="https://img.shields.io/badge/Linux-Windows-2496ED?style=flat-square&logo=linux&logoColor=white" alt="Linux and Windows">
  </p>

  <p>
    <a href="#核心特性">核心特性</a> ·
    <a href="#快速开始">快速开始</a> ·
    <a href="#参数说明">参数说明</a> ·
    <a href="#转换结构">转换结构</a> ·
    <a href="#模型支持列表">模型支持列表</a> ·
    <a href="#常见问题">常见问题</a>
  </p>
  <p><a href="README.md">English</a> · 中文 · <a href="LICENSE">GPL-3.0</a></p>
</div>

## 核心特性

- **全面兼容**：支持 YOLOv3 至 YOLO26，以及 YOLO-World、YOLOE、YOLO-Master 等模型家族导出的 ONNX 图，覆盖检测、分割、姿态估计、旋转框与图像分类，详见[模型支持列表](#模型支持列表)。
- **插件内置**：自动集成 TensorRT 官方与自定义 NMS 插件；添加 `--pro` 可导出面向 TensorRT-YOLO Pro 的 `EfficientNMS_TRT` v3 插件（分割模型同时集成 `EfficientMask_TRT`）。
- **动态 batch 支持**：覆盖各任务动态 batch 导出，分割模型在固定输入分辨率（`imgsz`）前提下同样支持动态 batch。
- **简洁 CLI**：自动识别 ONNX 模型结构，支持目标 opset 转换、阈值与最大检测数配置及可选 `onnxslim` 简化。

## 快速开始

依次完成安装、ONNX 转换和 TensorRT 引擎构建。

<details>
<summary><strong>1. 安装 trtyolo-export</strong></summary>

依赖 Python ≥ 3.8，推荐直接通过 pip 安装：

```bash
pip install trtyolo-export
```

验证安装结果：

```bash
trtyolo-export --version
trtyolo-export --help
```

在 Python 中查看版本：

```bash
python -c "import trtyolo_export; print(trtyolo_export.__version__)"
```

</details>

<details>
<summary><strong>2. 转换 ONNX 模型</strong></summary>

```bash
# 转换一个基础 ONNX 模型（社区版）
trtyolo-export -i yolov8s.onnx -o output/yolov8s-trtyolo.onnx

# 导出为 TensorRT-YOLO Pro 格式（EfficientNMS_TRT v3 / EfficientMask_TRT）
trtyolo-export -i yolo11n.onnx -o output/yolo11n-pro.onnx --pro

# 指定目标 opset 版本
trtyolo-export -i yolov10s.onnx -o output/yolov10s-trtyolo.onnx --opset 12

# 调整 TensorRT NMS 插件参数
trtyolo-export -i yolo11n-obb.onnx -o output/yolo11n-obb-trtyolo.onnx --max-dets 100 --iou-thres 0.45 --conf-thres 0.25

# 使用 onnxslim 简化转换后的 ONNX
trtyolo-export -i yolo12n-seg.onnx -o output/yolo12n-seg-trtyolo.onnx -s

# 安静模式下转换
trtyolo-export --quiet -i model.onnx -o output/model-trtyolo.onnx

# 避免覆写源文件
# 如果 -o 与 -i 相同，输出会自动改名为 yolo11n-pose-trtyolo.onnx
trtyolo-export -i yolo11n-pose.onnx -o yolo11n-pose.onnx
```

</details>

<details>
<summary><strong>3. 构建 TensorRT 引擎</strong></summary>

使用 `trtexec` 将转换后的 ONNX 构建为 TensorRT 引擎：

```bash
# 静态 batch（社区版 Detect）
trtexec --onnx=model.onnx --saveEngine=model.engine --fp16

# 动态 batch（社区版 Detect）
trtexec --onnx=model.onnx --saveEngine=model.engine \
  --minShapes=images:1x3x640x640 \
  --optShapes=images:4x3x640x640 \
  --maxShapes=images:8x3x640x640 \
  --fp16

# 社区版 Segment / Pose / OBB，或任何使用 --pro 导出的模型（含分割）
# 需加载 TensorRT-YOLO 编译生成的 custom_plugins
trtexec --onnx=yolov8n-obb.onnx --saveEngine=yolov8n-obb.engine --fp16 \
  --staticPlugins=/your/tensorrt-yolo/install/dir/lib/libcustom_plugins.so \
  --setPluginsToSerialize=/your/tensorrt-yolo/install/dir/lib/libcustom_plugins.so

# Windows DLL（动态 batch）
trtexec --onnx=yolo11n-obb.onnx --saveEngine=yolo11n-obb.engine --fp16 \
  --minShapes=images:1x3x640x640 \
  --optShapes=images:4x3x640x640 \
  --maxShapes=images:8x3x640x640 \
  --staticPlugins=/your/tensorrt-yolo/install/dir/lib/custom_plugins.dll \
  --setPluginsToSerialize=/your/tensorrt-yolo/install/dir/lib/custom_plugins.dll
```

</details>

<details>
<summary><strong>从源码构建</strong></summary>

```bash
git clone https://github.com/laugh12321/trtyolo-export.git
cd trtyolo-export

pip install build
python -m build
pip install dist/*.whl
```

</details>

## 参数说明

<div align="center">

| 参数 | 说明 | 默认值 | 适用场景 |
|---|---|---|---|
| `--version` | 显示当前安装包版本并退出 | - | 确认当前环境中的 CLI 版本 |
| `--verbose, --quiet` | 显示或关闭转换过程日志 | `--verbose` | 控制命令行日志输出 |
| `-i, --input` | 输入 ONNX 文件路径 | - | **必需**；输入必须是已存在的 `.onnx` 文件 |
| `-o, --output` | 输出 ONNX 文件路径 | - | **必需**；须以 `.onnx` 结尾，与 `-i` 相同时自动追加 `-trtyolo` |
| `--opset` | 目标 ONNX opset 版本 | 保持输入模型 opset | 保存前转换到指定 opset |
| `--max-dets` | 最大检测框数量 | `100` | 控制追加 TensorRT NMS 插件后的输出大小 |
| `--conf-thres` | 置信度阈值 | `0.25` | 用于插件后处理和无 NMS 后处理输出 |
| `--iou-thres` | IoU 阈值 | `0.45` | 用于追加 TensorRT NMS 插件时的重叠抑制 |
| `-s, --simplify` | 转换后执行 `onnxslim` 简化 | `False` | 在图转换后压缩 ONNX 结构 |
| `--pro` | 导出为 TensorRT-YOLO Pro 格式（`EfficientNMS_TRT` v3 / `EfficientMask_TRT`） | `False` | 面向 TensorRT-YOLO Pro 时开启；构建引擎时需加载 `custom_plugins` |

</div>

> [!NOTE]
> - `trtyolo-export` 的输入必须是已导出的 ONNX 文件，不直接从 `.pt`、`.pth`、`.pdmodel` 或 `.pdiparams` 导出模型。
> - 分割模型在固定输入分辨率（`imgsz`）的前提下支持动态 batch 导出。
> - 开启 `--pro` 后，Detect / Pose / Segment / OBB 模型会统一写入自定义 `EfficientNMS_TRT` v3（`plugin_version="3"`），Segment 模型（含无 NMS 分割模型）还会写入自定义 `EfficientMask_TRT`（`plugin_version="1"`），构建引擎时需加载 `libcustom_plugins.so` / `custom_plugins.dll`；Classify 与其余无 NMS 模型保持透传不变。
> - 官方仓库如 [YOLOv6](https://github.com/meituan/YOLOv6/tree/main/deploy/ONNX#tensorrt-backend-tensorrt-version-800)、[YOLOv7](https://github.com/WongKinYiu/yolov7#export)、[YOLOv9](https://github.com/WongKinYiu/yolov9/issues/130#issue-2162045461) 已提供带 `EfficientNMS_TRT` v1 插件的导出方式；如官方结果已满足社区版部署需求，通常无需额外转换。

## 转换结构

转换后的 ONNX 模型针对 TensorRT 推理进行了输出适配，并集成了各任务所需插件：

<div align="center">
  <img src="https://github.com/laugh12321/TensorRT-YOLO/raw/main/assets/model-banner.png" alt="各 YOLO 任务转换后的 ONNX 模型结构" width="100%" style="display:block;margin:0 auto;">
</div>

<a id="support-models"></a>

## 模型支持列表

<div align="center">

| YOLO 系列 | 来源仓库 | Detect | Segment | Classify | Pose | OBB |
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

- `✅`：`trtyolo-export` 可转换且可推理。
- `🟢`：上游或仓库自带导出路径可直接用于推理。
- `-`：上游未提供该任务。
- `❎`：暂不支持。

## 常见问题

<details>
<summary><strong>1. 为什么有些模型需要参考官方导出教程？</strong></summary>

YOLOv6、YOLOv7、YOLOv9 等官方仓库已提供带 EfficientNMS 插件的 ONNX 导出功能。如果官方导出结果已满足部署需求，通常不需要额外执行转换步骤。

</details>

<details>
<summary><strong>2. 哪些转换参数最值得优先调整？</strong></summary>

- `--max-dets`：限制追加 TensorRT NMS 插件后的最终检测框数量。
- `--conf-thres`：过滤插件输出和无 NMS 输出中的低置信度预测。
- `--iou-thres`：控制追加 TensorRT NMS 插件时的重叠抑制强度。
- `-s, --simplify`：执行 `onnxslim`；若下游工具链对模型较敏感，可先关闭重试。
- `--opset`：仅在下游运行时要求特定 ONNX opset 版本时显式指定。
- `--pro`：启用面向 TensorRT-YOLO Pro 的 `EfficientNMS_TRT` v3 及分割模型 `EfficientMask_TRT` 插件。

</details>

<details>
<summary><strong>3. 转换过程中遇到错误怎么办？</strong></summary>

- 确认当前 Python 环境中已安装正确版本的依赖库。
- 检查输入 ONNX 文件路径是否存在，以及输出路径是否以 `.onnx` 结尾。
- 确认导出的 ONNX 图结构在[模型支持列表](#模型支持列表)中。
- 若 opset 转换失败，请去掉 `--opset` 后重试，或选择兼容的 opset 版本。
- 对于做过自定义修改的模型头，请确保导出图仍匹配当前工具支持的转换模式。

</details>
