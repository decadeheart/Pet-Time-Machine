# 代码、模型和演示素材

## 原创部分

本仓库原创应用代码、脚本、配乐合成程序及文档文字采用 [Apache License 2.0](LICENSE)。保留 [NOTICE](NOTICE)。开源的是本地应用。模型及各自许可独立于应用代码，用户安装时直接从相应来源获取文件。

## 模型与依赖

| 组件 | 用途及适用说明 |
|---|---|
| [FLUX.2 Klein 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) | 用于幼年照和舞蹈首帧。该 4B 版本的模型卡列明 Apache 2.0，安装时一并下载其 LICENSE.md。 |
| [LTX-Video 2B distilled 0.9.8](https://huggingface.co/Lightricks/LTX-Video/tree/8984fa25007f376c1a299016d0957a37a2f797bb) | 用于舞蹈动作。请阅读 [随附的完整许可](web/LTX-Video-Open-Weights-License-0.X.txt)，特别是第 2、3、4 节和附件 A。使用者必须遵守用途限制。对年收入达到 1,000 万美元的主体，许可另设商业许可安排。托管或再分发模型前请核对适用条件及需要传递的条款。 |
| [T5 XXL FP16](https://huggingface.co/comfyanonymous/flux_text_encoders/tree/6af2a98e3f615bdfa612fbd85da93d1ed5f69ef5) | 仅在准备视频提示词缓存时需要。请核对该转换权重的来源和许可，勿将本项目的代码许可套用于权重。 |
| [YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet)、[NanoDet](https://github.com/opencv/opencv_zoo/tree/main/models/object_detection_nanodet) | OpenCV Zoo 的人脸与目标检测模型，各目录提供模型许可。 |
| [Torchvision 模型](https://docs.pytorch.org/vision/stable/models.html) | MobileNet V3 Small 用于分类，DeepLabV3 MobileNet V3 Large 用于宠物区域和颜色分析。预训练权重可能另有适用条件。 |
| [PyTorch](https://pytorch.org/)、[Diffusers](https://github.com/huggingface/diffusers)、[Transformers](https://github.com/huggingface/transformers)、[PyAV](https://pyav.org/)、[Pillow](https://python-pillow.org/) 等 | 安装时下载的依赖分别适用上游许可。编码涉及 FFmpeg、H.264 和 AAC，重新打包二进制依赖或开展商业分发时请另行核对。 |

固定版本和 SHA-256 见 [模型清单](tools/models.json)、[检测模型](cuda/guard_assets.py) 和 [Python 依赖](requirements.txt)。程序使用本机已安装字体绘制 AI 提示，仓库不含字体文件。请保留原模型和依赖的版权及归属信息。

## 样片、品牌和用户内容

- `web/cat.jpg`、`web/dog.jpg`、`web/dance-poster.jpg`、`web/demo-dog.mp4`、`web/dance-preview.js` 中的视频数据，以及 `docs/images/` 为项目示例和界面演示。原照也是 AI 示意图，预制样片与用户上传的照片无关。样片中的 AI4Network 标识说明其生成来源。
- 上述项目演示素材可随本项目及其衍生版本原样保留用于运行演示和说明功能。请保留 AI 标识。该说明不授予商标权，也不表示作者或模型提供方为任何衍生服务背书。独立使用项目名称、爪印标识或素材进行其他品牌宣传前请取得相应授权。
- 仅使用自己有权处理的照片。输出可能改变花纹、颜色、四肢和动作。请在分享时清楚标明 AI 生成，遵守上游协议及发布平台要求。不要把他人的照片、相册、工作目录或下载后的模型放进仓库。
