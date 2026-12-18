# 宠物时光机 · Pet Time Machine

**[在线试用宠物时光机](https://www.ai4network.xyz/pet/)** · **[下载 Windows 本地版](https://github.com/decadeheart/Pet-Time-Machine/releases/download/v0.1.1/Pet-Time-Machine-v0.1.1.zip)** · **[我的 Vibe Coding 作品集](https://decadeheart.github.io/vibe/)**

![宠物时光机，一张照片让它跳支舞](docs/images/banner.jpg)

用一张猫咪或狗狗的照片，做一段 **5 秒舞蹈短片**，或看看 AI 想象中它 **1、2、5 个月**时的样子。本地版在自己的电脑上运行，无需登录、API 密钥或按次付费。模型装好后可以离线使用。

[中文安装与排错](docs/安装与排错.md) · [图解第一条作品](docs/第一条作品.md) · [版本记录](CHANGELOG.md) · [代码与模型许可](THIRD_PARTY.md)

<p align="center"><img src="docs/images/dance.gif" width="548" alt="橘猫和金毛的 AI 舞蹈动图，原视频长五秒"></p>

图中两只动物是项目的 AI 示例。动图压缩了帧率，实际导出为 540 × 960、30 帧/秒的 MP4。点「配乐版」试听，选「无声版」可得到没有音轨的同一段画面，方便自己剪辑。两份都能保存，只做一次推理。

## 选一种用法

| 想做什么 | 打开哪里 | 需要什么 |
|---|---|---|
| 先看看预制作品 | 解压后双击 `样片体验.bat` | Windows、WSL 2、Ubuntu 24.04。无需独显，首次联网安装少量依赖。只能看内置猫狗样片。 |
| 在自己电脑上生成 | 双击 `环境检查.bat`，再运行下面的安装步骤 | 兼容的 NVIDIA 显卡、足够的内存和硬盘空间。没有内置广告或每日次数限制，一次处理一个任务。 |
| 只有手机也想试试自己的照片 | [打开在线试用站](https://www.ai4network.xyz/pet/) | 单独运营的网络服务。有次数限制和等待广告，照片会传往服务器。请先阅读站内隐私说明。 |

本地版不会在电脑配置不够时切换到在线生成。使用自己的显卡仍有硬件、电力和首次下载成本。

## Windows 快速开始

> **v0.1.0 安装中断了？** 把 [v0.1.1 预览版 ZIP](https://github.com/decadeheart/Pet-Time-Machine/releases/download/v0.1.1/Pet-Time-Machine-v0.1.1.zip) 解压到新文件夹，双击里面的 **一键安装.bat**。沿用原来的 Ubuntu 用户和运行目录即可复用已安装的匹配依赖和校验通过的模型。旧版 pip 的临时下载可能需要重下。[查看恢复说明](docs/安装与排错.md#旧版安装失败怎么办)

本地版面向 **Windows x86-64 + WSL 2 + Ubuntu 24.04**，完整版需要支持原生 BF16 的 NVIDIA 显卡、兼容 CUDA 13 的 Windows 驱动。开发机用的是 RTX 4080 SUPER 16 GB。其他显卡的速度与可用性需实测。

1. 下载 [v0.1.1 预览版 ZIP](https://github.com/decadeheart/Pet-Time-Machine/releases/download/v0.1.1/Pet-Time-Machine-v0.1.1.zip)，完整解压到本机文件夹，双击 `先看这里.html` 可阅读离线图解。不要直接在压缩包中运行。
2. 如果没有 WSL，请先按 [安装指南](docs/安装与排错.md) 安装 Ubuntu 24.04，完成首次用户设置。
3. 双击 **环境检查.bat**。首次完整下载约 36 GB，建议给 WSL 所在的 Windows 磁盘预留 60 GiB。建议 Ubuntu 可用内存与交换空间合计至少 26 GiB。
4. 阅读 [模型许可和来源](THIRD_PARTY.md)，双击 **一键安装.bat**。首次安装需要访问 PyPI、Hugging Face 和 PyTorch。断网时会自动重试，若安装已退出，恢复网络后再运行同一脚本即可尝试续传依赖和大模型。
5. 双击 **启动宠物时光机.bat**，保留终端窗口。浏览器未自动打开时访问 [本机页面](http://127.0.0.1:7860/)。检查左上角显示「本机生成」，再选照片。
6. 在终端按 Ctrl+C 退出。下次直接运行启动脚本。

![完整版的桌面首页和本机生成入口](docs/images/full.png)

## 拍什么照片更合适

- 画面中只放一只猫或狗，露出眼睛和毛色分界，避开人物、证件与杂乱遮挡。照片只拍到脸时，模型需要补全身体和尾巴。
- 跳舞时毛色、动作和脚掌可能有变化。幼年照是 AI 想象，无法证明宠物小时候的真实长相。
- 仅处理自己有权使用的照片。请保留 AI 标识，公开分享时说明内容由 AI 生成。

## 照片会去哪里

浏览器在本机缩放并重绘图片。点击生成后，压缩图送到本机回环服务。应用不主动将照片写入素材目录，生成队列使用内存。收藏会把作品及所用照片保存在当前浏览器。不要把端口映射到公网。浏览器站点数据按来源隔离，其他占用同一地址和端口的应用可能访问原有收藏。公用电脑请使用独立浏览器配置并及时清理。

## 开发与贡献

- `web/` 为原生中文网页和内置演示，`web/silent.js` 在浏览器内生成无声副本。
- `local_server.py` 只监听 127.0.0.1，提供本机网页、任务和取消接口。
- `engine.py` 与 `cuda/` 包含检测、FLUX.2 Klein 4B 幼年照及舞蹈站姿、LTX-Video 动作、毛色调整、配乐与导出。
- `tools/` 负责环境、模型和提示词缓存。权重不放入本仓库。

欢迎提交硬件实测结果和问题复现步骤。请参考 [贡献指南](CONTRIBUTING.md)，不要在公开问题中上传私人照片或粘贴本机的完整日志。

## 许可

原创代码使用 [Apache-2.0](LICENSE)。模型、示例媒体、标识和第三方组件的适用条件见 [THIRD_PARTY.md](THIRD_PARTY.md)。使用视频功能前请阅读 [LTX-Video 的许可全文](web/LTX-Video-Open-Weights-License-0.X.txt)。
