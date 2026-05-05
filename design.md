# IOPaint Pod 设计文档

## 1. 项目概述
`iopaint_pod` 是一个基于 FastAPI 构建的图像处理服务，集成了 `IOPaint` (主要使用 LaMa 模型)、`Qwen2.5-VL` (多模态大模型) 以及 `NSFW` 检测能力。该服务旨在提供一个可容器化部署的高性能 API，适用于图像修复、视觉问答及内容安全审核场景。

## 2. 核心功能
- **图像修复 (`/inpaint`)**:
  - **功能**: 去除图像中的对象或修复损坏区域。
  - **输入**: 原始图像 (`image`) 和 掩码图像 (`mask`)。
  - **模型**: LaMa (通过 `iopaint` 库调用)。
  - **输出**: 修复后的 JPEG 图像。
- **视觉大模型 (`/vlm`)**:
  - **功能**: 针对图片内容进行智能问答或描述。
  - **输入**: 图像 (`image`) 和 文本提示 (`text`)。
  - **模型**: Qwen2.5-VL-7B-Instruct (使用 4-bit 量化以优化显存)。
  - **输出**: JSON 格式的文本响应。
- **NSFW 检测 (`/nsfw`)**:
  - **功能**: 检测图像是否包含不适宜内容。
  - **输入**: 图像 (`image`)。
  - **模型**: `viddexa/nsfw-detection-2-mini`。
  - **分类**: 5 类（`normal`, `drawing`, `sexy`, `porn`, `hentai`）。
  - **输出**: 各类别的置信度得分。
- **服务鉴权**:
  - **机制**: 中间件校验 `X-API-Key` 请求头或 `Bearer` 令牌。
  - **配置**: 通过环境变量 `api_key` 设置。

## 3. 技术栈
- **后端框架**: FastAPI, Uvicorn
- **包管理工具**: `uv` (用于依赖管理、虚拟环境和快速构建)
- **模型推理**:
  - `transformers`, `torch` (NSFW & VLM)
  - `iopaint` (LaMa)
  - `bitsandbytes` (量化加速)
- **图像处理**: OpenCV (headless), Pillow, NumPy
- **基础环境**: Python 3.10-slim, CUDA (可选)

## 4. 部署与环境配置
### 4.1 环境变量
- `api_key`: 服务访问密钥。
- `USE_GPU`: 是否启用 GPU 加速 (`true`/`false`)。
- `PORT`: 服务运行端口（默认 7860，适配 Hugging Face Spaces）。

### 4.2 Docker 优化
- **基础镜像**: 使用 `python:3.10-slim` 减小体积。
- **预下载**: 在构建阶段通过 `RUN` 指令预下载 LaMa 模型和 NSFW 模型，确保存储镜像即包含权重，提升容器启动速度。
- **系统依赖**: 安装 `libgl1` 等 OpenCV 运行必需的系统库。

## 5. 目录结构
- `sources/api.py`: 核心业务逻辑，包含模型懒加载机制和 API 路由。
- `Dockerfile`: 生产环境构建脚本，优化了模型缓存。
- `docker/`: 备用 Docker 配置。
- `.github/workflows/`: 自动化 CI/CD 流水线。

## 6. 待办事项 / 后续计划
- [x] 集成 NSFW 检测接口。
- [ ] 优化 `/inpaint` 接口，可选集成 NSFW 自动拦截功能。
- [ ] 增加模型热切换/卸载机制以节省显存。
- [ ] 完善多并发请求下的模型调度优化。
- [ ] 编写自动化测试脚本覆盖核心 API。
