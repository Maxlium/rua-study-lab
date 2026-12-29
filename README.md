# RUA Study Lab: ORA & Fast-RUA 仿真实战、算法拆解与学习笔记

本仓库记录了在 **Linux + 双 RTX 4090（2×24 GB）** 工作站上，系统学习与实验两大主流开源 **RUA（Robot-Use Agent）** 框架——[**ORA (`fast-rua/ORA`)**](https://github.com/fast-rua/ORA) 与 [**Fast-RUA (`roboterax/Fast-RUA`, arXiv:2612.06021)**](https://github.com/roboterax/Fast-RUA)——的完整仿真复现实验、环境隔离方案、算法源码笔记与可视化成果。

> **在线/本地成果展示首页**：直接用浏览器打开 [**`docs/index.html`**](docs/index.html)（已适配 GitHub Pages，零外部 CDN 依赖，可离线浏览与分享）。

---

## 核心实验结果一览（同任务 `libero_goal/0`：`Open the middle layer of the drawer`）

| 方案 | 模型与部署方式 | 是否成功 | 总耗时 | LLM 轮数 | 仿真步数 | 报错次数 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **ORA 9-Tool (CPU)** | 云端 DeepSeek API（纯视觉像素点选） | ✅ | 331.3 s | 64 轮 | 1,297 步 | 14 次 |
| **ORA 17-Tool (GPU)** | 云端 DeepSeek API + 本地 SAM 3 + cuRobo V2 | ✅ | 330.5 s | 26 轮 | 183 步 | 0 次 |
| **Fast-RUA-4B-SFT** | **本地单卡 RTX 4090（vLLM 关思考）+ SAM 3** | ✅ | **27.2 s（快 12×）** | **7 轮** | **157 步** | **0 次** |

---

## 分支结构说明（清晰隔离，按需切换）

| 分支 | 定位与包含内容 |
| :--- | :--- |
| **`main`** *(默认总览)* | 完整汇总仓库：包含展示主页 `docs/index.html`、ORA 与 Fast-RUA 全部文档/脚本与硬件资产 |
| **`ora`** | 专注 **ORA** 仿真学习分支：环境隔离（`env.sh` / `run_ora.sh`）、轻量 GPU LIBERO+cuRobo V2 安装脚本、9 工具 vs 17 工具对比报告与 ORA 架构指南 |
| **`fastRUA`** | 专注 **Fast-RUA** 全链路算法学习分支：完全独立隔离环境（`env_fastrua.sh`）、本地 4B 推理评估、三大官方 SFT 数据集彩色分析 Notebook、Mini SFT 与 Mini GRPO 实验脚本 |

> **环境 100% 物理隔离原则**：ORA 所有缓存/环境/密钥严格落在 `.local_state/`，Fast-RUA 严格落在 `.fast_rua_state/`，均已 `.gitignore`，绝不互相污染，也不污染 `$HOME`。

---

## 核心学习网页与可视化产物（零外部 CDN，可离线打开 / GitHub Pages 直出）

- ⚖️ **[ORA vs Fast-RUA 对比总览主页 (`docs/index.html`)](docs/index.html)** — 同任务实测擂台、范式差异、双 4090 科研策略与三页互链导航
- 🚀 **[Fast-RUA 超详细全链路学习百科 (`docs/fast_rua_guide.html`)](docs/fast_rua_guide.html)** — 带左侧目录，完整沉淀 4 阶段全部流程图、概念扫盲、核心源码逐行注释、7 轮真实代码、`<think>` 机制与 Mini SFT / GRPO 实测
- 🛠️ **[ORA 精简学习笔记 (`docs/ora_guide.html`)](docs/ora_guide.html)** — 扼要复盘 ORA 9 工具 vs 17 工具轻装仿真实验与 DeepSeek 长思考瓶颈
- 📓 **[Fast-RUA 三大官方 SFT 数据集深度解剖 Notebook (`docs/fastrua_sft_datasets_analysis.ipynb`)](docs/fastrua_sft_datasets_analysis.ipynb)** — 已执行保存全部输出与大字版彩色高亮
- 📊 **[ORA 9 工具 vs 17 工具 GPU LIBERO 对比报告 (`docs/libero_goal_0_gpu_comparison.html`)](docs/libero_goal_0_gpu_comparison.html)**
- 🔍 **[ORA 9 工具单次运行可视化流程图 (`docs/libero_goal_0_visual_report.html`)](docs/libero_goal_0_visual_report.html)**
- 🧭 **[ORA 整体代码架构图文指南 (`docs/ora_architecture_guide.html`)](docs/ora_architecture_guide.html)**

---

## 快速复用命令（本地复现实验）

### Fast-RUA（完全独立于 ORA）
```bash
# 1. 在 .fast_rua_state/ 内安装隔离推理环境并下载 Fast-RUA-4B-SFT
bash scripts/setup_fastrua_infer.sh

# 2. 双 4090 一键评测 LIBERO（GPU 1 跑 vLLM，GPU 0 跑 SAM 3 + EGL，跑完自动释放显存）
TASK=libero_goal_t0 SEED=0 bash run_fastrua_eval.sh

# 3. 终端友好查看 local_gateway 录下的任意一轮请求/响应 JSON
.fast_rua_state/envs/harness/bin/python scripts/inspect_gateway_record.py --no-system 00000

# 4. 单卡 4090 极速体验 5 步 Concise SFT / 1 步 Online GRPO 策略梯度更新
CUDA_VISIBLE_DEVICES=1 .fast_rua_state/envs/server/bin/python scripts/demo_mini_sft_4b.py
bash scripts/run_mini_grpo_rollout.sh && \
CUDA_VISIBLE_DEVICES=1 .fast_rua_state/envs/server/bin/python scripts/demo_mini_grpo_4b.py
```

### ORA（仿真分析）
```bash
./run_ora.sh doctor --env local
./run_ora.sh local --confirm-launch
```

---

## 硬件预留（后续实机阶段）
`hardware/` 目录预留了 UR7e 铭牌照片、AgileX Pika 夹爪实物照及自制 3D 打印转接法兰（OpenSCAD / STL / 切片参数），后续进入实机阶段可直接衔接。
