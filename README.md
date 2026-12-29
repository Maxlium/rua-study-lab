# RUA Study Lab: ORA & Fast-RUA 仿真实战、算法拆解与学习笔记

本仓库记录了在 **Linux + 双 RTX 4090（2×24 GB）** 工作站上，系统学习与实验两大主流开源 **RUA（Robot-Use Agent）** 框架——[**ORA (`fast-rua/ORA`)**](https://github.com/fast-rua/ORA) 与 [**Fast-RUA (`roboterax/Fast-RUA`, arXiv:2612.06021)**](https://github.com/roboterax/Fast-RUA)——的完整仿真复现实验、环境隔离方案、算法源码笔记与可视化成果。

> **三页互通学习展示网站**（零外部 CDN，可离线打开 / GitHub Pages 直出）：
> - ⚖️ [**对比总览主页 (`docs/index.html`)**](docs/index.html)
> - 🚀 [**Fast-RUA 超详细全链路学习百科 (`docs/fast_rua_guide.html`)**](docs/fast_rua_guide.html)
> - 🛠️ [**ORA 精简学习笔记 (`docs/ora_guide.html`)**](docs/ora_guide.html)

---

## 对称项目结构（`ORA` 与 `Fast-RUA` 均作为 Git Submodule 正式追踪）

```text
RUA_test/
├── ORA/                # Git Submodule -> fast-rua/ORA（精确锁定学习时的 commit）
├── Fast-RUA/           # Git Submodule -> roboterax/Fast-RUA（精确锁定学习时的 commit）
├── ora_lab/            # ORA 专题实验：env.sh, run_ora.sh, config/hosts/, scripts/
├── fastrua_lab/        # Fast-RUA 专题实验：env_fastrua.sh, run_fastrua_eval.sh, scripts/
├── docs/               # 3 个展示网页 + SFT 数据集大字版彩色 Notebook + ORA 深度报告
└── hardware/           # 硬件预留（UR7e + AgileX Pika 夹爪 + 自制 3D 打印法兰）
```

> **克隆方式**：`git clone --recursive <repo-url>` 即可同时拉取精确版本的 `ORA/` 和 `Fast-RUA/` 子模块，同时不会把 700 MB 的 `.venv` 或 API Key 混进仓库。
> **环境 100% 物理隔离原则**：ORA 所有缓存/环境/密钥严格落在 `.local_state/`，Fast-RUA 严格落在 `.fast_rua_state/`，互不交叉，零 `$HOME` 污染。

---

## 分支结构说明

| 分支 | 定位与包含内容 |
| :--- | :--- |
| **`main`** *(默认总览)* | 完整对称仓库：`ORA/` + `Fast-RUA/` 双子模块、`ora_lab/` + `fastrua_lab/`、全部 3 个网页与文档、`hardware/` |
| **`ora`** | 纯净 **ORA** 专题分支：`ORA/` 子模块 + `ora_lab/` + ORA 文档与展示页 + `hardware/` |
| **`fastRUA`** | 纯净 **Fast-RUA** 专题分支：`Fast-RUA/` 子模块 + `fastrua_lab/` + Fast-RUA 百科、SFT Notebook 与展示页 + `hardware/` |

---

## 核心实验结果一览（同任务 `libero_goal/0`：`Open the middle layer of the drawer`）

| 方案 | 模型与部署方式 | 是否成功 | 总耗时 | LLM 轮数 | 仿真步数 | 报错次数 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **ORA 9-Tool (CPU)** | 云端 DeepSeek API（纯视觉像素点选） | ✅ | 331.3 s | 64 轮 | 1,297 步 | 14 次 |
| **ORA 17-Tool (GPU)** | 云端 DeepSeek API + 本地 SAM 3 + cuRobo V2 | ✅ | 330.5 s | 26 轮 | 183 步 | 0 次 |
| **Fast-RUA-4B-SFT** | **本地单卡 RTX 4090（vLLM 关思考）+ SAM 3** | ✅ | **27.2 s（快 12×）** | **7 轮** | **157 步** | **0 次** |

---

## 快速复用命令

### Fast-RUA（`fastrua_lab/`，完全独立于 ORA）
```bash
# 1. 在 .fast_rua_state/ 内安装隔离推理环境并下载 Fast-RUA-4B-SFT
bash fastrua_lab/scripts/setup_fastrua_infer.sh

# 2. 双 4090 一键评测 LIBERO（GPU 1 跑 vLLM，GPU 0 跑 SAM 3 + EGL，退出自动释放显存）
TASK=libero_goal_t0 SEED=0 bash fastrua_lab/run_fastrua_eval.sh

# 3. 终端友好查看 local_gateway 录下的任意一轮请求/响应 JSON
.fast_rua_state/envs/harness/bin/python fastrua_lab/scripts/inspect_gateway_record.py --no-system 00000

# 4. 单卡 4090 极速体验 5 步 Concise SFT / 双 4090 端到端 1 步 Online GRPO
CUDA_VISIBLE_DEVICES=1 .fast_rua_state/envs/server/bin/python fastrua_lab/scripts/demo_mini_sft_4b.py
bash fastrua_lab/scripts/run_mini_grpo_rollout.sh && \
CUDA_VISIBLE_DEVICES=1 .fast_rua_state/envs/server/bin/python fastrua_lab/scripts/demo_mini_grpo_4b.py
```

### ORA（`ora_lab/`）
```bash
./ora_lab/run_ora.sh doctor --env local
./ora_lab/run_ora.sh local --confirm-launch
```
