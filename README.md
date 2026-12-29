# RUA Study Lab — `fastRUA` 分支（Fast-RUA 算法拆解与双 4090 全链路实验）

本分支专注记录基于 **`roboterax/Fast-RUA` (arXiv:2612.06021)**（以 Git Submodule 正式追踪）的四阶段全链路学习与双 RTX 4090 实操验证。

> 完整对比总览请切换至 `main` 分支；ORA 专题请切换至 `ora` 分支。克隆方式：`git clone --recursive -b fastRUA <repo-url>`。

## 目录结构

- `Fast-RUA/`：Git Submodule（`roboterax/Fast-RUA`，锁定复现 commit）
- `fastrua_lab/`：
  - `env_fastrua.sh`、`run_fastrua_eval.sh`：Fast-RUA 专用隔离环境与双 4090 一键评测脚本（全部落在 `.fast_rua_state/`）
  - `scripts/setup_fastrua_infer.sh`：6 步隔离安装脚本
  - `scripts/inspect_gateway_record.py`：终端查看 `local_gateway.py` 录包 JSON 工具
  - `scripts/demo_mini_sft_4b.py`：单卡 4090 5 步 Mini SFT 教学脚本
  - `scripts/build_sft_datasets_notebook.py`：三大官方 SFT 数据集彩色 Notebook 生成器
  - `scripts/run_mini_grpo_rollout.sh`、`scripts/demo_mini_grpo_4b.py`：双 4090 端到端 Mini GRPO 实测脚本
- `docs/`：
  - [`docs/fast_rua_guide.html`](docs/fast_rua_guide.html)：Fast-RUA 超详细全链路学习百科（带左侧目录、全部流程图、概念扫盲与源码注释）
  - [`docs/index.html`](docs/index.html)：ORA vs Fast-RUA 对比总览主页
  - [`docs/fastrua_sft_datasets_analysis.ipynb`](docs/fastrua_sft_datasets_analysis.ipynb)：已执行大字版彩色 Notebook（三大官方 SFT 数据集剖析）
- `hardware/`：UR7e + Pika Gripper + 自制 3D 打印法兰资料
