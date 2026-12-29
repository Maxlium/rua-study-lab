# RUA Study Lab — `ora` 分支（ORA 仿真复现与深度分析）

本分支专注记录基于 **`fast-rua/ORA`**（以 Git Submodule 正式追踪）的仿真部署、9 工具（CPU）vs 17 工具（GPU SAM 3 + Contact-GraspNet + cuRobo V2）对比实验与代码架构拆解。

> 完整对比总览请切换至 `main` 分支；Fast-RUA 专题请切换至 `fastRUA` 分支。克隆方式：`git clone --recursive -b ora <repo-url>`。

## 目录结构

- `ORA/`：Git Submodule（`fast-rua/ORA`，锁定复现 commit）
- `ora_lab/`：
  - `env.sh`、`run_ora.sh`：ORA 专用隔离环境（缓存、权重、API Key 全部落在 `.local_state/`）
  - `config/hosts/{local-cpu.yaml, single-gpu.yaml}`：本地 CPU / 单卡 GPU 主机配置
  - `scripts/{setup_gpu_libero_lite.sh, build_run_report.py, build_comparison_report.py}`
- `docs/`：
  - [`docs/ora_guide.html`](docs/ora_guide.html)：ORA 精简学习笔记
  - [`docs/index.html`](docs/index.html)：ORA vs Fast-RUA 对比总览主页
  - [`docs/libero_goal_0_gpu_comparison.html`](docs/libero_goal_0_gpu_comparison.html)：9 工具 CPU vs 17 工具 GPU 对比报告
  - [`docs/libero_goal_0_visual_report.html`](docs/libero_goal_0_visual_report.html)：9 工具单次运行可视化流程图
  - [`docs/ora_architecture_guide.html`](docs/ora_architecture_guide.html)：ORA 整体代码架构图文指南
- `hardware/`：UR7e + Pika Gripper + 自制 3D 打印法兰资料
