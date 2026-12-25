# RUA_test (UR7e + AgileX Pika Gripper + 3x RealSense)

本仓库用于复现与部署主流 RUA（Robot-Use Agent，基于 `fast-rua/ORA`），覆盖**仿真验证**与 **UR7e + Pika Gripper 实机部署**。

## 目录规范（全部自包含，不污染 `$HOME`）

- `hardware/`：UR7e 铭牌照片、实物照、自制 UR7e↔Pika 转接法兰 CAD（OpenSCAD / STL / 切片配置）
- `env.sh`：统一隔离环境变量（Key、缓存、输出、锁文件全部落在 `.local_state/`）
- `run_ora.sh`：加载 `env.sh` 后调用 `ORA/scripts/ora`
- `.local_state/`（已 `.gitignore`）：
  - `config/ora/pi-auth.json`：本地保存的 API Key（权限 `0600`）
  - `cache/`：`uv` / `pip` / `npm` / `huggingface` / `torch` / `triton` 缓存
  - `outputs/`、`workspace/`：ORA 运行日志、视频、轨迹与评测封存
  - `cell/`：实机锁文件、审批队列与告警状态
- `ORA/`、`ora-local/`、`tools/`、`envs/`（均已 `.gitignore`）：第三方代码、CPU LIBERO 仿真环境、Node.js 22.20 与实机驱动虚拟环境

## 常用命令

```bash
# 配置 DeepSeek API Key（保存到 .local_state/config/ora/pi-auth.json，不入 Git）
./run_ora.sh providers key DEEPSEEK_LOW_API_KEY

# 检查本地仿真环境
./run_ora.sh doctor --env local

# 运行 CPU LIBERO 仿真任务（零显存占用）
./run_ora.sh local --confirm-launch
```
