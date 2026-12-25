# ORA 仿真运行分析报告：`libero_goal/0`（打开柜子中间抽屉）

> **可视化交互版报告（含真实双视角相机关键帧 + 3D 轨迹图）**：请直接用浏览器打开 [libero_goal_0_visual_report.html](libero_goal_0_visual_report.html)。

## 1. 运行总览（首次即成功！）

| 指标 | 实测结果 | 说明 |
| :--- | :--- | :--- |
| **Run ID** | `ora-interactive-libero-local-cpu-558d6cf6d235--20261225T080338Z` | 完整封存（`seal.json` 已校验） |
| **任务** | `libero_goal/0`（seed 0） | 打开柜子中间抽屉 |
| **官方判定** | **`official_success = true`** | 第 19 个动作（第 1,297 仿真步）触发官方成功 |
| **总耗时** | **5 分 31 秒（331.3 s）** | 远快于 ORA 文档中 CPU 基准（~21 分钟） |
| **决策/动作数** | **19 步**（18 次 `move_pose` + 1 次 `set_gripper`） | **0 次动作拒单**，**0 次人工干预** |
| **模型调用** | **64 轮**（`deepseek-flash`） | 平均 `3.81 s/轮`，中位 `1.84 s/轮` |
| **工具调用 / 自纠错** | **109 次成功** / **14 次深度边界报错自动恢复** | 14 次 `depth_discontinuity` 全部由模型自主规避 |
| **Token & 缓存** | 总输入 `4,024,541`（**KV-Cache 命中率 95.5%**） | 未命中输入仅 `181,597`，输出 `41,592`（推理链 `32,420`） |

---

## 2. 执行总流程图（Mermaid）

```mermaid
flowchart TD
    S["开始: 接收任务指令 '打开中层抽屉' / 采集 Obs 0 (agentview + wrist + 3D点云)"] --> P1

    subgraph P1 ["阶段 1: 粗定位与视角探索 (Action #00~#05, 0s→192s)"]
        direction TB
        P1A["observe 获取主视角/腕部视角/三视图点云"] --> P1B["mark_point 点击像素反投影 3D 坐标"]
        P1B -->|"点到细把手深度边缘 (14次)"| P1E["触发 depth_discontinuity 保护报错"]
        P1E -->|"模型自主换点/挪近腕部重测"| P1B
        P1B -->|"获取有效3D坐标"| P1C["preview_move 预览 + move_pose 逼近柜体"]
    end

    P1 --> P2

    subgraph P2 ["阶段 2: 高度对准与水平推进 (Action #06~#14, 192s→293s)"]
        direction TB
        P2A["Action #06~#07: 下降至与把手齐平 z = 1.020 m"] --> P2B["Action #08~#14: 保持 z=1.02m 沿 -Y 渐进推进至 -0.126 m"]
        P2B --> P2C["全程 0 报错, 每步先 preview_move 再 move_pose"]
    end

    P2 --> P3["阶段 3: Action #15 夹爪闭合 (298s) - set_gripper: 开合度 0.99 → 0.22 (一次稳稳夹住把手)"]

    P3 --> P4

    subgraph P4 ["阶段 4: 直线拉出与官方验收 (Action #16~#18, 305s→331s)"]
        direction TB
        P4A["保持夹紧 (0.22) 与 z=1.02m, 沿 +Y 直线拉出 14.3 cm"] --> P4B["调用 check_task × 2 核验进度"]
        P4B --> P4C["仿真环境判定 official_success = true (第 1297 步)"]
        P4C --> P4D["调用 finish_episode 封存证据并结束"]
    end
```

---

## 3. 单轮决策交互时序图

```mermaid
sequenceDiagram
    participant LLM as DeepSeek-Flash (大模型)
    participant ORA as ORA Harness (安全监督 & 工具层)
    participant SIM as LIBERO / MuJoCo (机器人仿真器)

    SIM->>ORA: 输出双视角 RGB-D + 末端位姿 + 夹爪开合度
    ORA->>LLM: 渲染主视角/腕部图 + 三视图正交点云 + 状态摘要
    loop 感知定位与自纠错 (本轮共调用 109 次工具)
        LLM->>ORA: mark_point(view, x, y)
        alt 落在物体深度跳变边缘 (共 14 次)
            ORA-->>LLM: tool_error: depth_discontinuity (提示往表面内部点)
        else 深度有效
            ORA-->>LLM: 返回世界坐标系 3D 点 (x, y, z)
        end
    end
    LLM->>ORA: preview_move(target_pose)
    ORA-->>LLM: 运动学可达性与碰撞预检通过 (18/18)
    LLM->>ORA: move_pose / close_gripper
    ORA->>SIM: 下发底层 OSC_POSE 控制指令
    SIM-->>ORA: 返回执行回执 (Motion Receipt) + 新观测
    ORA-->>LLM: 反馈实际到达位姿、夹爪开合度与新画面
```

---

## 4. 耗时与工具使用剖析

### 耗时构成（总计 `331.3 s`）
- **大模型思考（64 轮）**：`243.6 s`（**73.5%**）— 决定总耗时的绝对主导项
- **工具调用（109 次）**：`29.9 s`（**9.0%**）
- **机械臂仿真执行（19 步 / 1,297 控制步）**：`20.9 s`（**6.3%**）
- **观测渲染与管道封装**：`~36.9 s`（**11.1%**）

### 工具频次统计
- `mark_point`：**56 次**（占全部工具调用一半以上）
- `preview_move`：**18 次**（与 `move_pose` 严格 1:1 配对）
- `move_pose`：**18 次**
- `observe`：**13 次**
- `check_task`：**2 次**
- `close_gripper`：**1 次**
- `finish_episode`：**1 次**

---

## 5. 对 UR7e + Pika Gripper 实机部署的直接指导意义

1. **为什么前 192 秒（占比 58%）都在反复试探？**
   这次跑的是 `ora local` 对应的 `local_atomic_cpu_v1` 精简工具面（只向模型开放了 9 个基础原子工具），**并未把本机 4090 上已装好的 SAM 3 和 Contact-GraspNet 挂进工具列表**，所以大模型只能靠 `mark_point` 在 256×256 图片上反复点像素反投影找细抽屉把手（因而触发了 14 次 `depth_discontinuity` 边界报错）。
2. **我们刚在 RTX 4090 上装好的 GPU 感知服务将直接提速**：
   实机接入我们已通过自检的 **SAM 3（文本直接分割目标掩码）+ Contact-GraspNet（直接输出 6-DoF 抓取位姿）** 后，不需要人工/模型盲点 56 次像素，几秒内就能直接得到目标物体的 3D 掩码和最优抓取位姿。
3. **验证了 RUA 的核心优势——零训练数据的自主纠错与安全约束**：
   整个过程 0 条遥操作演示数据、0 次人工干预，模型遇到深度边缘报错能自主切腕部视角逼近重测，并且每次移动前都会做 `preview_move` 预览。这套“先预览校验、再低速执行、看回执闭环”的机制可直接平移到我们的 **UR7e + Pika Gripper** 实机上。
