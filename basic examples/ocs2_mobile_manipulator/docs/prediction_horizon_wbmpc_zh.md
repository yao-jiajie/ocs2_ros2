# Ridgeback + UR5 Prediction-Horizon-Aware Whole-Body MPC

## 1. 方法来源与适配边界

参考论文：Yushi Wang、Ruoqu Chen、Mingguo Zhao，
“Whole-Body Model Predictive Control for Mobile Manipulation with Task Priority Transition”，
ICRA 2025，DOI `10.1109/ICRA55743.2025.11127515`。

论文式 (5) 将任务 tracking、manipulability 和输入正则统一进 whole-body MPC；
式 (6) 使用随预测节点变化的任务权重；式 (8) 的优先级矩阵同时覆盖 task dimension
和 prediction-time dimension。迁移到当前 OCS2 的核心是：一次 solve 内，各 prediction
time 使用对应的未来 reference 和 task weight，而不是重复使用 solve 起点的值。

下列内容是当前工程适配，不是论文给出的固定规则：

- `APPROACH/PREPARE/MANIPULATE` 三阶段及其现有权重；
- PREPARE 的状态驱动空间领先、跨 generation 参考限速和最终 yaw latch；
- MANIPULATE 切换后的 `transitionTime` 权重插值；
- LOS yaw 作为底盘朝向参考；
- base-placement optimizer 和 ready posture。

本次只覆盖 Ridgeback + UR5 仿真；未扩展真实机器人、环境碰撞、GRWV、双臂或
base-placement optimizer 算法。

## 2. 旧 V1 的限制

旧 V1 在 `preSolverRun()` 发布一个不可变 `ReferenceSnapshot`，其中只有当前
`baseReference` 和当前 `weights`。`BaseTrackingCost`、`ReadyPostureCost`、running EE
和 final EE 在一次 solver generation 内共享该 snapshot，因此 prediction nodes 虽然
预测了不同的机器人状态，却读取同一个参考和同一组阶段权重。

兼容模式仍完整保留该语义：

```text
predictionHorizonScheduling false

baseReferenceAt(t_k) = snapshot.baseReference
weightsAt(t_k)       = snapshot.weights
```

## 3. 新数据流

```text
EE target
  -> BasePlacementPlanner / optimizer result
  -> approachPose + manipulationPose
  -> PhaseManager（唯一真实 phase owner）
  -> absolute-time BaseReferenceSchedule + TaskWeightSchedule
  -> immutable ReferenceSnapshot generation N
  -> OCS2 costs query schedule at their supplied prediction time
  -> SLQ-MPC
  -> [v, omega, qdot1 ... qdot6]
  -> Dummy MRT rollout
```

ROS callback、optimizer completion 和 PhaseManager 都不能在 generation N 的 rollout
中修改 schedule。它们只能在下一次 `preSolverRun()` 产生 generation N+1。

## 4. ReferenceSnapshot

`ReferenceSnapshot` 除保留旧字段外，新增当前/终端时间、阶段时间以及两个不可变
schedule：

- `BaseReferenceSchedule`：阶段、冻结参考、approach/manipulation pose、PREPARE
  运动开始时间、持续时间及当前 generation 的 yaw transition 参数；
- `TaskWeightSchedule`：冻结权重、三阶段权重、实际 phase entry time、PREPARE
  运动开始时间和 priority transition window；
- `baseReferenceAt(time)` 和 `weightsAt(time)` 是 cost 的唯一 time-query 入口；
- 所有 cloned costs 继续共享同一个 `ReferenceSnapshotStore`。

## 5. PREPARE reference schedule

位置进度是 A→M 线段上的几何比例。每次 MPC 更新从实际初始状态计算一次，
再限制参考每次向前移动的距离：

```text
L        = ||p_M - p_A||
s_actual = clamp(dot(p_B - p_A, p_M - p_A) / L^2, 0, 1)
lead     = max(progressLead * L, prepareMinLeadDistance)
r_target = clamp(s_actual + lead / L, 0, 1)
r_next   = max(r_previous, min(r_target,
                             r_previous + prepareReferenceSpeed * dt / L))
p_ref    = (1 - r_next) * p_A + r_next * p_M
```

当前 Ridgeback 配置为 `prepareMinLeadDistance=0.10 m`、`prepareReferenceSpeed=0.30 m/s`。
未配置该字段时，C++ 默认参考速度仍为 0.10 m/s。
进入 PREPARE 时 r=0；同一 timestamp 重复更新不会累积进度。L 接近零时直接完成
位置参考，但仍检查实际位置和 yaw。`prepareTransitionTime` 保留兼容，不驱动位置。

位置不再经过 smoothstep，否则 11.8 cm 短路径的 10% 参数领先在起步时只有
3.31 mm，在部分位置甚至只有约 0.45 mm 的几何领先，正常软跟踪残差即可使其停滞。
参考平滑由跨 generation 的速度限制承担；这不保证参考加速度连续。

每个 generation 的整个 horizon 使用同一 XY 参考。时间只限制向状态派生目标的
推进速度，不能让静止底盘的参考无限前移。历史进度仍单调不回退；突发倒退或侧偏
后，历史参考与底盘的实际距离可能超过正常领先距离，当前没有额外恢复状态机。

平移时保持 approach yaw。`r_next >= 1` 且实际 XY 到 M 的距离不大于
`yawTransitionStartDistance` 才启动最终 yaw latch。启动后 XY 固定在 M，yaw 按
`yawTransitionTime` 执行 shortest-angle smoothstep，horizon 可以预测该 yaw 变化。
不再要求实际投影达到 95%；`progressEpsilon` 仅保留配置兼容。位置短暂变差不关闭
已启动的 latch。新目标会重置进度、限速 timestamp 和 yaw latch。

MANIPULATE 仍要求参考完成、实际位置和 yaw 同时进入原有门限并保持
`readyStableCycles`。参考完成不等于实际到达；阶段权重也不会因参考完成提前切换。

## 6. Task priority schedule

现有权重保持不变：

```text
W_APPROACH   = [1.0, 1.0, 0.0, 0.0]
W_PREPARE    = [1.0, 0.5, 0.10, 0.10]
W_MANIPULATE = [1.0, 0.0, 1.0, 1.0]
```

顺序为 `[base, ready, runningEE, finalEE]`。权重的切换起点是实际的
`MANIPULATE` phase entry time，而不是 PREPARE 名义结束时间。

权重调度不再根据 PREPARE 的名义结束时间提前进入 `W_MANIPULATE`：

- 真实 phase 为 `APPROACH`：使用 `W_APPROACH`；
- 真实 phase 为 `PREPARE`：整个 prediction horizon 都使用 `W_PREPARE`，即使
  `t >= t_prepare_end`；
- 只有 PhaseManager 真正切换到 `MANIPULATE` 后，才从 `W_PREPARE` 按
  `transitionTime` 平滑过渡到 `W_MANIPULATE`。

PREPARE 中仅已启动的最终 yaw 过渡可按未来时间预测；位置及阶段权重不提前推进。

## 7. Cost 查询

`BaseTrackingCost` 在 OCS2 提供的绝对 prediction time 查询参考和权重：

```text
J_base(t_k) = 1/2 w_base(t_k) e_base(t_k)^T Q_base e_base(t_k)
```

其中 yaw error 继续 wrap 到 `[-pi, pi]`。`ReadyPostureCost` 保持固定 `q_ready`，但查询
`w_ready(t_k)`。`SnapshotScaledStateCost` 包装原有 EE cost，按 query time 将 value、
gradient 和 Hessian 一致乘以 `w_runningEE(t_k)` 或 terminal time 的
`w_finalEE(t_f)`；权重不依赖状态，因此没有 `dw/dx`。

## 8. 修复前同一 generation 的历史证据

以下记录来自 state-gated 权重修复之前，只用于说明旧问题，不作为当前实现的验收
基线。当前 PREPARE generation 应保持 `weights_now/mid/end` 和 XY reference 一致，
仅已启动的最终 yaw 过渡允许 `base_ref_now/mid/end` 的 yaw 不同。

100 Hz MPC A/B 回归中的 horizon-aware generation 274：

```text
times          = [1237.23, 1237.98, 1238.73]
base_ref_now   = [-0.160769, -0.230362, 0.0406464]
base_ref_mid   = [ 0.0205868, -0.220542, 0.0406464]
base_ref_end   = [ 0.315507, -0.204575, 0.3]
weights_now    = [1, 1, 0.1, 0.1]
weights_mid    = [1, 1, 0.1, 0.1]
weights_end    = [1.18, 0.984, 0.118, 0.118]
```

对应 frozen generation 145 的 now/mid/end reference 和 weights 完全相同。该 A/B
同时验证了开关改变的是 horizon 表达，不是初态、目标、站位或 solver 参数。

## 9. 100 Hz MPC / 400 Hz Dummy MRT A/B

`testOptimizerSimulation.cpp` 使用相同初态、EE 目标、optimizer 返回站位
`[0.4, -0.2, 0.3]`、task.info 中的 1.0 s horizon、DDP 参数、phase threshold 和权重。每 0.01 s
求解一次 MPC，每 0.0025 s 使用 OCS2 rollout 执行一次 controller，并安装与 ROS Dummy
MRT 相同的严格底盘输入 limiter。仿真时长为 30 s。

下表是保持附件要求的基线权重（`MANIPULATE base=10、finalEe=1`）时的一次记录，
用于说明 horizon-aware 的典型收益；它不是所有后续调参都必须满足的断言。当前工作区
配置为 `MANIPULATE base=1、finalEe=1`，因此实际 A/B 数值会发生变化。

| 指标 | frozen | horizon-aware |
|---|---:|---:|
| APPROACH -> PREPARE | 1.4400 s | 1.4400 s |
| PREPARE -> MANIPULATE | 4.7700 s | 4.7600 s |
| 1 s 持续收敛 | 5.0025 s | 4.7625 s |
| 最终底盘位置误差 | 0.027592 m | 0.010398 m |
| 最终底盘 yaw 误差 | 0.0000447 rad | 0.0000914 rad |
| 最终 EE 位置误差 | 0.026089 m | 0.024043 m |
| 最终 EE 姿态误差 | 0.032121 rad | 0.025753 rad |
| `max |v|` / `max |omega|` | 0.5 / 1.0 | 0.5 / 1.0 |
| peak `||qdot||` | 5.04964 | 5.03570 |
| 切换前 0.5 s `qdot RMS` | 0.056666 | 0.158405 |
| 切换前 0.5 s arm travel | 0.024309 rad | 0.078891 rad |
| 切换后 0.5 s `qdot RMS` | 0.176042 | 0.054633 |
| 切换后 0.5 s `qdot peak` | 0.307195 | 0.112236 |
| PREPARE->MANIPULATE EE 姿态 spike | 0.027802 rad | 0 rad |
| PREPARE 路径超越量 | 0.001752 m | 0.001495 m |
| PREPARE 投影回退累计量 | 0.004836 m | 0.015429 m |
| 末 3 s `qdot RMS` | 0.001916 | 0.000316 |
| 末 3 s `qdot peak` | 0.004437 | 0.000451 |
| 末 3 s input variation peak | 0.022747 | 0.002313 |
| phase window input variation peak | 1.04240 | 1.08752 |

这些结论描述的是旧实现中“真实 phase 尚未切换、但 future EE priority 已提前进入
horizon”的行为。当前实现不再允许该权重提前切换；新的端到端指标需要重新测量，不能
直接沿用下表的收益结论。

两模式 arm `max |qdot_i|` 都约为 3.1551 rad/s，略高于名义 3.14 rad/s。这是现有
augmented-Lagrangian/barrier 的小数值容差；底盘实际执行输入由 Dummy MRT limiter
严格保持在 `v in [-0.5, 0.5]`、`omega in [-1, 1]`。

修复前在当前调参（`base=1、ee=1、finalEe=0.5`）下的复跑记录为：frozen/aware 的持续收敛时间为
`4.93/4.7625 s`，最终 EE 姿态误差为 `0.03032/0.03004 rad`，切换后 0.5 s 的
`qdot peak` 为 `0.2614/0.1084`。但 aware 的 PREPARE 路径超越量为 `11.7 mm`（frozen
`1.75 mm`），末 3 s `qdot RMS` 为 `0.000123/0.000061`；这说明降低 `finalEe` 后，
aware 仍能提前释放机械臂并改善切换后峰值，但不能假设所有末段平滑指标都单调改善。
因此 A/B 测试只固定结构、绝对安全和收敛性检查，具体权重收益由输出指标判断。

## 10. 回归覆盖

`testPredictionHorizonScheduling.cpp` 覆盖 APPROACH 静态 schedule、PREPARE 几何
位置进度、yaw shortest path/wrap、权重 transition、同 generation XY 固定、
frozen compatibility、新任务重置、optimizer 延迟结果重置、三类 cost 导数和 clone
store 一致性。`testPhaseManagement.cpp` 还覆盖 0.5 mm / 4 cm 持续跟踪残差下的
短距离倒车与前进、侧偏抑制最终转向、静止/错误方向时领先有界、yaw latch、重复
timestamp、新目标重置和 A/M 重合时的原地转向。

`testOptimizerSimulation.cpp` 覆盖 optimizer 接口到 ReferenceManager、SLQ-MPC、
100/400 Hz Dummy MRT rollout 的 frozen/aware 端到端 A/B，并输出上述指标和真实
generation 证据。

新增启动案例直接加载当前仿真目标，注入日志中 optimizer 成功返回的
`[-0.118343, -0.0000248142, 0.392699]`，复现并回归短距离倒车停滞。
这是 optimizer 结果接口之后的闭环测试，不运行候选生成或 IK，也不测试 ROS Action
传输；这些属于单独的 ROS launch 验证。

```bash
cmake --build build/ocs2_mobile_manipulator \
  --target ocs2_mobile_manipulator_test \
           ocs2_mobile_manipulator_optimizer_simulation_test -j2

./build/ocs2_mobile_manipulator/ocs2_mobile_manipulator_test \
  --gtest_filter='PredictionHorizon*:*Phase*:*Yaw*:*BaseTracking*:*ReadyPosture*:*SnapshotScaled*'

./build/ocs2_mobile_manipulator/ocs2_mobile_manipulator_optimizer_simulation_test
```

## 11. 空间领先修复的实测结果（2026-09-05）

本节是参考速度 0.10 m/s 时的历史记录；当前 0.20 m/s 对照见第 12 节。
保持 task weights、DDP 参数、实际到达门限和输入限幅不变，30 s 仿真结果如下。
时间从测试目标提交开始计算，不包含真实 optimizer 的异步计算等待。

| 案例 / 指标 | 原始参考算法 | 空间领先 + 参考限速 |
|---|---:|---:|
| 初始目标进入 MANIPULATE | 未进入 | 1.51 s |
| 初始目标最终底盘位置误差 | 0.156914 m | 0.023771 m |
| 初始目标最终 EE 位置误差 | 0.857934 m | 0.001033 m |
| 初始目标最终 EE 姿态误差 | 0.266618 rad | 0.002055 rad |
| 普通前进 aware 进入 MANIPULATE | 2.30 s | 5.05 s |
| 普通前进 frozen 进入 MANIPULATE | 2.40 s | 5.13 s |

参考限速会降低正常路径的推进速度；当前优先验证短路径不被软跟踪残差锁住。
启动案例进入 MANIPULATE 后底盘误差有约 9.8 cm 的瞬态上升，最终回到约 2.38 cm。
这说明现有 MANIPULATE base-hold 仍是软目标，不能将阶段进入等同于底盘严格锁定。

43 项相关单元检查通过。两个端到端 gtest 的阶段与最终跟踪断言全部通过，但测试
整体仍失败：保留的机械臂峰值速度断言要求 `max |qdot| <= 3.20 rad/s`，启动案例
实测 3.33062，普通前进 frozen/aware 分别为 3.36844 / 3.32873。原始参考算法对照也
出现相同峰值。没有放宽该测试断言或修改输入限幅；该已有软关节速度约束问题不由
本次 PREPARE 修复解决。

当前最小领先距离并不保证任意大残差下都能推进。残差超过空间领先、严重侧偏或
底盘无法执行时，仍可能停在 PREPARE；本次没有加入超时强制切阶段或复杂恢复状态机。

真实 ROS 验证使用重建后的节点、独立 ROS domain、真实异步 optimizer 和原始
`task.info`，关闭 RViz，仅开启已有 CSV logger；运行 20 s 后关闭该验证 launch。

| 实测项目 | 结果 |
|---|---:|
| optimizer 返回 | `[-0.118343, -0.0000248142, 0.392699]` |
| APPROACH → PREPARE（仿真时间） | 1.38 s |
| PREPARE → MANIPULATE（仿真时间） | 2.84 s |
| 切阶段时底盘位置 / yaw 误差 | 0.058138 m / 0.265218 rad |
| 19.215 s 时底盘位置误差 | 约 0.02473 m |
| 19.215 s 时 EE 位置 / 姿态误差（CSV 状态做 FK） | 0.001033 m / 0.002056 rad |
| 执行 v 范围 | [-0.363456, 0.450278] m/s |
| 最大执行 omega 绝对值 | 1.0 rad/s |
| 小 yaw、负 v 的 420 个采样中 x 反向错误数 | 0 |

最终 horizon 权重为 `[1, 0, 1, 1]`。ROS 运行也测得关节峰值速度 3.33063 rad/s，
与上面的未解决速度断言一致。日志、7686 个状态/输入采样和 FK 汇总分别位于：

- `/tmp/prepare_ros_validation_live/launch.log`
- `/tmp/prepare_ros_validation_live/trajectory/trajectory_20260905_164733_857.csv`
- `/tmp/prepare_ros_validation_live/summary.json`

## 12. PREPARE 参考速度对照与参数选择（2026-09-05）

只比较 `prepareReferenceSpeed=0.10 / 0.20 / 0.25 m/s`；领先距离仍为 0.10 m，
权重、实际到达门限、DDP 参数、输入限幅和 horizon XY 固定语义均保持不变。
使用现有 `testOptimizerSimulation.cpp` 的临时副本，增加逐采样记录并从临时配置
加载速度；链接当前同一 OCS2 库，9 个组合各运行 30 s。工程测试源码没有修改。

### 12.1 时间和最终精度

下表的阶段进入时间从目标提交开始计时，各组合均在 0.04 s 进入 PREPARE。
因此 PREPARE 本身的持续时间应将表中进入 MANIPULATE 的时间减去 0.04 s。
收敛沿用原测试定义：首次连续 1 s 满足底盘位置 <0.10 m、yaw <0.03 rad、
EE 位置 <0.06 m、姿态 <0.07 rad；它不等同于首次达到毫米级精度。

| 案例 | 参考速度 m/s | 进入 MANIPULATE s | 持续收敛起点 s | 30 s EE 位置误差 mm |
|---|---:|---:|---:|---:|
| 初始倒车 aware | 0.10 | 1.51 | 2.5675 | 1.033 |
| 初始倒车 aware | 0.20 | 0.91 | 1.9575 | 1.034 |
| 初始倒车 aware | 0.25 | 0.80 | 1.8550 | 1.033 |
| 普通前进 aware | 0.10 | 5.05 | 5.3200 | 1.675 |
| 普通前进 aware | 0.20 | 2.79 | 3.0625 | 1.665 |
| 普通前进 aware | 0.25 | 2.37 | 2.6375 | 1.669 |
| 普通前进 frozen | 0.10 | 5.13 | 5.4050 | 1.668 |
| 普通前进 frozen | 0.20 | 2.90 | 3.1650 | 1.671 |
| 普通前进 frozen | 0.25 | 2.45 | 2.7150 | 1.672 |

普通前进路径长约 0.4472 m。三档位置参考完成时间约为 4.52 / 2.28 / 1.83 s，
与 `0.04 + L/prepareReferenceSpeed` 加采样离散误差相符。aware 模式参考完成到
MANIPULATE 尚需约 0.53 / 0.51 / 0.54 s，主要用于最终转向和实际状态稳定判断。
当前主要瓶颈确实是参考速度上限，没有证据需要增加自适应状态机。

### 12.2 动作质量和选择依据

角速度饱和时长按全部 30 s 采样中 `|omega| >= 0.999 rad/s` 累计。
底盘误差峰值按 MANIPULATE 内实际位置到 M 的距离统计，包含切换瞬态。

| aware 模式指标 | 0.10 m/s | 0.20 m/s | 0.25 m/s |
|---|---:|---:|---:|
| 普通前进最大执行速度绝对值，m/s | 0.2996 | 0.3401 | 0.3820 |
| 普通前进角速度饱和时间，ms | 175 | 55 | 145 |
| 普通前进 MANIPULATE 底盘误差峰值，mm | 7.66 | 9.12 | 10.21 |
| 普通前进最终底盘位置误差，mm | 0.87 | 2.82 | 3.90 |
| 初始倒车 MANIPULATE 底盘误差峰值，mm | 156.12 | 153.38 | 154.86 |
| 初始倒车最终底盘位置误差，mm | 23.77 | 25.58 | 25.03 |
| 初始倒车 MANIPULATE 关节速度峰值，rad/s | 3.1386 | 3.1501 | 3.1664 |

所有组合均无 `|v| >= 0.499 m/s` 的采样，最大底盘角速度不超过 1.0 rad/s；
总体关节速度峰值及最大逐采样输入变化基本不变。普通前进 PREPARE 路径超越量
仍在毫米到约 1.3 cm 范围内，初始倒车 PREPARE 没有路径超越。

选择 **0.20 m/s** 写入 Ridgeback 的 task.info，C++ 缺省值保留 0.10 m/s。
它将普通 aware 案例进入 MANIPULATE 的时间从 5.05 s 减少到 2.79 s，约缩短 45%；
初始倒车也更快收敛。0.25 m/s 仍可完成，但相比 0.20 只再节省普通前进 0.42 s、
初始倒车 0.11 s，而本次普通前进角速度饱和时间和底盘残差更大，故采用较低档。
这是这两个目标下的折中选择，不代表 0.20 对所有路径都最优。

本次只改一个配置数值和本文档，不改参考算法。配置通过 install 符号链接加载，
重启运行即可生效，无需重新编译。选定参数后重新运行工程原有测试：43 项相关
单元检查通过；端到端的阶段、底盘输入和最终跟踪检查通过，但两个 gtest 仍因
既有 `max |qdot| <= 3.20` 断言失败。三档对应峰值均约为启动 3.33062、普通前进
frozen 3.36844、aware 3.32873 rad/s，未放宽任何断言。

对照数据与重现用的临时测试副本位于 `/tmp/prepare_speed_sweep/`：

- `task_0.10.info`、`task_0.20.info`、`task_0.25.info`：仅参考速度不同的配置；
- `speed_sweep.cpp`、`speed_sweep`：增加 CSV 记录的测试副本与可执行文件；
- 各速度目录下的 `test.log`、`startup_aware.csv`、`forward_aware.csv`、`forward_frozen.csv`；
- `summary.json`：阶段时间、输入饱和、切换后峰值和最终误差汇总；
- `selected_regression.log`、`selected_unit.log`：选定配置后的工程原测试结果。

### 12.3 所选参数的真实 ROS 复核

使用独立 domain 84、真实异步 optimizer、当前安装路径的配置和已有 CSV logger，
运行约 20 s。optimizer 仍返回记录中的初始站位，没有 fallback。

| 指标 | 0.20 m/s ROS 实测 |
|---|---:|
| PREPARE 进入时间 | 1.32 s |
| MANIPULATE 进入时间 | 2.19 s |
| PREPARE 持续时间 | 0.87 s |
| 切阶段时位置 / yaw 误差 | 0.059220 m / 0.264107 rad |
| 19.23 s 底盘位置误差 | 0.025335 m |
| 19.23 s EE 位置 / 姿态误差（CSV 状态 FK） | 0.001033 m / 0.002057 rad |
| 执行 v 范围 | [-0.362519, 0.442322] m/s |
| 最大执行角速度绝对值 | 1.0 rad/s |
| 小 yaw、负 v 的 284 个采样中 x 反向错误数 | 0 |

记录位于 `/tmp/prepare_speed_sweep/ros_020/` 的 `launch.log`、`trajectory/` 和
`summary.json`。末端误差使用 7692 个完整采样中的最后一帧计算。停止验证发送
SIGINT 后，Dummy MRT 抛出 `rclcpp::exceptions::RCLError`（创建 guard condition
时 ROS context 已关闭），以 -6 退出并留下最后一条不完整 CSV 行；分析丢弃了这条
记录。该退出异常没有在本次调速中修复，也不能将本次验证描述为所有节点正常退出。
