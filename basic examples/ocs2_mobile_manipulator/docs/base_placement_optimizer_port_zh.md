# ros2-mur5e Base Placement Optimizer 移植记录

## 1. 上游基线

来源为 `Mostafasaad1/ros2-mur5e-mobile-manipulator-stack` 的
`src/base_placement_optimizer`，固定提交
`a35e3e865e399f9ac7087934f2c334ee0bbbbc82`。本工作空间中的独立包为：

```text
src/base_placement_optimizer
```

上游真实算法按 `angular_samples` 做 360 度角采样；当前 Ridgeback launch 将半径
显式限制为 `radius_min=0.60` 到 `radius_max=0.80`，以 `radius_step=0.02` m
步长采样，因此每个方向有 11 层半径。未显式提供 `radius_max` 时，保留上游的
`max(target_clearance_radius + 0.04, reach_radius + 0.10)` 回退公式。候选 yaw 为
`angle + pi`。随后依次执行 OccupancyGrid footprint 过滤、MoveIt
`RobotState::setFromIK` 与 PlanningScene 碰撞回调、
`sqrt(abs(det(J*J^T)))` 可操作度和
`alpha*m + (1-alpha)/radial_distance` 评分，最后取最高分。

Action 结果的 `path_distance` 名称保持不变，但它的实际语义是候选到目标的
径向距离，不是 Nav2 路径长度。

## 2. Ridgeback + UR5 必要适配

- Action goal 是完整 EE SE(3)，内部直接使用
  `T_base_EE = inverse(T_world_base_candidate) * T_world_EE_goal`；
- 删除了上游 object pose 到 grasp pose 的平移 offset 和固定姿态生成；
- 已从当前工程确认 `world`、`base_link`、`ur_arm_tool0`；
- 当前没有 SRDF，因而 `planning_group` 留空并显式报错，不猜名称；
- 当前没有正式 Ridgeback footprint/costmap，默认关闭环境过滤并 WARNING，
  不复用上游 MiR100 矩形；
- 原碰撞回调只写 arm group。由于没有 MoveIt virtual joint，当前版本明确不宣称
  已验证候选基座位姿处的环境碰撞。

## 3. OCS2 数据流

`MobileManipulatorReferenceManager` 只在新 EE target 时异步发送一次 Action。
已有任务运行期间，等待新结果时保留上一份 `TargetTrajectories` 和
`ReferenceSnapshot`，回调不进入 cost、rollout 或 DDP；结果在下一次
`preSolverRun` 中写入共享 override，然后继续调用未修改的
`BaseReferenceGenerator`。首次启动且还没有旧任务时，不再用 fixed-offset 临时启动
APPROACH，而是发布当前底盘位姿、零任务权重的 hold snapshot，直到 optimizer 结果
返回后才创建 `approachPose` 并开始 APPROACH。LOS yaw、PhaseManager 和全部 OCS2
cost/solver 保持原实现。

配置项：

```text
basePlacement.mode fixed_offset
basePlacement.mode optimizer
```

`optimizer` 模式在服务器不可用、拒绝、失败或返回非法 pose 时，会输出
`event=optimizer_fallback`，再使用保留的 `eeOffset` 逻辑。

## 4. 当前验证状态

- Ridgeback+UR5 MoveIt 模型、KDL IK、PLANAR `world_joint`、候选完整状态碰撞
  回调由 `ridgeback_ur5_moveit_model_test` 覆盖；
- 站位 override、PhaseManager、异步等待/切换和 fixed-offset 回退由 OCS2 专项
  测试覆盖；
- `ocs2_mobile_manipulator_optimizer_simulation_test` 使用 optimizer 模式运行无墙钟
  MPC 闭环，验证优化站位覆盖 fixed-offset、进入 `MANIPULATE`，以及底盘和末端
  在仿真容差内收敛；
- `test_optimizer_action_e2e.py` 启动真实 MoveIt optimizer Action server，
  对两个可达目标验证站位几何、朝向、径向距离和评分公式，并验证不可达目标以
  `NO_VALID_CANDIDATES` 中止；
- 真实机器人和带环境障碍的 optimizer A/B 实验仍未执行。

专项回归命令：

```bash
colcon test --packages-select ocs2_mobile_manipulator ridgeback_ur5_moveit_config
colcon test-result --all --verbose
```

环境过滤仍缺兼容 OccupancyGrid topic 与正式 Ridgeback footprint，因此默认关闭。
CMake 在 MoveIt2 依赖缺失时只生成 Action interface，不生成伪服务器。
