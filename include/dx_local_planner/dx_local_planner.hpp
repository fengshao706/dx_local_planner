// Copyright 2025 Jinbo Liu
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#ifndef DX_LOCAL_PLANNER_DX_LOCAL_PLANNER_HPP_
#define DX_LOCAL_PLANNER_DX_LOCAL_PLANNER_HPP_

#include <array>
#include <atomic>
#include <memory>
#include <mutex>
#include <string>
#include <vector>
#include "ros/ros.h"
#include "mbf_costmap_core/costmap_controller.h"
#include "costmap_2d/costmap_2d_ros.h"
#include "tf2_ros/buffer.h"
#include <tf2/utils.h>
#include "geometry_msgs/PoseStamped.h"
#include "geometry_msgs/Twist.h"
#include "geometry_msgs/TwistStamped.h"
#include "nav_msgs/Path.h"
#include "nav_msgs/Odometry.h"
#include "visualization_msgs/MarkerArray.h"
#include "rm_msgs/EnableGyro.h"
#include "rm_msgs/EnableYawHold.h"
#include <dynamic_reconfigure/server.h>
#include "dx_local_planner/DxLocalPlannerConfig.h"
#include "dx_local_planner/mpc_wrapper.hpp"
#include <dx_global_planner/DxPolynomialTrajectory.h>

namespace dx_local_planner {

/**
 * @brief 分段多项式的单段
 *
 * 每段为 order 阶多项式: p(t) = c_{order-1}*t^{order-1} + ... + c1*t + c0
 * 系数存储顺序: 从高次到低次, 长度 = order
 * order 由消息动态决定 (order = coefficients.size() / (2 * N)), 默认 6
 */
struct MincoSegment {
    /// X 维度系数 (高次 -> 低次), 长度 = order
    std::vector<double> x_coeffs;

    /// Y 维度系数 (高次 -> 低次), 长度 = order
    std::vector<double> y_coeffs;

    /// 该段的持续时间 [s]
    double duration;
};

/**
 * @struct TrajectoryState
 * @brief 轨迹采样点的完整状态
 *
 * 包含位置、速度、加速度信息，用于构建 MPC 参考轨迹
 */
struct TrajectoryState {
    double x;   ///< 位置 X [m]
    double y;   ///< 位置 Y [m]
    double vx;  ///< 速度 X [m/s]
    double vy;  ///< 速度 Y [m/s]
    double ax;  ///< 加速度 X [m/s²]
    double ay;  ///< 加速度 Y [m/s²]
};

/**
 * @brief 基于 MPC 的 Mbf 插件
 *
 * 主要功能：
 * 1. 订阅最小 snap 分段多项式轨迹
 * 2. 根据当前时间在轨迹上采样参考点
 * 3. 调用 MPC 求解器计算最优控制
 * 4. 输出机器人速度指令
 */
class DxLocalPlanner : public mbf_costmap_core::CostmapController {
   public:
    DxLocalPlanner() = default;

    ~DxLocalPlanner() override = default;

    /**
     * @brief 配置控制器
     *
     * 声明和获取参数，初始化 MPC 求解器，创建订阅器和发布器
     *
     * @param parent 父节点弱指针
     * @param name 插件名称
     * @param tf TF2 缓冲区
     * @param costmap_ros Costmap2DROS 指针
     */
    void initialize(std::string name, tf2_ros::Buffer* tf,
                    costmap_2d::Costmap2DROS* costmap_ros) override;

    /**
     * @brief 清理控制器资源
     */
    void cleanup();

    /**
     * @brief 计算速度指令
     *
     * 核心控制循环：
     * 1. 获取当前机器人状态
     * 2. 检查轨迹有效性
     * 3. 采样多项式轨迹生成参考
     * 4. 调用 MPC 求解
     * 5. 坐标系转换后输出速度指令
     *
     * @param pose 当前位姿（框架传入，内部忽略，自行从 costmap 获取）
     * @param velocity 当前速度（框架传入，内部忽略，自行从 odom 获取）
     * @param cmd_vel 速度指令（机器人坐标系）
     * @param message 结果描述信息
     * @return mbf 结果码
     */
    uint32_t computeVelocityCommands(const geometry_msgs::PoseStamped& pose,
                                     const geometry_msgs::TwistStamped& velocity,
                                     geometry_msgs::TwistStamped& cmd_vel,
                                     std::string& message) override;

    bool isGoalReached(double dist_tolerance, double angle_tolerance) override;

    bool cancel() override;

    /**
     * @brief 设置全局路径
     * 注意：本控制器不使用离散路径，而是通过话题订阅最小 snap 多项式轨迹
     * @param path 全局路径
     */
    bool setPlan(
        const std::vector<geometry_msgs::PoseStamped>& orig_global_plan) override;

    /**
     * @brief 设置速度限制
     *
     * @param speed_limit 速度限制
     * @param percentage 是否为百分比
     */
    void setSpeedLimit(const double& speed_limit,
                       const bool& percentage);

   protected:
    // =========================================================================
    // 多项式轨迹处理函数
    // =========================================================================

    /**
     * @brief dx 全局规划器多项式轨迹回调函数
     *
     * 解析消息并缓存轨迹数据
     *
     * @param msg 多项式轨迹消息
     */
    void dxPolynomialTrajectoryCallback(
        const dx_global_planner::DxPolynomialTrajectory::ConstPtr& msg);

    void odomCallback(const nav_msgs::Odometry::ConstPtr& msg);

    /**
     * @brief 小陀螺使能服务回调
     *
     * 请求携带陀螺转速 gyro_speed; 转速非 0 表示开启小陀螺, 参考航向按该转速连续变化。
     *
     * @param req  请求 (gyro_speed)
     * @param resp 响应 (is_gyro = 是否处于小陀螺状态)
     * @return true 服务处理成功
     */
    bool enableGyro(rm_msgs::EnableGyroRequest& req,
                    rm_msgs::EnableGyroResponse& resp);

    bool enableYawHold(rm_msgs::EnableYawHoldRequest& req,
                       rm_msgs::EnableYawHoldResponse& resp);

    /**
     * @brief 在多项式轨迹上采样指定时间点的状态
     *
     * 根据当前时间 t，计算轨迹上的位置、速度、加速度
     * 如果 t 超出轨迹范围，返回终点状态
     *
     * @param t 相对于轨迹起始的时间 [s]
     * @return 采样状态
     */
    TrajectoryState sampleTrajectory(double t) const;

    /**
     * @brief 评估多项式 (阶数由系数个数决定)
     *
     * p(t) = c[0]*t^{n-1} + ... + c[n-2]*t + c[n-1], n = coeffs.size()
     * 注意系数顺序: 高次在前
     *
     * @param coeffs 多项式系数 (高次 -> 低次)
     * @param t 时间参数
     * @return 多项式值
     */
    static double evaluatePolynomial(const std::vector<double>& coeffs,
                                     double t);

    /**
     * @brief 评估多项式的一阶导数 (速度)
     *
     * @param coeffs 多项式系数 (高次 -> 低次)
     * @param t 时间参数
     * @return 一阶导数值
     */
    static double evaluatePolynomialDerivative(
        const std::vector<double>& coeffs, double t);

    /**
     * @brief 评估多项式的二阶导数 (加速度)
     *
     * @param coeffs 多项式系数 (高次 -> 低次)
     * @param t 时间参数
     * @return 二阶导数值
     */
    static double evaluatePolynomialSecondDerivative(
        const std::vector<double>& coeffs, double t);

    /**
     * @brief 查找给定时间所在的轨迹段
     *
     * @param t 相对于轨迹起始的时间 [s]
     * @param segment_index [out] 段索引
     * @param local_t [out] 段内局部时间
     * @return 是否在轨迹范围内
     */
    bool findSegment(double t, size_t& segment_index, double& local_t) const;

    // =========================================================================
    // 坐标系转换函数
    // =========================================================================

    /**
     * @brief 将机器人坐标系速度转换为世界坐标系速度
     *
     * 旋转公式:
     *   v_world_x = v_body_x * cos(yaw) - v_body_y * sin(yaw)
     *   v_world_y = v_body_x * sin(yaw) + v_body_y * cos(yaw)
     *
     * @param vx_body 机器人坐标系 X 速度
     * @param vy_body 机器人坐标系 Y 速度
     * @param yaw 机器人航向角
     * @param vx_world [out] 世界坐标系 X 速度
     * @param vy_world [out] 世界坐标系 Y 速度
     */
    static void bodyToWorld(double vx_body, double vy_body, double yaw,
                            double& vx_world, double& vy_world);

    /**
     * @brief 将世界坐标系速度转换为机器人坐标系速度
     *
     * 逆旋转公式:
     *   v_body_x = v_world_x * cos(yaw) + v_world_y * sin(yaw)
     *   v_body_y = -v_world_x * sin(yaw) + v_world_y * cos(yaw)
     *
     * @param vx_world 世界坐标系 X 速度
     * @param vy_world 世界坐标系 Y 速度
     * @param yaw 机器人航向角
     * @param vx_body [out] 机器人坐标系 X 速度
     * @param vy_body [out] 机器人坐标系 Y 速度
     */
    static void worldToBody(double vx_world, double vy_world, double yaw,
                            double& vx_body, double& vy_body);

    /**
     * @brief 角度归一化到 [-π, π]
     *
     * @param angle 输入角度 [rad]
     * @return 归一化后的角度 [rad]
     */
    static double normalizeAngle(double angle);

    // =========================================================================
    // 可视化函数
    // =========================================================================

    /**
     * @brief 发布预测轨迹用于可视化
     *
     * @param predicted_states 预测状态序列
     */
    void publishPredictedPath(const std::vector<StateVector>& predicted_states);

    /**
     * @brief 发布参考轨迹用于可视化
     *
     * @param t_start 起始时间
     */
    void publishReferencePath(double t_start);

    // =========================================================================
    // 动态调参
    // =========================================================================

    /**
     * @brief 动态调参回调 (rqt_reconfigure / dynparam)
     *
     * 本回调运行在 ros::spin 线程, 只把新权重存入 pending 缓存并置标志;
     * 真正的 MpcWrapper::set_weights() 由控制线程在 applyPendingWeights() 中执行,
     * 避免与 computeVelocityCommands() 里的 solve() 并发争用 OSQP 求解器。
     *
     * @param cfg   新配置 (含 q_* / r_* 九个权重)
     * @param level 位掩码, 本实现不使用
     */
    void reconfigureCallback(dx_local_planner::DxLocalPlannerConfig& cfg, uint32_t level);

    /**
     * @brief 在控制线程中落地动态调参请求
     */
    void applyPendingWeights();

    /**
     * @brief 求机器人在轨迹上的投影时间（最近点）
     *
     * 在 [t_hint, t_hint + 2s] 内粗扫 + 邻域细化，取距离最小的 t。
     * 调用方需保证 t_hint 单调不减，避免轨迹自交时跳段。
     *
     * @param x,y    机器人当前位置（map 系）
     * @param t_hint 搜索起点（通常为上一周期的结果）
     * @return 投影时间 [s]
     */
    double nearestTrajTime(double x, double y, double t_hint) const;

    /**
     * @brief 推进参考时间 t_ref_
     *
     * 落后过多（lag 或横向偏差超阈值）时冻结 t_ref_，使参考不再随时间表前移；
     * 追上后恢复推进。双阈值滞回，避免走走停停。
     *
     * @param x,y    机器人当前位置（map 系）
     * @param t_wall 自收到轨迹以来的墙钟时间 [s]
     * @param t_total 轨迹总时长 [s]
     * @param dt_call 距上次调用的间隔 [s]
     */
    void updateReferenceTime(double x, double y, double t_wall, double t_total,
                             double dt_call);

   protected:
    // =========================================================================
    // 节点和 ROS 组件
    // =========================================================================

    /// 父节点弱指针
    ros::NodeHandle nh_;

    /// 插件名称
    std::string plugin_name_;

    /// 日志器
    std::string logger_{"DxLocalPlanner"};

    /// TF2 缓冲区
    tf2_ros::Buffer* tf_;

    /// Costmap
    costmap_2d::Costmap2DROS* costmap_ros_;

    // =========================================================================
    // 订阅器和发布器
    // =========================================================================

    /// dx 全局规划器多项式轨迹订阅器
    ros::Subscriber dx_traj_sub_;

    ros::Subscriber odom_sub_;

    /// 小陀螺使能服务端
    ros::ServiceServer enable_gyro_server_;

    ros::ServiceServer yaw_hold_server_;

    /// 预测路径发布器（可视化）
    ros::Publisher predicted_path_pub_;

    /// 参考路径发布器（可视化）
    ros::Publisher reference_path_pub_;

    // =========================================================================
    // MPC 相关
    // =========================================================================

    /// MPC 求解器封装
    std::unique_ptr<MpcWrapper> mpc_wrapper_;

    /// 动态调参服务端 (rqt_reconfigure / dynparam)
    std::unique_ptr<dynamic_reconfigure::Server<DxLocalPlannerConfig>> d_srv_;

    /// 动态调参跨线程交接区: 回调线程只写 pending_*, 控制线程只读并落地
    std::mutex weight_mutex_;

    /// 是否存在待落地的权重更新
    bool weights_pending_{false};

    /// 待落地权重 (Q 对角 6 项)
    std::array<double, kStateSize> pending_q_{};

    /// 待落地权重 (R 对角 3 项)
    std::array<double, kInputSize> pending_r_{};

    // =========================================================================
    // 多项式轨迹数据
    // =========================================================================

    /// 轨迹数据互斥锁
    mutable std::mutex traj_mutex_;

    /// 缓存的多项式轨迹段
    std::vector<MincoSegment> minco_segments_;

    /// 轨迹起始时间戳
    ros::Time traj_start_time_;

    /// 轨迹总持续时间 [s]
    double traj_total_duration_{0.0};

    /// 轨迹是否有效
    bool traj_valid_{false};

    /// 轨迹 ID（用于检测更新）
    uint32_t traj_id_{0};

    // =========================================================================
    // 参数
    // =========================================================================

    /// 轨迹超时时间 [s]，超过此时间未更新则停止
    double traj_timeout_{1.0};

    /// 最大线速度 [m/s]
    double max_vel_{6.0};

    /// 最大角速度 [rad/s]
    double max_omega_{5.5};

    /// 最大线加速度 [m/s²]
    double max_acc_{6.0};

    /// 最大角加速度 [rad/s²]
    double max_alpha_{3.0};

    /// 控制器频率 [Hz]
    double control_frequency_{100.0};

    /// TF 转换容差
    ros::Duration transform_tolerance_;

    /// 权重矩阵 Q (状态)
    std::vector<double> weight_q_;

    /// 权重矩阵 R (控制)
    std::vector<double> weight_r_;

    /// 参考时间基：实际用于采样参考轨迹（替代裸的墙钟时间）
    double t_ref_{0.0};

    /// 上周期机器人投影到轨迹上的时间（最近点搜索窗口 + 单调性）
    double t_geom_prev_{0.0};

    /// 参考时间是否处于冻结状态
    bool ref_holding_{false};

    /// t_ref_ 上次前进的时刻（卡死检测用）
    ros::Time last_progress_time_;

    /// 落后参考点超过该秒数则冻结参考时间
    double hold_lag_{0.4};

    /// 落后参考点小于该秒数则恢复推进
    double go_lag_{0.2};

    /// 冻结且车辆静止持续该秒数则上报失败 [s]
    double stuck_timeout_{5.0};

    /// 是否启用航向跟踪
    bool enable_yaw_tracking_{false};

    /// 参考航向角（当禁用航向跟踪时使用）
    double reference_yaw_{0.0};

    /// 小陀螺自转角速度 [rad/s], 0 = 关闭
    double gyro_speed_{0.0};

    /// 航向保持是否激活
    std::atomic<bool> yaw_hold_active_{false};

    /// 航向保持的目标航向 [rad]
    std::atomic<double> yaw_hold_target_{0.0};

    std::string odom_topic_{"/odom"};

    /// dx 全局规划器多项式轨迹话题
    std::string dx_traj_topic_{"/move_base_flex/DxGlobalPlanner/traj_poly"};

    std::mutex odom_mutex_;

    double odom_vx_body_{0.0};

    double odom_vy_body_{0.0};

    double odom_omega_{0.0};

    bool cancel_requested_{false} , goal_reached_{false};
    double goal_x_{INFINITY} , goal_y_{INFINITY} , position_tolerance_{0.1};

    /// 全局路径
    std::vector<geometry_msgs::PoseStamped> global_plan_;
};

}  // namespace dx_local_planner

#endif  // DX_LOCAL_PLANNER_DX_LOCAL_PLANNER_HPP_
