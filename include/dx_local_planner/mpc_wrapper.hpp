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

/**
 * @file mpc_wrapper.hpp
 * @brief 基于 OSQP 的 MPC 求解器封装层 (Layer 2)
 *
 * 本文件实现了对 OSQP 凸 QP 求解器的 C++ 封装，不包含任何 ROS 依赖。
 * 适用于全向轮移动机器人的动力学 MPC 轨迹跟踪控制。
 *
 * 因为动力学是线性双积分器、代价是二次、约束是 box, 整个 OCP 退化成一个凸 QP,
 * 直接用 OSQP 一步求解（等价于 acados SQP-RTI 对线性问题的一次迭代）。
 *
 * 动力学模型说明：
 * - 状态变量 (nx=6): [p_x, p_y, ψ, v_x, v_y, ω]^T
 *   - p_x, p_y: 世界坐标系下的位置 [m]
 *   - ψ: 航向角 (Yaw) [rad]
 *   - v_x, v_y: 世界坐标系下的速度 [m/s]
 *   - ω: 角速度 [rad/s]
 *
 * - 控制变量 (nu=3): [a_x, a_y, α]^T
 *   - a_x, a_y: 世界坐标系下的加速度 [m/s²]
 *   - α: 角加速度 [rad/s²]
 *
 * - 代价函数参考 (ny=9): [x; u] = [p_x, p_y, ψ, v_x, v_y, ω, a_x, a_y, α]
 * - 终端代价参考 (ny_e=6): [p_x, p_y, ψ, v_x, v_y, ω]
 *
 * 作者: Jinbo Liu
 * 日期: 2025.12.27
 */

#ifndef DX_LOCAL_PLANNER_MPC_WRAPPER_HPP_
#define DX_LOCAL_PLANNER_MPC_WRAPPER_HPP_

#include <array>
#include <cstring>
#include <iostream>
#include <memory>
#include <vector>
#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <ros/ros.h>

#include <OsqpEigen/OsqpEigen.h>

namespace dx_local_planner
{
  /// 预测时域步数 N
  static constexpr int kHorizonSteps = 40;

  /// 状态维度 nx = 6 [p_x, p_y, ψ, v_x, v_y, ω]
  static constexpr int kStateSize = 6;

  /// 控制维度 nu = 3 [a_x, a_y, α]
  static constexpr int kInputSize = 3;

  /// 路径代价参考维度 ny = nx + nu = 9
  static constexpr int kRefSize = kStateSize + kInputSize;

  /// 终端代价参考维度 ny_e = nx = 6
  static constexpr int kEndRefSize = kStateSize;

  /// 预测时域总时间 Tf [s]
  static constexpr double kPredictionHorizon = 2.0;

  /// MPC 采样时间 dt = Tf / N [s]
  static constexpr double kMpcTimestep = kPredictionHorizon / kHorizonSteps;

  /// 状态变量索引
  enum StateIndex
  {
    kPosX = 0, ///< 世界坐标系 X 位置
    kPosY = 1, ///< 世界坐标系 Y 位置
    kPsi = 2, ///< 航向角 (Yaw)
    kVelX = 3, ///< 世界坐标系 X 速度
    kVelY = 4, ///< 世界坐标系 Y 速度
    kOmega = 5 ///< 角速度
  };

  /// 控制变量索引
  enum InputIndex
  {
    kAccX = 0, ///< X 方向加速度
    kAccY = 1, ///< Y 方向加速度
    kAlpha = 2 ///< 角加速度
  };

  // =============================================================================
  // 类型定义
  // =============================================================================

  /// 状态向量类型 (6x1)
  using StateVector = Eigen::Matrix<double, kStateSize, 1>;

  /// 控制向量类型 (3x1)
  using InputVector = Eigen::Matrix<double, kInputSize, 1>;

  /// 路径参考向量类型 (9x1)
  using RefVector = Eigen::Matrix<double, kRefSize, 1>;

  /// 终端参考向量类型 (6x1)
  using EndRefVector = Eigen::Matrix<double, kEndRefSize, 1>;

  /// 状态权重矩阵类型 (6x6)
  using StateWeightMatrix = Eigen::Matrix<double, kStateSize, kStateSize>;

  /// 控制权重矩阵类型 (3x3)
  using InputWeightMatrix = Eigen::Matrix<double, kInputSize, kInputSize>;

  /// 路径代价权重矩阵类型 (9x9)
  using CostWeightMatrix = Eigen::Matrix<double, kRefSize, kRefSize>;

  // =============================================================================
  // MPC 求解器封装类
  // =============================================================================

  /**
   * @class MpcWrapper
   * @brief MPC核心算法包装
   */
  class MpcWrapper
  {
  public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW

    MpcWrapper();
    ~MpcWrapper();

    MpcWrapper(const MpcWrapper&) = delete;
    MpcWrapper& operator=(const MpcWrapper&) = delete;

    MpcWrapper(MpcWrapper&& other) noexcept;
    MpcWrapper& operator=(MpcWrapper&& other) noexcept;

    /**
     * @brief 初始化 OSQP 求解器
     * @return true 初始化成功
     * @return false 初始化失败
     */
    bool init();

    /**
     * @brief 检查求解器是否已初始化
     * @return true 已初始化
     * @return false 未初始化
     */
    [[nodiscard]] bool is_initialized() const
    {
      return is_initialized_;
    }

    /**
     * @brief 设置代价函数权重矩阵
     * @param Q 状态权重矩阵 (6x6)
     * @param R 控制权重矩阵 (3x3)
     */
    bool set_weights(const StateWeightMatrix& Q, const InputWeightMatrix& R);

    /**
     * @brief 设置终端代价权重矩阵
     * @param Q_e 终端状态权重矩阵 (6x6)
     */
    bool set_terminal_weights(const StateWeightMatrix& Q_e);

    /**
     * @brief 设置控制量约束（加速度限制）
     * @param a_max 最大线加速度 [m/s²]
     * @param alpha_max 最大角加速度 [rad/s²]
     */
    bool set_control_bounds(double a_max, double alpha_max);

    /**
     * @brief 设置速度状态约束
     * @param v_max 最大线速度 [m/s]
     * @param omega_max 最大角速度 [rad/s]
     */
    bool set_velocity_bounds(double v_max, double omega_max);

    /**
     * @brief 设置当前机器人状态（MPC 初始状态约束）
     * @param x 世界坐标系 X 位置 [m]
     * @param y 世界坐标系 Y 位置 [m]
     * @param psi 航向角 [rad]
     * @param vx 世界坐标系 X 速度 [m/s]
     * @param vy 世界坐标系 Y 速度 [m/s]
     * @param omega 角速度 [rad/s]
     */
    bool set_state(double x, double y, double psi, double vx, double vy,
                   double omega);

    /**
     * @brief 设置当前机器人状态（向量形式）
     * @param state 状态向量 [p_x, p_y, ψ, v_x, v_y, ω]^T
     */
    bool set_state(const StateVector& state);

    /**
     * @brief 设置预测时域内某一步的参考轨迹
     * @param stage 预测步索引 k ∈ [0, N]
     * @param ref_data 参考数据，k < N 时为 9 维，k == N 时为 6 维
     */
    bool set_reference(int stage, const double* ref_data);

    /**
     * @brief 设置路径代价参考（向量形式）
     * @param stage 预测步索引 k ∈ [0, N-1]
     * @param ref 参考向量 (9x1)
     */
    bool set_reference(int stage, const RefVector& ref);

    /**
     * @brief 设置终端代价参考
     * @param ref_e 终端参考向量 (6x1)
     */
    bool set_terminal_reference(const EndRefVector& ref_e);

    /**
     * @brief 求解 MPC QP 问题
     * @return 求解状态码
     */
    int solve();

    /**
     * @brief 获取求解时间
     * @return double 上一次 solve() 的耗时 [s]
     */
    [[nodiscard]]double get_solve_time() const
    {
      return solve_time_;
    }

    /**
     * @brief 获取预测时域步数 N
     */
    [[nodiscard]]static constexpr int get_horizon_steps() { return kHorizonSteps; }

    /**
     * @brief 获取 MPC 采样时间 dt (Tf / N)
     */
    [[nodiscard]]static constexpr double get_timestep() { return kMpcTimestep; }

    /**
     * @brief 获取最优控制量 u_0
     * @return InputVector 最优控制量 [a_x, a_y, α]^T
     */
    [[nodiscard]]InputVector get_optimal_control() const;

    /**
     * @brief 获取预测时域内某一步的控制量
     * @param stage 预测步索引 k ∈ [0, N-1]
     * @return InputVector 控制量 [a_x, a_y, α]^T
     */
    [[nodiscard]]InputVector get_control(int stage) const;

    /**
     * @brief 获取预测的下一个状态 x_3
     * @return StateVector 预测状态 [p_x, p_y, ψ, v_x, v_y, ω]^T
     */
    StateVector get_next_state() const;

    /**
     * @brief 获取预测时域内某一步的状态
     * @param stage 预测步索引 k ∈ [0, N]
     * @return StateVector 状态 [p_x, p_y, ψ, v_x, v_y, ω]^T
     */
    StateVector get_state(int stage) const;

    /**
     * @brief 获取所有预测状态（用于可视化）
     * @return std::vector<StateVector> 预测状态序列 [x_0, x_1, ..., x_N]
     */
    std::vector<StateVector> get_predicted_states() const;

    /**
     * @brief 获取所有预测控制（用于可视化）
     * @return std::vector<InputVector> 预测控制序列 [u_0, u_1, ..., u_{N-1}]
     */
    std::vector<InputVector> get_predicted_controls() const;

  private:
    OsqpEigen::Solver mpc_solver_; // osqp-eigen 求解器对象
    bool is_initialized_{false}; // 是否已初始化
    bool weights_dirty_{false}; // 权重矩阵是否被修改（需要重建 Hessian P）
    double solve_time_{0.0}; // 上一次求解耗时 [s]
    StateVector current_state_; // 当前状态缓存

    Eigen::Matrix<double, kStateSize, kStateSize> A_d_;
    Eigen::Matrix<double, kStateSize, kInputSize> B_d_;

    static constexpr int kQpVarN = kHorizonSteps * (kStateSize + kInputSize) + kStateSize; // QP 变量数

    static constexpr int kQpConM = kHorizonSteps * kStateSize + kStateSize +
      kHorizonSteps * 3 + kHorizonSteps * 3; // 约束行数

    Eigen::MatrixXd M_;
    Eigen::MatrixXd C_;
    Eigen::MatrixXd Qbar_;
    Eigen::MatrixXd Rbar_;
    Eigen::MatrixXd H_;
    Eigen::MatrixXd E_;
    Eigen::MatrixXd A_cstr_;
    Eigen::VectorXd g_qp_;

    Eigen::SparseMatrix<double> A_sp_;

    Eigen::MatrixXd Q_, P_, R_; //权重矩阵

    Eigen::VectorXd lb_; // 约束下界/上界
    Eigen::VectorXd ub_;

    Eigen::VectorXd z_sol_; // 最优解缓存

    double a_max_{15.0}; // 默认约束边界
    double alpha_max_{3.0};
    double v_max_{8.0};
    double omega_max_{3.5};

    std::vector<RefVector> path_refs_;
    EndRefVector terminal_ref_;

    void rebuild_solver();
  };
} // namespace dx_local_planner

#endif  // DX_LOCAL_PLANNER
