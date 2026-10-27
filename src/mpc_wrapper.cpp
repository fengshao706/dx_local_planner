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

#include "dx_local_planner/mpc_wrapper.hpp"

#include <algorithm>
#include <chrono>
#include <stdexcept>
#include <utility>

namespace dx_local_planner
{
  MpcWrapper::MpcWrapper()
  {
    // 初始化状态缓存
    current_state_.setZero();

    // 参考轨迹初始化为零
    path_refs_.resize(kHorizonSteps);
    for (auto& ref : path_refs_)
    {
      ref.setZero();
    }
    terminal_ref_.setZero();
  }

  MpcWrapper::~MpcWrapper()
  {
    // solver_ 是成员对象, 析构时自动释放其内部持有的 OSQP 求解器
    is_initialized_ = false;
  }

  // 移动构造函数
  MpcWrapper::MpcWrapper(MpcWrapper&& other) noexcept
    : mpc_solver_(std::move(other.mpc_solver_)),
      is_initialized_(other.is_initialized_),
      weights_dirty_(other.weights_dirty_),
      solve_time_(other.solve_time_),
      current_state_(other.current_state_),
      A_d_(other.A_d_),
      B_d_(other.B_d_),
      A_sp_(other.A_sp_),
      lb_(other.lb_),
      ub_(other.ub_),
      z_sol_(other.z_sol_),
      a_max_(other.a_max_),
      alpha_max_(other.alpha_max_),
      v_max_(other.v_max_),
      omega_max_(other.omega_max_),
      path_refs_(std::move(other.path_refs_)),
      terminal_ref_(other.terminal_ref_)
  {
    // 清空源对象
    other.is_initialized_ = false;
  }

  // 移动赋值运算符
  MpcWrapper& MpcWrapper::operator=(MpcWrapper&& other) noexcept
  {
    if (this != &other)
    {
      // 移动资源 (solver_ 移动赋值会先释放本对象原有求解器)
      mpc_solver_ = std::move(other.mpc_solver_);
      is_initialized_ = other.is_initialized_;
      weights_dirty_ = other.weights_dirty_;
      solve_time_ = other.solve_time_;
      current_state_ = other.current_state_;
      A_d_ = other.A_d_;
      B_d_ = other.B_d_;
      A_sp_ = other.A_sp_;
      lb_ = other.lb_;
      ub_ = other.ub_;
      z_sol_ = other.z_sol_;
      a_max_ = other.a_max_;
      alpha_max_ = other.alpha_max_;
      v_max_ = other.v_max_;
      omega_max_ = other.omega_max_;
      path_refs_ = std::move(other.path_refs_);
      terminal_ref_ = other.terminal_ref_;

      // 清空源对象
      other.is_initialized_ = false;
    }
    return *this;
  }

  bool MpcWrapper::init()
  {
    // 防止重复初始化
    if (is_initialized_)
    {
      std::cerr << "[MpcWrapper] Warning: solver already initialized, skip" << std::endl;
      return true;
    }

    const double dt = kMpcTimestep;

    Eigen::Matrix<double, kStateSize, kStateSize> Ac =
      Eigen::Matrix<double, kStateSize, kStateSize>::Zero();
    Eigen::Matrix<double, kStateSize, kInputSize> Bc =
      Eigen::Matrix<double, kStateSize, kInputSize>::Zero();
    Ac(0, 3) = 1.0; // ṗ_x = v_x
    Ac(1, 4) = 1.0; // ṗ_y = v_y
    Ac(2, 5) = 1.0; // ψ̇ = ω
    Bc(3, 0) = 1.0; // v̇_x = a_x
    Bc(4, 1) = 1.0; // v̇_y = a_y
    Bc(5, 2) = 1.0; // ω̇ = α

    A_d_ = Eigen::Matrix<double, kStateSize, kStateSize>::Identity() +
      dt * Ac;
    B_d_ = dt * Bc + (dt * dt / 2.0) * (Ac * Bc);

    M_.resize(kStateSize * (kHorizonSteps + 1), kStateSize);
    C_.resize((kHorizonSteps + 1) * kStateSize, kHorizonSteps * kInputSize);
    C_.setZero();

    std::vector<Eigen::Matrix<double, kStateSize, kStateSize>> Apow;
    Apow.resize(kHorizonSteps + 1);
    Apow[0] = Eigen::Matrix<double, kStateSize, kStateSize>::Identity();
    for (int i = 1; i <= kHorizonSteps; ++i)
    {
      Apow[i] = Apow[i - 1] * A_d_;
    }

    for (int k = 0; k < kHorizonSteps + 1; ++k)
    {
      M_.block(kStateSize * k, 0, kStateSize, kStateSize) = Apow[k]; //填充M矩阵
      for (int j = 0; j < k; ++j)
      {
        C_.block(kStateSize * k, kInputSize * j, kStateSize, kInputSize) = Apow[k - 1 - j] * B_d_; //填充C矩阵
      }
    }

    if (Q_.size() == 0)
    {
      const double default_q[kStateSize] = {400.0, 100.0, 10.0, 10.0, 10.0, 10.0};
      Q_ = Eigen::MatrixXd::Zero(kStateSize, kStateSize);
      for (int i = 0; i < kStateSize; ++i)
      {
        Q_(i, i) = default_q[i];
      }
    }
    if (R_.size() == 0)
    {
      const double default_r[kInputSize] = {1.0, 1.0, 0.5};
      R_ = Eigen::MatrixXd::Zero(kInputSize, kInputSize);
      for (int i = 0; i < kInputSize; ++i)
      {
        R_(i, i) = default_r[i];
      }
    }
    if (P_.size() == 0)
    {
      const double default_p[kStateSize] = {200.0, 200.0, 50.0, 20.0, 20.0, 10.0};
      P_ = Eigen::MatrixXd::Zero(kStateSize, kStateSize);
      for (int i = 0; i < kStateSize; ++i)
      {
        P_(i, i) = default_p[i];
      }
    }

    Qbar_ = Eigen::MatrixXd::Zero(kStateSize * (kHorizonSteps + 1), kStateSize * (kHorizonSteps + 1));
    for (int k = 0; k < kHorizonSteps; ++k)
    {
      Qbar_.block(kStateSize * k, kStateSize * k, kStateSize, kStateSize) = Q_;
    }
    Qbar_.block(kStateSize * kHorizonSteps, kStateSize * kHorizonSteps, kStateSize, kStateSize) = P_;

    Rbar_ = Eigen::MatrixXd::Zero(kInputSize * kHorizonSteps, kInputSize * kHorizonSteps);
    for (int k = 0; k < kHorizonSteps; ++k)
    {
      Rbar_.block(kInputSize * k, kInputSize * k, kInputSize, kInputSize) = R_;
    }

    H_ = 2.0 * (C_.transpose() * Qbar_ * C_ + Rbar_);
    E_ = C_.transpose() * Qbar_ * M_;

    const int n = kHorizonSteps * kInputSize;
    const int m = n;
    g_qp_.resize(n);
    g_qp_.setZero();

    A_cstr_ = Eigen::MatrixXd::Identity(m, n);

    lb_.resize(m);
    ub_.resize(m);
    for (int k = 0; k < kHorizonSteps; ++k)
    {
      for (int i = 0; i < kInputSize; ++i)
      {
        lb_(k * kInputSize + i) = (i == 2) ? -alpha_max_ : -a_max_;
        ub_(k * kInputSize + i) = (i == 2) ? alpha_max_ : a_max_;
      }
    }

    Eigen::SparseMatrix<double> H_sparse = H_.sparseView();
    Eigen::SparseMatrix<double> A_cstr_sparse = A_cstr_.sparseView();
    mpc_solver_.settings()->setVerbosity(false);
    mpc_solver_.settings()->setWarmStart(true);

    mpc_solver_.settings()->setScaling(0);
    mpc_solver_.data()->setNumberOfVariables(kHorizonSteps * kInputSize); //求解的未知数的个数，每一步的U都要求解
    mpc_solver_.data()->setNumberOfConstraints(kHorizonSteps * kInputSize);
    mpc_solver_.data()->setHessianMatrix(H_sparse);
    mpc_solver_.data()->setGradient(g_qp_);
    mpc_solver_.data()->setLinearConstraintsMatrix(A_cstr_sparse);
    mpc_solver_.data()->setLowerBound(lb_);
    mpc_solver_.data()->setUpperBound(ub_);

    if (!mpc_solver_.initSolver())
    {
      ROS_ERROR("osqp-eigen initialize failed");
      return false;
    }

    is_initialized_ = true;
    return true;
  }

  void MpcWrapper::rebuild_solver()
  {
    if (mpc_solver_.isInitialized())
    {
      mpc_solver_.clearSolver();
    }

    for (int k = 0; k < kHorizonSteps; ++k)
    {
      Qbar_.block(kStateSize * k, kStateSize * k, kStateSize, kStateSize) = Q_;
    }
    Qbar_.block(kStateSize * kHorizonSteps, kStateSize * kHorizonSteps, kStateSize, kStateSize) = P_;

    for (int k = 0; k < kHorizonSteps; ++k)
    {
      Rbar_.block(kInputSize * k, kInputSize * k, kInputSize, kInputSize) = R_;
    }

    H_ = 2.0 * (C_.transpose() * Qbar_ * C_ + Rbar_);
    E_ = C_.transpose() * Qbar_ * M_;

    mpc_solver_.data()->clearHessianMatrix();
    Eigen::SparseMatrix<double> H_sparse = H_.sparseView();
    if (!mpc_solver_.data()->setHessianMatrix(H_sparse))
    {
      std::cerr << "[MpcWrapper] Error: setHessianMatrix failed" << std::endl;
      weights_dirty_ = false;
      return;
    }

    if (!mpc_solver_.initSolver())
    {
      std::cerr << "[MpcWrapper] Error: OSQP initSolver failed" << std::endl;
    }
    weights_dirty_ = false;
    ROS_INFO("[MpcWrapper] Rebuild solver successful");
  }

  bool MpcWrapper::set_weights(const StateWeightMatrix& Q,
                               const InputWeightMatrix& R)
  {
    if (!is_initialized_)
    {
      std::cerr << "[MpcWrapper] Error: solver not initialized" << std::endl;
      return false;
    }

    Q_ = Q;
    R_ = R;

    weights_dirty_ = true;
    rebuild_solver();

    return true;
  }

  bool MpcWrapper::set_terminal_weights(const StateWeightMatrix& P)
  {
    if (!is_initialized_)
    {
      std::cerr << "[MpcWrapper] Error: solver not initialized" << std::endl;
      return false;
    }

    P_ = P;

    weights_dirty_ = true;
    rebuild_solver();

    return true;
  }

  bool MpcWrapper::set_control_bounds(double a_max, double alpha_max)
  {
    if (!is_initialized_)
    {
      std::cerr << "[MpcWrapper] Error: solver not initialized" << std::endl;
      return false;
    }

    a_max_ = a_max;
    alpha_max_ = alpha_max;

    for (int k = 0; k < kHorizonSteps; ++k)
    {
      for (int i = 0; i < kInputSize; ++i)
      {
        const int row = k * kInputSize + i;
        lb_(row) = (i == 2) ? -alpha_max_ : -a_max_;
        ub_(row) = (i == 2) ? alpha_max_ : a_max_;
      }
    }

    mpc_solver_.updateBounds(lb_, ub_);
    ROS_INFO("-----Update bounds-----");
    return true;
  }

  bool MpcWrapper::set_velocity_bounds(double v_max, double omega_max)
  {
    if (!is_initialized_)
    {
      std::cerr << "[MpcWrapper] Error: solver not initialized" << std::endl;
      return false;
    }

    v_max_ = v_max;
    omega_max_ = omega_max;

    return true;
  }

  bool MpcWrapper::set_state(double x, double y, double psi, double vx, double vy,
                             double omega)
  {
    StateVector state;
    state << x, y, psi, vx, vy, omega;
    return set_state(state);
  }

  bool MpcWrapper::set_state(const StateVector& state)
  {
    if (!is_initialized_)
    {
      std::cerr << "[MpcWrapper] Error: solver not initialized" << std::endl;
      return false;
    }
    current_state_ = state;
    return true;
  }

  bool MpcWrapper::set_reference(int stage, const double* ref_data)
  {
    if (!is_initialized_)
    {
      std::cerr << "[MpcWrapper] Error: solver not initialized" << std::endl;
      return false;
    }

    if (stage < 0 || stage > kHorizonSteps)
    {
      std::cerr << "[MpcWrapper] Error: invalid stage index " << stage << std::endl;
      return false;
    }

    if (stage < kHorizonSteps)
    {
      // 路径代价参考 (k = 0, ..., N-1)
      // y_ref = [p_x, p_y, ψ, v_x, v_y, ω, a_x, a_y, α]
      std::copy(ref_data, ref_data + kRefSize, path_refs_[stage].data());
    }
    else
    {
      // 终端代价参考 (k = N)
      // y_ref_e = [p_x, p_y, ψ, v_x, v_y, ω]
      std::copy(ref_data, ref_data + kEndRefSize, terminal_ref_.data());
    }

    return true;
  }

  bool MpcWrapper::set_reference(int stage, const RefVector& ref)
  {
    return set_reference(stage, ref.data());
  }

  bool MpcWrapper::set_terminal_reference(const EndRefVector& ref_e)
  {
    return set_reference(kHorizonSteps, ref_e.data());
  }

  int MpcWrapper::solve()
  {
    if (!is_initialized_)
    {
      std::cerr << "[MpcWrapper] Error: solver not initialized" << std::endl;
      return -1;
    }

    if (weights_dirty_)
    {
      rebuild_solver();
      if (!mpc_solver_.isInitialized())
      {
        return -1;
      }
    }

    Eigen::VectorXd Xgoal(kStateSize * (kHorizonSteps + 1)); // 246
    Xgoal.setZero();
    Eigen::VectorXd Ugoal(kInputSize * kHorizonSteps); // 120
    Ugoal.setZero();
    for (int k = 0; k < kHorizonSteps; ++k)
    {
      Xgoal.segment(k * kStateSize, kStateSize) = path_refs_[k].head(kStateSize); // 取 6 个状态
      Ugoal.segment(k * kInputSize, kInputSize) = path_refs_[k].tail(kInputSize); // 取 3 个控制
    }
    Xgoal.segment(kHorizonSteps * kStateSize, kStateSize) = terminal_ref_;

    g_qp_ = 2.0 * E_ * current_state_ - 2.0 * C_.transpose() * Qbar_ * Xgoal - 2.0 * Rbar_ * Ugoal;

    // 记录求解开始时间
    auto start_time = std::chrono::high_resolution_clock::now();

    mpc_solver_.updateGradient(g_qp_);
    const OsqpEigen::ErrorExitFlag error = mpc_solver_.solveProblem();

    // 记录求解结束时间
    auto end_time = std::chrono::high_resolution_clock::now();
    solve_time_ =
      std::chrono::duration<double>(end_time - start_time).count();

    const OsqpEigen::Status status = mpc_solver_.getStatus();
    if (error == OsqpEigen::ErrorExitFlag::NoError &&
      (status == OsqpEigen::Status::Solved ||
        status == OsqpEigen::Status::SolvedInaccurate))
    {
      z_sol_ = mpc_solver_.getSolution();
      return 0;
    }
    std::cerr << "[MpcWrapper] Warning: OSQP did not converge (status="
      << static_cast<int>(status) << ")" << std::endl;
    return static_cast<int>(status);
  }

  InputVector MpcWrapper::get_control(int stage) const
  {
    InputVector u;
    u.setZero();

    if (!is_initialized_)
    {
      std::cerr << "[MpcWrapper] Error: solver not initialized" << std::endl;
      return u;
    }

    if (stage < 0 || stage >= kHorizonSteps)
    {
      std::cerr << "[MpcWrapper] Error: invalid stage index " << stage << std::endl;
      return u;
    }

    const int off = kInputSize * stage;
    for (int i = 0; i < kInputSize; ++i)
    {
      u[i] = z_sol_[off + i];
    }

    return u;
  }

  StateVector MpcWrapper::get_state(int stage) const
  {
    StateVector x;
    x.setZero();

    if (!is_initialized_)
    {
      std::cerr << "[MpcWrapper] Error: solver not initialized" << std::endl;
      return x;
    }

    if (stage < 0 || stage > kHorizonSteps)
    {
      std::cerr << "[MpcWrapper] Error: invalid stage index " << stage << std::endl;
      return x;
    }

    x = M_.block(kStateSize * stage, 0, kStateSize, kStateSize) * current_state_
      + C_.block(kStateSize * stage, 0, kStateSize, z_sol_.size()) * z_sol_;

    return x;
  }

  std::vector<StateVector> MpcWrapper::get_predicted_states() const
  {
    std::vector<StateVector> states(kHorizonSteps + 1);

    if (!is_initialized_)
    {
      std::cerr << "[MpcWrapper] Error: solver not initialized" << std::endl;
      return states;
    }

    for (int k = 0; k <= kHorizonSteps; ++k)
    {
      states[k] = M_.block(kStateSize * k, 0, kStateSize, kStateSize) * current_state_
        + C_.block(kStateSize * k, 0, kStateSize, z_sol_.size()) * z_sol_;
    }

    return states;
  }

  std::vector<InputVector> MpcWrapper::get_predicted_controls() const
  {
    std::vector<InputVector> controls(kHorizonSteps);

    if (!is_initialized_)
    {
      std::cerr << "[MpcWrapper] Error: solver not initialized" << std::endl;
      return controls;
    }

    for (int k = 0; k < kHorizonSteps; ++k)
    {
      controls[k] = z_sol_.segment(kInputSize * k, kInputSize);
    }

    return controls;
  }

  InputVector MpcWrapper::get_optimal_control() const { return get_control(0); }

  StateVector MpcWrapper::get_next_state() const { return get_state(3); }
} // namespace dx_local_planner
