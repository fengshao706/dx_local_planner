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

#include "dx_local_planner/dx_local_planner.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <tf2_geometry_msgs/tf2_geometry_msgs.h>

#include "pluginlib/class_list_macros.h"
#include <mbf_msgs/ExePathResult.h>

namespace dx_local_planner
{
  void DxLocalPlanner::initialize(std::string name, tf2_ros::Buffer* tf,
                                     costmap_2d::Costmap2DROS* costmap_ros)
  {
    nh_ = ros::NodeHandle("~");

    costmap_ros_ = costmap_ros;
    tf_ = tf;
    plugin_name_ = name;

    ROS_INFO_NAMED(nh_.getNamespace(), "[%s] configure mpc controller...", plugin_name_.c_str());

    nh_.param("trajectory_timeout", traj_timeout_, 1.0);

    nh_.param("max_velocity", max_vel_, 8.0);
    nh_.param("max_omega", max_omega_, 5.5);
    nh_.param("max_acceleration", max_acc_, 6.0);
    nh_.param("max_alpha", max_alpha_, 4.0);

    nh_.param("ref_stuck_timeout", stuck_timeout_, 5.0);

    nh_.param("enable_yaw_tracking", enable_yaw_tracking_,
              false);
    nh_.param("reference_yaw", reference_yaw_, 0.0);

    double transform_tolerance = 0.1;
    nh_.param("transform_tolerance", transform_tolerance,
              0.1);
    transform_tolerance_ = ros::Duration(transform_tolerance);

    nh_.param("controller_frequency", control_frequency_, 100.0);

    nh_.param("odom_topic", odom_topic_,
              std::string("/odom"));

    nh_.param("dx_traj_topic", dx_traj_topic_,
              std::string("/move_base_flex/DxGlobalPlanner/traj_poly"));

    mpc_wrapper_ = std::make_unique<MpcWrapper>();
    if (!mpc_wrapper_->init())
    {
      throw std::runtime_error("MPC solver init failed !");
    }

    ros::NodeHandle dyn_nh(nh_, plugin_name_);
    d_srv_.reset();
    d_srv_ = std::make_unique<dynamic_reconfigure::Server<DxLocalPlannerConfig>>(dyn_nh);
    dynamic_reconfigure::Server<DxLocalPlannerConfig>::CallbackType reconf_cb =
      [this](DxLocalPlannerConfig& cfg, uint32_t level) { reconfigureCallback(cfg, level); };
    d_srv_->setCallback(reconf_cb);
    ROS_INFO_NAMED(logger_, "[%s] Dynamic reconfigure server started on %s", plugin_name_.c_str(),
                   dyn_nh.getNamespace().c_str());

    mpc_wrapper_->set_control_bounds(max_acc_, max_alpha_);
    mpc_wrapper_->set_velocity_bounds(max_vel_, max_omega_);

    dx_traj_sub_ = nh_.subscribe(
      dx_traj_topic_, 10,
      &DxLocalPlanner::dxPolynomialTrajectoryCallback, this);

    odom_sub_ = nh_.subscribe(odom_topic_, 10,
                              &DxLocalPlanner::odomCallback, this);

    enable_gyro_server_ = nh_.advertiseService("/enable_gyro",
                                               &DxLocalPlanner::enableGyro, this);

    yaw_hold_server_ = nh_.advertiseService("enable_yaw_hold",
                                            &DxLocalPlanner::enableYawHold, this);

    predicted_path_pub_ = nh_.advertise<visualization_msgs::MarkerArray>(
      plugin_name_ + "/predicted_path", 10);
    reference_path_pub_ = nh_.advertise<visualization_msgs::MarkerArray>(
      plugin_name_ + "/reference_path", 10);

    ROS_INFO_NAMED(logger_,
                   "[%s] Config complete: max_vel=%.2f, max_omega=%.2f, max_acc=%.2f, max_alpha=%.2f, "
                   "ref_stuck_timeout=%.2f, "
                   "enable_yaw_tracking=%d, reference_yaw=%.3f, transform_tolerance=%.3f, "
                   "odom_topic=%s, dx_traj_topic=%s",
                   plugin_name_.c_str(), max_vel_, max_omega_, max_acc_, max_alpha_,
                   stuck_timeout_,
                   static_cast<int>(enable_yaw_tracking_), reference_yaw_,
                   transform_tolerance_.toSec(), odom_topic_.c_str(), dx_traj_topic_.c_str());
  }

  void DxLocalPlanner::cleanup()
  {
    ROS_INFO_NAMED(logger_, "[%s] Cleaning...", nh_.getNamespace().c_str());
    dx_traj_sub_.shutdown();
    odom_sub_.shutdown();
    predicted_path_pub_.shutdown();
    reference_path_pub_.shutdown();
    d_srv_.reset();
    mpc_wrapper_.reset();
  }

  void DxLocalPlanner::reconfigureCallback(DxLocalPlannerConfig& cfg, uint32_t /*level*/)
  {
    std::lock_guard<std::mutex> lock(weight_mutex_);
    pending_q_ = {cfg.q_px, cfg.q_py, cfg.q_psi, cfg.q_vx, cfg.q_vy, cfg.q_omega};
    pending_r_ = {cfg.r_ax, cfg.r_ay, cfg.r_alpha};
    weights_pending_ = true;
  }

  void DxLocalPlanner::applyPendingWeights()
  {
    std::array<double, kStateSize> q{};
    std::array<double, kInputSize> r{};
    {
      std::lock_guard<std::mutex> lock(weight_mutex_);
      if (!weights_pending_)
      {
        return;
      }
      q = pending_q_;
      r = pending_r_;
      weights_pending_ = false;
    }

    const std::vector<double> q_vec(q.begin(), q.end());
    const std::vector<double> r_vec(r.begin(), r.end());
    if (q_vec == weight_q_ && r_vec == weight_r_)
    {
      return;
    }

    StateWeightMatrix Q = StateWeightMatrix::Zero();
    InputWeightMatrix R = InputWeightMatrix::Zero();
    for (int i = 0; i < kStateSize; ++i)
    {
      Q(i, i) = q_vec[i];
    }
    for (int i = 0; i < kInputSize; ++i)
    {
      R(i, i) = r_vec[i];
    }

    if (!mpc_wrapper_->set_weights(Q, R))
    {
      ROS_WARN_NAMED(logger_, "[%s] Failed to apply dynamic weights", plugin_name_.c_str());
      return;
    }

    mpc_wrapper_->set_control_bounds(max_acc_, max_alpha_);

    weight_q_ = q_vec;
    weight_r_ = r_vec;
    ROS_INFO_NAMED(logger_,
                   "[%s] MPC weights updated: Q=[%.1f, %.1f, %.1f, %.1f, %.1f, %.1f] "
                   "R=[%.2f, %.2f, %.2f]",
                   plugin_name_.c_str(), q_vec[0], q_vec[1], q_vec[2], q_vec[3], q_vec[4],
                   q_vec[5], r_vec[0], r_vec[1], r_vec[2]);
  }

  double DxLocalPlanner::nearestTrajTime(double x, double y, double t_hint) const
  {
    const double step = MpcWrapper::get_timestep() * 0.5;
    const double window = 2.0;

    double best_t = t_hint;
    double best_d = std::numeric_limits<double>::max();
    for (double t = t_hint; t <= t_hint + window; t += step)
    {
      const TrajectoryState s = sampleTrajectory(t);
      const double d = std::hypot(s.x - x, s.y - y);
      if (d < best_d)
      {
        best_d = d;
        best_t = t;
      }
    }

    const double lo = std::max(t_hint, best_t - step);
    for (double t = lo; t <= best_t + step; t += step / 5.0)
    {
      const TrajectoryState s = sampleTrajectory(t);
      const double d = std::hypot(s.x - x, s.y - y);
      if (d < best_d)
      {
        best_d = d;
        best_t = t;
      }
    }

    return best_t;
  }

  void DxLocalPlanner::updateReferenceTime(double x, double y, double t_total)
  {
    double t_geom = nearestTrajTime(x, y, t_geom_prev_);
    if (t_geom < t_geom_prev_)
    {
      t_geom = t_geom_prev_;
    }
    if (t_geom > t_total)
    {
      t_geom = t_total;
    }

    if (t_geom > t_geom_prev_ + 1e-3)
    {
      last_progress_time_ = ros::Time::now();
    }
    t_geom_prev_ = t_geom;

    t_ref_ = t_geom;
  }

  uint32_t DxLocalPlanner::computeVelocityCommands(
    const geometry_msgs::PoseStamped& cur_pose,
    const geometry_msgs::TwistStamped& cur_vel,
    geometry_msgs::TwistStamped& cmd_vel_out,
    std::string&)
  {
    if (cancel_requested_ == true)
    {
      cmd_vel_out.twist.linear.x = 0.0;
      cmd_vel_out.twist.linear.y = 0.0;
      cmd_vel_out.twist.angular.z = gyro_speed_;
      cmd_vel_out.header.stamp = ros::Time::now();
      cmd_vel_out.header.frame_id = "base_link";
      global_plan_.clear();
      goal_x_ = INFINITY;
      goal_y_ = INFINITY;
      goal_reached_ = true;
      return mbf_msgs::ExePathResult::CANCELED;
    }

    if (std::hypot(cur_pose.pose.position.x - goal_x_, cur_pose.pose.position.y - goal_y_) < position_tolerance_)
    {
      cmd_vel_out.twist.linear.x = 0.0;
      cmd_vel_out.twist.linear.y = 0.0;
      cmd_vel_out.twist.angular.z = gyro_speed_;
      cmd_vel_out.header.stamp = ros::Time::now();
      cmd_vel_out.header.frame_id = "base_link";
      global_plan_.clear();
      goal_x_ = INFINITY;
      goal_y_ = INFINITY;
      goal_reached_ = true;
      return mbf_msgs::ExePathResult::SUCCESS;
    }

    geometry_msgs::PoseStamped pose;
    costmap_ros_->getRobotPose(pose);

    geometry_msgs::Twist velocity;
    {
      std::lock_guard<std::mutex> lock(odom_mutex_);
      velocity.linear.x = odom_vx_body_;
      velocity.linear.y = odom_vy_body_;
      velocity.angular.z = odom_omega_;
    }

    geometry_msgs::TwistStamped cmd_vel;
    cmd_vel.header = pose.header;
    cmd_vel.header.frame_id = "base_link";
    cmd_vel.header.stamp = ros::Time::now();
    cmd_vel.twist.linear.x = 0.0;
    cmd_vel.twist.linear.y = 0.0;
    cmd_vel.twist.angular.z = 0.0;

    {
      std::lock_guard<std::mutex> lock(traj_mutex_);

      if (!traj_valid_)
      {
        ROS_WARN_THROTTLE_NAMED(2, logger_, "[%s] Invalid trajectory, output zero speed",
                                plugin_name_.c_str());
        cmd_vel_out = cmd_vel;
        return mbf_msgs::ExePathResult::NO_VALID_CMD;
      }
    }

    geometry_msgs::PoseStamped robot_pose_map;

    if (pose.header.frame_id != "map")
    {
      try
      {
        auto transform = tf_->lookupTransform("map", pose.header.frame_id,
                                              ros::Time(0));
        tf2::doTransform(pose, robot_pose_map, transform);
      }
      catch (const tf2::TransformException& ex)
      {
        ROS_ERROR_THROTTLE_NAMED(
          2, logger_,
          "[%s] Unable to convert robot posture to map (TF Error: %s)",
          plugin_name_.c_str(), ex.what());
        robot_pose_map = pose;
      }
    }
    else
    {
      robot_pose_map = pose;
    }

    double x = robot_pose_map.pose.position.x;
    double y = robot_pose_map.pose.position.y;
    double yaw = tf2::getYaw(robot_pose_map.pose.orientation);

    double vx_body = velocity.linear.x;
    double vy_body = velocity.linear.y;
    double omega = velocity.angular.z;

    if ((ros::Time::now() - last_progress_time_).toSec() > stuck_timeout_ &&
        std::hypot(vx_body, vy_body) < 0.05)
    {
      ROS_WARN_THROTTLE_NAMED(2, logger_, "[%s] robot stuck for %.2fs, report ROBOT_STUCK",
                              plugin_name_.c_str(), stuck_timeout_);
      return mbf_msgs::ExePathResult::ROBOT_STUCK;
    }

    static double last_cmd_vx_world = 0.0;
    static double last_cmd_vy_world = 0.0;
    static double last_cmd_omega = 0.0;
    static ros::Time last_call_time = ros::Time::now();

    ros::Time current_time = ros::Time::now();
    double dt_call = (current_time - last_call_time).toSec();
    last_call_time = current_time;

    if (dt_call > 0.5)
    {
      bodyToWorld(vx_body, vy_body, yaw, last_cmd_vx_world, last_cmd_vy_world);
      last_cmd_omega = omega;
      ROS_WARN_NAMED(logger_, "[%s] Control gap %.2fs, velocity anchor reset to measured odometry",
                     plugin_name_.c_str(), dt_call);
    }

    applyPendingWeights();

    mpc_wrapper_->set_state(x, y, yaw, last_cmd_vx_world, last_cmd_vy_world,
                            last_cmd_omega);

    double traj_dur = 0.0;
    {
      std::lock_guard<std::mutex> lock(traj_mutex_);
      traj_dur = traj_total_duration_;
    }
    updateReferenceTime(x, y, traj_dur);
    const double t_current = t_ref_;

    const int N = MpcWrapper::get_horizon_steps();
    const double dt = MpcWrapper::get_timestep();

    for (int k = 0; k <= N; ++k)
    {
      double t_k = t_current + k * dt;
      TrajectoryState ref_state = sampleTrajectory(t_k);
      double psi_ref;
      double omega_ref = 0.0;
      double alpha_ref = 0.0;

      ROS_INFO_THROTTLE(0.5,"gyro_speed is : %lf",gyro_speed_);
      if (gyro_speed_ != 0.0)
      {
        psi_ref = yaw + gyro_speed_ * (k * dt);
        omega_ref = gyro_speed_;
      }
      else if (yaw_hold_active_.load())
      {
        const double yaw_target = yaw_hold_target_.load();
        psi_ref = yaw + normalizeAngle(yaw_target - yaw);
      }
      else if (enable_yaw_tracking_)
      {
        double vel_norm = std::hypot(ref_state.vx, ref_state.vy);
        if (vel_norm > 0.1)
        {
          psi_ref = std::atan2(ref_state.vy, ref_state.vx);
        }
        else
        {
          psi_ref = yaw;
        }
      }
      else
      {
        psi_ref = reference_yaw_;
      }

      if (k < N)
      {
        RefVector yref;
        yref << ref_state.x, ref_state.y, psi_ref, ref_state.vx,
          ref_state.vy, omega_ref, ref_state.ax, ref_state.ay, alpha_ref;

        mpc_wrapper_->set_reference(k, yref);
      }
      else
      {
        EndRefVector yref_e;
        yref_e << ref_state.x, ref_state.y, psi_ref, ref_state.vx,
          ref_state.vy, omega_ref;

        mpc_wrapper_->set_terminal_reference(yref_e);
      }
    }

    int status = mpc_wrapper_->solve();

    if (status != 0)
    {
      ROS_WARN_NAMED(logger_, "[%s] MPC solution failed (status=%d)，Output zero speed",
                     nh_.getNamespace().c_str(), status);
      cmd_vel_out = cmd_vel;
      return mbf_msgs::ExePathResult::NO_VALID_CMD;
    }

    StateVector x_next = mpc_wrapper_->get_next_state();

    double vx_cmd_world = x_next(kVelX);
    double vy_cmd_world = x_next(kVelY);
    double omega_cmd = x_next(kOmega);

    last_cmd_vx_world = vx_cmd_world;
    last_cmd_vy_world = vy_cmd_world;
    last_cmd_omega = omega_cmd;

    double vx_cmd_body, vy_cmd_body;
    worldToBody(vx_cmd_world, vy_cmd_world, yaw, vx_cmd_body, vy_cmd_body);

    cmd_vel.twist.linear.x = vx_cmd_body;
    cmd_vel.twist.linear.y = vy_cmd_body;
    cmd_vel.twist.angular.z = omega_cmd;

    publishPredictedPath(mpc_wrapper_->get_predicted_states());
    publishReferencePath(t_current);

    cmd_vel_out = cmd_vel;
    return static_cast<uint32_t>(1);
  }

  bool DxLocalPlanner::isGoalReached(double dist_tolerance,
                                        double /*angle_tolerance*/)
  {
    if (goal_reached_)
      return true;

    if (!std::isfinite(goal_x_) || !std::isfinite(goal_y_))
      return false;

    geometry_msgs::PoseStamped pose;
    costmap_ros_->getRobotPose(pose);
    double dist = std::hypot(pose.pose.position.x - goal_x_,
                             pose.pose.position.y - goal_y_);
    return dist < dist_tolerance;
  }

  bool DxLocalPlanner::cancel()
  {
    cancel_requested_ = true;
    return true;
  }

  bool DxLocalPlanner::setPlan(
    const std::vector<geometry_msgs::PoseStamped>& orig_global_plan)
  {
    global_plan_ = orig_global_plan;

    if (!global_plan_.empty())
    {
      goal_x_ = global_plan_.back().pose.position.x;
      goal_y_ = global_plan_.back().pose.position.y;
    }
    goal_reached_ = false;
    cancel_requested_ = false;

    ROS_DEBUG_NAMED(logger_,
                    "[%s] Get plan",
                    plugin_name_.c_str());
    return true;
  }

  void DxLocalPlanner::setSpeedLimit(const double& /*speed_limit*/,
                                        const bool& /*percentage*/)
  {
    ROS_WARN_ONCE_NAMED(logger_, "[%s] setSpeedLimit not implemented yet",
                        plugin_name_.c_str());
  }

  void DxLocalPlanner::dxPolynomialTrajectoryCallback(
    const dx_global_planner::DxPolynomialTrajectory::ConstPtr& msg)
  {
    std::lock_guard<std::mutex> lock(traj_mutex_);

    const size_t num_segments = msg->durations.size();
    if (num_segments == 0)
    {
      ROS_ERROR_NAMED(logger_, "[%s] dx traj: empty durations", plugin_name_.c_str());
      traj_valid_ = false;
      return;
    }

    const size_t denom = num_segments * 2;
    if (msg->coefficients.size() % denom != 0)
    {
      ROS_ERROR_NAMED(logger_,
                      "[%s] dx traj: coefficient count %zu not divisible by 2*N=%zu",
                      plugin_name_.c_str(), msg->coefficients.size(), denom);
      traj_valid_ = false;
      return;
    }
    const size_t order = msg->coefficients.size() / denom;
    if (order == 0)
    {
      ROS_ERROR_NAMED(logger_, "[%s] dx traj: order=0", plugin_name_.c_str());
      traj_valid_ = false;
      return;
    }

    minco_segments_.clear();
    minco_segments_.reserve(num_segments);
    traj_total_duration_ = 0.0;

    for (size_t i = 0; i < num_segments; ++i)
    {
      MincoSegment seg;
      seg.duration = msg->durations[i];
      const size_t base = i * 2 * order;
      seg.x_coeffs.assign(msg->coefficients.begin() + base,
                          msg->coefficients.begin() + base + order);
      seg.y_coeffs.assign(msg->coefficients.begin() + base + order,
                          msg->coefficients.begin() + base + 2 * order);
      minco_segments_.push_back(std::move(seg));
      traj_total_duration_ += msg->durations[i];
    }

    traj_id_ = msg->trajectory_id;
    t_ref_ = 0.0;
    t_geom_prev_ = 0.0;
    last_progress_time_ = ros::Time::now();
    traj_valid_ = true;
  }

  void DxLocalPlanner::odomCallback(const nav_msgs::Odometry::ConstPtr& msg)
  {
    std::lock_guard<std::mutex> lock(odom_mutex_);
    odom_vx_body_ = msg->twist.twist.linear.x;
    odom_vy_body_ = msg->twist.twist.linear.y;
    odom_omega_ = msg->twist.twist.angular.z;
  }

  bool DxLocalPlanner::enableGyro(rm_msgs::EnableGyroRequest& req,
                                     rm_msgs::EnableGyroResponse& resp)
  {
    gyro_speed_ = req.gyro_speed;
    if (std::abs(gyro_speed_) > 0.0)
    {
      yaw_hold_active_.store(false);
    }
    resp.is_gyro = (std::abs(gyro_speed_) > 0.0);
    return true;
  }

  bool DxLocalPlanner::enableYawHold(rm_msgs::EnableYawHoldRequest& req,
                                     rm_msgs::EnableYawHoldResponse& resp)
  {
    if (req.enable)
    {
      yaw_hold_target_.store(req.target_yaw);
      gyro_speed_ = 0.0;
      yaw_hold_active_.store(true);
    }
    else
    {
      yaw_hold_active_.store(false);
    }

    resp.is_holding = yaw_hold_active_.load();
    resp.active_yaw = yaw_hold_target_.load();
    return true;
  }

  TrajectoryState DxLocalPlanner::sampleTrajectory(double t) const
  {
    TrajectoryState state{0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

    std::lock_guard<std::mutex> lock(traj_mutex_);

    if (minco_segments_.empty())
    {
      return state;
    }

    size_t seg_idx;
    double local_t_;
    if (!findSegment(t, seg_idx, local_t_))
    {
      const auto& last_seg = minco_segments_.back();
      double t_end = last_seg.duration;

      state.x = evaluatePolynomial(last_seg.x_coeffs, t_end);
      state.y = evaluatePolynomial(last_seg.y_coeffs, t_end);
      state.vx = evaluatePolynomialDerivative(last_seg.x_coeffs, t_end);
      state.vy = evaluatePolynomialDerivative(last_seg.y_coeffs, t_end);
      state.ax = evaluatePolynomialSecondDerivative(last_seg.x_coeffs, t_end);
      state.ay = evaluatePolynomialSecondDerivative(last_seg.y_coeffs, t_end);

      return state;
    }

    const auto& seg = minco_segments_[seg_idx];

    state.x = evaluatePolynomial(seg.x_coeffs, local_t_);
    state.y = evaluatePolynomial(seg.y_coeffs, local_t_);
    state.vx = evaluatePolynomialDerivative(seg.x_coeffs, local_t_);
    state.vy = evaluatePolynomialDerivative(seg.y_coeffs, local_t_);
    state.ax = evaluatePolynomialSecondDerivative(seg.x_coeffs, local_t_);
    state.ay = evaluatePolynomialSecondDerivative(seg.y_coeffs, local_t_);

    return state;
  }

  double DxLocalPlanner::evaluatePolynomial(
    const std::vector<double>& coeffs, double t)
  {
    double result = 0.0;
    for (double c : coeffs)
    {
      result = result * t + c;
    }
    return result;
  }

  double DxLocalPlanner::evaluatePolynomialDerivative(
    const std::vector<double>& coeffs, double t)
  {
    const size_t n = coeffs.size();
    if (n < 2)
    {
      return 0.0;
    }
    double result = 0.0;
    for (size_t i = 0; i + 1 < n; ++i)
    {
      result = result * t + coeffs[i] * static_cast<double>(n - 1 - i);
    }
    return result;
  }

  double DxLocalPlanner::evaluatePolynomialSecondDerivative(
    const std::vector<double>& coeffs, double t)
  {
    const size_t n = coeffs.size();
    if (n < 3)
    {
      return 0.0;
    }
    double result = 0.0;
    for (size_t i = 0; i + 2 < n; ++i)
    {
      result = result * t +
        coeffs[i] * static_cast<double>(n - 1 - i) * static_cast<double>(n - 2 - i);
    }
    return result;
  }

  bool DxLocalPlanner::findSegment(double t, size_t& segment_index,
                                      double& local_t) const
  {
    if (t < 0.0)
    {
      segment_index = 0;
      local_t = 0.0;
      return true;
    }

    double accumulated_time = 0.0;
    for (size_t i = 0; i < minco_segments_.size(); ++i)
    {
      if (t <= accumulated_time + minco_segments_[i].duration)
      {
        segment_index = i;
        local_t = t - accumulated_time;
        return true;
      }
      accumulated_time += minco_segments_[i].duration;
    }

    return false;
  }


  void DxLocalPlanner::bodyToWorld(double vx_body, double vy_body, double yaw,
                                      double& vx_world, double& vy_world)
  {
    double c = std::cos(yaw);
    double s = std::sin(yaw);

    vx_world = vx_body * c - vy_body * s;
    vy_world = vx_body * s + vy_body * c;
  }

  void DxLocalPlanner::worldToBody(double vx_world, double vy_world,
                                      double yaw, double& vx_body,
                                      double& vy_body)
  {
    double c = std::cos(yaw);
    double s = std::sin(yaw);

    vx_body = vx_world * c + vy_world * s;
    vy_body = -vx_world * s + vy_world * c;
  }

  double DxLocalPlanner::normalizeAngle(double angle)
  {
    while (angle > M_PI)
    {
      angle -= 2.0 * M_PI;
    }
    while (angle < -M_PI)
    {
      angle += 2.0 * M_PI;
    }
    return angle;
  }


  void DxLocalPlanner::publishPredictedPath(
    const std::vector<StateVector>& predicted_states)
  {
    ros::Time current_time = ros::Time::now();

    if (predicted_path_pub_.getNumSubscribers() == 0)
    {
      return;
    }

    visualization_msgs::MarkerArray marker_array;

    visualization_msgs::Marker delete_marker;
    delete_marker.action = visualization_msgs::Marker::DELETEALL;

    for (size_t i = 0; i < predicted_states.size(); ++i)
    {
      const auto& state = predicted_states[i];

      visualization_msgs::Marker marker;
      marker.header.frame_id = "map";
      marker.header.stamp = current_time;
      marker.ns = "predicted_trajectory";
      marker.id = static_cast<int>(i);
      marker.type = visualization_msgs::Marker::SPHERE;
      marker.action = visualization_msgs::Marker::ADD;

      marker.pose.position.x = state(kPosX);
      marker.pose.position.y = state(kPosY);
      marker.pose.position.z = 0.0;

      marker.pose.orientation.w = 1.0;

      double scale = 0.1;
      marker.scale.x = scale;
      marker.scale.y = scale;
      marker.scale.z = scale;

      marker.color.r = 0.0;
      marker.color.g = 1.0;
      marker.color.b = 0.0;
      marker.color.a = 1.0;

      marker.lifetime = ros::Duration(0.1);

      marker_array.markers.push_back(marker);
    }

    predicted_path_pub_.publish(marker_array);
  }

  void DxLocalPlanner::publishReferencePath(double t_start)
  {
    if (reference_path_pub_.getNumSubscribers() == 0)
    {
      return;
    }

    visualization_msgs::MarkerArray marker_array;
    ros::Time current_time = ros::Time::now();

    const int N = MpcWrapper::get_horizon_steps();
    const double dt = MpcWrapper::get_timestep();

    for (int k = 0; k <= N; ++k)
    {
      double t_k = t_start + k * dt;
      TrajectoryState ref = sampleTrajectory(t_k);

      visualization_msgs::Marker marker;
      marker.header.frame_id = "map";
      marker.header.stamp = current_time;
      marker.ns = "reference_trajectory";
      marker.id = static_cast<int>(k);
      marker.type = visualization_msgs::Marker::SPHERE;
      marker.action = visualization_msgs::Marker::ADD;

      marker.pose.position.x = ref.x;
      marker.pose.position.y = ref.y;
      marker.pose.position.z = 0.0;

      marker.pose.orientation.w = 1.0;

      double scale = 0.08;
      marker.scale.x = scale;
      marker.scale.y = scale;
      marker.scale.z = scale;

      marker.color.r = 1.0;
      marker.color.g = 0.0;
      marker.color.b = 0.0;
      marker.color.a = 1.0;

      marker.lifetime = ros::Duration(0.1);

      marker_array.markers.push_back(marker);
    }

    reference_path_pub_.publish(marker_array);
  }
}

PLUGINLIB_EXPORT_CLASS(dx_local_planner::DxLocalPlanner,
                       mbf_costmap_core::CostmapController)
