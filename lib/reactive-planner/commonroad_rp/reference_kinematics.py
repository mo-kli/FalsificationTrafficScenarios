"""Reference kinematics for comparison, low-speed planning and visualization."""
__author__ = "Christian Pek"
__copyright__ = "TUM Cyber-Physical Systems Group"
__credits__ = ["BMW Group CAR@TUM, interACT"]
__version__ = "0.5"
__maintainer__ = "Gerald Würsching"
__email__ = "gerald.wuersching@tum.de"
__status__ = "Beta"

import math
from typing import List, Optional

import numpy as np
from commonroad.common.validity import TWO_PI
from .trajectories import CartesianSample, CurviLinearSample, TrajectoryBundle, TrajectorySample
from .utils import interpolate_angle


def check_kinematics_vis(self, trajectory_bundle: TrajectoryBundle, low_velocity) -> List[TrajectorySample]:
    """
    Checks the kinematics of given trajectories in a bundle and computes the cartesian trajectory information
    Slower function used for visualization: all trajectories (kinematically feasible and infeasible) are evaluated

    :param trajectory_bundle: The trajectory bundle to check
    :return: The list of trajectories which are kinematically feasible
    """

    DEBUG = False

    feasible_trajectories = list()
    infeasible_trajectories = list()
    for trajectory in trajectory_bundle.trajectories:
        # create time array and precompute time interval information
        t = np.arange(0, np.round(trajectory.trajectory_long.delta_tau + self.dT, 5), self.dT)
        t2 = np.square(t)
        t3 = t2 * t
        t4 = np.square(t2)
        t5 = t4 * t

        s = np.zeros(self.N + 1)
        s_velocity = np.zeros(self.N + 1)
        s_acceleration = np.zeros(self.N + 1)
        d = np.zeros(self.N + 1)
        d_velocity = np.zeros(self.N + 1)
        d_acceleration = np.zeros(self.N + 1)

        # compute position, velocity, acceleration from trajectory sample
        s[:len(t)] = trajectory.trajectory_long.calc_position(t, t2, t3, t4, t5)  # lon pos
        s_velocity[:len(t)] = trajectory.trajectory_long.calc_velocity(t, t2, t3, t4)  # lon velocity
        s_acceleration[:len(t)] = trajectory.trajectory_long.calc_acceleration(t, t2, t3)  # lon acceleration

        # At low speeds, we have to sample the lateral motion over the travelled distance rather than time.
        if not low_velocity:
            d[:len(t)] = trajectory.trajectory_lat.calc_position(t, t2, t3, t4, t5)  # lat pos
            d_velocity[:len(t)] = trajectory.trajectory_lat.calc_velocity(t, t2, t3, t4)  # lat velocity
            d_acceleration[:len(t)] = trajectory.trajectory_lat.calc_acceleration(t, t2, t3)  # lat acceleration

        else:
            # compute normalized travelled distance for low velocity mode of lateral planning
            s1 = s - s[0]
            s2 = np.square(s1)
            s3 = s2 * s1
            s4 = np.square(s2)
            s5 = s4 * s1

            d[:len(t)] = trajectory.trajectory_lat.calc_position(s1, s2, s3, s4, s5)  # lat pos
            # in LOW_VEL_MODE d_velocity is actually d' (see Diss. Moritz Werling  p.124)
            d_velocity[:len(t)] = trajectory.trajectory_lat.calc_velocity(s1, s2, s3, s4)  # lat velocity
            d_acceleration[:len(t)] = trajectory.trajectory_lat.calc_acceleration(s1, s2, s3)  # lat acceleration

        # Compute cartesian information of trajectory
        s_length = len(t)
        x = np.zeros(self.N + 1)
        y = np.zeros(self.N + 1)
        theta_gl = np.zeros(self.N + 1)
        theta_cl = np.zeros(self.N + 1)
        v = np.zeros(self.N + 1)
        a = np.zeros(self.N + 1)
        kappa_gl = np.zeros(self.N + 1)
        kappa_cl = np.zeros(self.N + 1)
        feasible = True

        # #quick under-approximative checks
        # if np.any(np.abs(s_acceleration) > self.constraints.a_max):
        #     if DEBUG:
        #         print(f"Acceleration {np.max(np.abs(s_acceleration))}")
        #     feasible = False
        #     continue
        # if np.any(s_velocity < -0.1):
        #     if DEBUG:
        #         print(f"Velocity {min(s_velocity)} at step")
        #     feasible = False
        #     continue

        for i in range(0, s_length):
            # compute Global position
            pos: np.ndarray = self._co.convert_to_cartesian_coords(s[i], d[i])

            if pos is not None:
                x[i] = pos[0]
                y[i] = pos[1]
            else:
                feasible = False
                if DEBUG:
                    print("Out of projection domain")
                break

            # compute orientations
            if not low_velocity:
                if s_velocity[i] > 0.001:
                    dp = d_velocity[i] / s_velocity[i]
                else:
                    if d_velocity[i] > 0.001:
                        dp = None
                    else:
                        dp = 0.
                ddot = d_acceleration[i] - dp * s_acceleration[i]

                if s_velocity[i] > 0.001:
                    dpp = ddot / (s_velocity[i] ** 2)
                else:
                    if np.abs(ddot) > 0.00003:
                        dpp = 0.
                    else:
                        dpp = 0.
            else:
                dp = d_velocity[i]
                dpp = d_acceleration[i]

            s_idx = np.argmax(self._co.ref_pos > s[i])
            if s_idx + 1 >= len(self._co.ref_pos):
                feasible = False
                break

            s_lambda = (self._co.ref_pos[s_idx] - s[i]) / (
                    self._co.ref_pos[s_idx + 1] - self._co.ref_pos[s_idx])

            # add cl and gl orientation
            if s_velocity[i] > 0.005:
                if low_velocity:
                    theta_cl[i] = np.arctan2(dp, 1.0)
                else:
                    theta_cl[i] = np.arctan2(d_velocity[i], s_velocity[i])
                theta_gl[i] = theta_cl[i] + interpolate_angle(
                    s[i],
                    self._co.ref_pos[s_idx],
                    self._co.ref_pos[s_idx + 1],
                    self._co.ref_theta[s_idx],
                    self._co.ref_theta[s_idx + 1]
                )
                if theta_gl[i] < -np.pi:
                    theta_gl[i] += TWO_PI
                elif theta_gl[i] > np.pi:
                    theta_gl[i] -= TWO_PI
                # theta_gl[i] = theta_cl[i] + (
                #         self._co.ref_theta[s_idx + 1] - self._co.ref_theta[s_idx]) * s_lambda + \
                #               self._co.ref_theta[s_idx]

            else:
                # theta_cl.append(np.interp(s[i], self._co.ref_pos, self._co.ref_theta))
                # theta_cl[i] = (self._co.ref_theta[s_idx + 1] - self._co.ref_theta[s_idx]) * s_lambda + \
                #               self._co.ref_theta[s_idx]
                theta_cl[i] = interpolate_angle(
                    s[i],
                    self._co.ref_pos[s_idx],
                    self._co.ref_pos[s_idx + 1],
                    self._co.ref_theta[s_idx],
                    self._co.ref_theta[s_idx + 1]
                )
                if theta_cl[i] < -np.pi:
                    theta_cl[i] += TWO_PI
                elif theta_cl[i] > np.pi:
                    theta_cl[i] -= TWO_PI
                theta_gl[i] = theta_cl[i]

            # Compute curvature of reference at current position
            k_r = (self._co.ref_curv[s_idx + 1] - self._co.ref_curv[s_idx]) * s_lambda + self._co.ref_curv[
                s_idx]
            k_r_d = (self._co.ref_curv_d[s_idx + 1] - self._co.ref_curv_d[s_idx]) * s_lambda + \
                    self._co.ref_curv_d[s_idx]

            # compute global curvature based on appendix A of Moritz Werling's PhD thesis
            oneKrD = (1 - k_r * d[i])
            cosTheta = math.cos(theta_cl[i])
            tanTheta = np.tan(theta_cl[i])
            kappa_gl[i] = (dpp + k_r * dp * tanTheta) * cosTheta * (cosTheta / oneKrD) ** 2 + (
                    cosTheta / oneKrD) * k_r
            kappa_cl[i] = kappa_gl[i] - k_r

            # velocity
            v[i] = s_velocity[i] * (oneKrD / (math.cos(theta_cl[i])))

            # compute acceleration
            a[i] = s_acceleration[i] * oneKrD / cosTheta + ((s_velocity[i] ** 2) / cosTheta) * (
                    oneKrD * tanTheta * (kappa_gl[i] * oneKrD / cosTheta - k_r) - (
                    k_r_d * d[i] + k_r * d_velocity[i]))

        # changed by GW: for visualization of kinematic infeasible trajectories
        for i in range(0, s_length):
            # check kinematics to already discard infeasible trajectories
            if abs(kappa_gl[i] > self.constraints.kappa_max):
                if DEBUG:
                    print(f"Kappa {kappa_gl[i]} at step {i}")
                feasible = False
                break
            if abs((kappa_gl[i] - kappa_gl[i - 1]) / self.dT if i > 0 else 0.) > self.constraints.kappa_dot_max:
                if DEBUG:
                    print(f"KappaDOT {abs((kappa_gl[i] - kappa_gl[i - 1]) / self.dT if i > 0 else 0.)} between step {i-1} and {i}")
                feasible = False
                break
            if abs(a[i]) > self.constraints.a_max:
                if DEBUG:
                    print(f"Acceleration {a[i]} at step {i}")
                feasible = False
                break
            if v[i] < -0.1:
                if DEBUG:
                    print(f"Velocity {v[i]} at step {i}")
                feasible = False
                break

            if abs((theta_gl[i - 1] - theta_gl[i]) / self.dT if i > 0 else 0.) > self.constraints.theta_dot_max:
                if DEBUG:
                    print(f"Theta_dot {(theta_gl[i - 1] - theta_gl[i]) / self.dT if i > 0 else 0.} between step {i-1} and {i}")
                feasible = False
                break

        if feasible:
            for i in range(0, s_length):
                # compute Global position
                pos: np.ndarray = self._co.convert_to_cartesian_coords(s[i], d[i])
                if pos is not None:
                    x[i] = pos[0]
                    y[i] = pos[1]
                else:
                    feasible = False
                    if DEBUG:
                        print("Out of projection domain")
                    break

            if feasible:
                # store Cartesian trajectory
                trajectory.cartesian = CartesianSample(x, y, theta_gl, v, a, kappa_gl,
                                                       np.append([0], np.diff(kappa_gl)), s_length)

                # store Curvilinear trajectory
                trajectory.curvilinear = CurviLinearSample(s, d, theta_gl, current_time_step=s_length,
                                                           ss=s_velocity, sss=s_acceleration,
                                                           dd=d_velocity,
                                                           ddd=d_acceleration)

                # check if trajectories planning horizon is shorter than expected and extend if necessary
                # if self.horizon > trajectory.trajectory_long.delta_tau:
                if self.N + 1 > trajectory.cartesian._current_time_step:
                    trajectory.enlarge(self.dT)

                if self.N + 1 != trajectory.cartesian._current_time_step:
                    print(self.N)
                    print(self.horizon)
                    print(self.dT)
                    print(self.horizon / self.dT)
                    print(len(trajectory.cartesian.x))
                    print(self._sampling_t._db)
                    print(t)
                assert self.N + 1 == len(trajectory.cartesian.x) == len(trajectory.cartesian.y) == len(
                    trajectory.cartesian.theta), '<ReactivePlanner/kinematics>: Trajectory computation is incorrect!' \
                                                 ' Lenghts of state variables is not equal.'
                feasible_trajectories.append(trajectory)

        # changed by GW: store also infeasible trajectories for visualization
        if not feasible:
            # store Cartesian trajectory
            trajectory.cartesian = CartesianSample(x, y, theta_gl, v, a, kappa_gl,
                                                   np.append([0], np.diff(kappa_gl)), s_length)

            # store Curvilinear trajectory
            trajectory.curvilinear = CurviLinearSample(s, d, theta_gl, current_time_step=s_length,
                                                       ss=s_velocity, sss=s_acceleration,
                                                       dd=d_velocity,
                                                       ddd=d_acceleration)

            # check if trajectories planning horizon is shorter than expected and extend if necessary
            # if self.horizon > trajectory.trajectory_long.delta_tau:
            if self.N + 1 > trajectory.cartesian._current_time_step:
                trajectory.enlarge(self.dT)

            if self.N + 1 != trajectory.cartesian._current_time_step:
                print(self.N)
                print(self.horizon)
                print(self.dT)
                print(self.horizon / self.dT)
                print(len(trajectory.cartesian.x))
                print(self._sampling_t._db)
                print(t)
            assert self.N + 1 == len(trajectory.cartesian.x) == len(trajectory.cartesian.y) == len(
                trajectory.cartesian.theta), '<ReactivePlanner/kinematics>: Trajectory computation is incorrect!' \
                                             ' Lenghts of state variables is not equal.'
            infeasible_trajectories.append(trajectory)

    # store all trajectories in self.bundle
    self.feasible_bundle.trajectories = feasible_trajectories
    self.infeasible_bundle.trajectories = infeasible_trajectories

    if self._DEBUG:
        print('<ReactivePlanner>: Kinematic check of %s trajectories done' % len(trajectory_bundle.trajectories))
    return feasible_trajectories

def check_samples(self, trajectories, low_velocity):
    """Retain the original distance-parameterized low-speed model."""
    DEBUG = False

    feasible_trajectories = list()
    for trajectory in trajectories:
        # create time array and precompute time interval information
        delta_tau = trajectory.trajectory_long.delta_tau
        if delta_tau not in self.t:
            self.t[delta_tau] = np.arange(0, np.round(trajectory.trajectory_long.delta_tau + self.dT, 5)-1e-5, self.dT)
            self.t2[delta_tau] = np.square(self.t[delta_tau])
            self.t3[delta_tau] = self.t2[delta_tau] * self.t[delta_tau]
            self.t4[delta_tau] = np.square(self.t2[delta_tau])
            self.t5[delta_tau] = self.t4[delta_tau] * self.t[delta_tau]
        t  = self.t [delta_tau]
        t2 = self.t2[delta_tau]
        t3 = self.t3[delta_tau]
        t4 = self.t4[delta_tau]
        t5 = self.t5[delta_tau]
        s = np.zeros(self.N + 1)
        s_velocity = np.zeros(self.N + 1)
        s_acceleration = np.zeros(self.N + 1)
        d = np.zeros(self.N + 1)
        d_velocity = np.zeros(self.N + 1)
        d_acceleration = np.zeros(self.N + 1)

        # compute position, velocity, acceleration from trajectory sample
        s[:len(t)] = trajectory.trajectory_long.calc_position(t, t2, t3, t4, t5)  # lon pos
        s_velocity[:len(t)] = trajectory.trajectory_long.calc_velocity(t, t2, t3, t4)  # lon velocity
        s_acceleration[:len(t)] = trajectory.trajectory_long.calc_acceleration(t, t2, t3)  # lon acceleration

        # At low speeds, we have to sample the lateral motion over the travelled distance rather than time.
        if not low_velocity:
            d[:len(t)] = trajectory.trajectory_lat.calc_position(t, t2, t3, t4, t5)  # lat pos
            d_velocity[:len(t)] = trajectory.trajectory_lat.calc_velocity(t, t2, t3, t4)  # lat velocity
            d_acceleration[:len(t)] = trajectory.trajectory_lat.calc_acceleration(t, t2, t3)  # lat acceleration

        else:
            # compute normalized travelled distance for low velocity mode of lateral planning
            s1 = s - s[0]
            s2 = np.square(s1)
            s3 = s2 * s1
            s4 = np.square(s2)
            s5 = s4 * s1

            d[:len(t)] = trajectory.trajectory_lat.calc_position(s1, s2, s3, s4, s5)  # lat pos
            # in LOW_VEL_MODE d_velocity is actually d' (see Diss. Moritz Werling  p.124)
            d_velocity[:len(t)] = trajectory.trajectory_lat.calc_velocity(s1, s2, s3, s4)  # lat velocity
            d_acceleration[:len(t)] = trajectory.trajectory_lat.calc_acceleration(s1, s2, s3)  # lat acceleration

        # Compute cartesian information of trajectory
        s_length = len(t)
        x = np.zeros(self.N + 1)
        y = np.zeros(self.N + 1)
        theta_gl = np.zeros(self.N + 1)
        theta_cl = np.zeros(self.N + 1)
        v = np.zeros(self.N + 1)
        a = np.zeros(self.N + 1)
        kappa_gl = np.zeros(self.N + 1)
        kappa_cl = np.zeros(self.N + 1)
        feasible = True

        #quick under-approximative checks
        if np.any(np.abs(s_acceleration) > self.constraints.a_max):
            if DEBUG:
                print(f"Acceleration {np.max(np.abs(s_acceleration))}")
            feasible = False
            continue
        if np.any(s_velocity < -0.1):
            if DEBUG:
                print(f"Velocity {min(s_velocity)} at step")
            feasible = False
            continue

        for i in range(0, s_length):

            # compute orientations
            if not low_velocity:
                if s_velocity[i] > 0.001:
                    dp = d_velocity[i] / s_velocity[i]
                else:
                    if d_velocity[i] > 0.001:
                        dp = 0.
                    else:
                        dp = 0.
                ddot = d_acceleration[i] - dp * s_acceleration[i]

                if s_velocity[i] > 0.001:
                    dpp = ddot / (s_velocity[i] ** 2)
                else:
                    if np.abs(ddot) > 0.00003:
                        dpp = 0.
                    else:
                        dpp = 0.
            else:
                dp = d_velocity[i]
                dpp = d_acceleration[i]

            s_idx = np.argmax(self._co.ref_pos > s[i])
            if s_idx + 1 >= len(self._co.ref_pos):
                feasible = False
                break

            s_lambda = (self._co.ref_pos[s_idx] - s[i]) / (
                    self._co.ref_pos[s_idx + 1] - self._co.ref_pos[s_idx])

            # add cl and gl orientation
            if s_velocity[i] > 0.005:
                if low_velocity:
                    theta_cl[i] = np.arctan2(dp, 1.0)
                else:
                    theta_cl[i] = np.arctan2(d_velocity[i], s_velocity[i])
                theta_gl[i] = theta_cl[i] + interpolate_angle(
                    s[i],
                    self._co.ref_pos[s_idx],
                    self._co.ref_pos[s_idx + 1],
                    self._co.ref_theta[s_idx],
                    self._co.ref_theta[s_idx + 1]
                )
                if theta_gl[i] < -np.pi:
                    theta_gl[i] += TWO_PI
                elif theta_gl[i] > np.pi:
                    theta_gl[i] -= TWO_PI
                # theta_gl[i] = theta_cl[i] + (
                #         self._co.ref_theta[s_idx + 1] - self._co.ref_theta[s_idx]) * s_lambda + \
                #               self._co.ref_theta[s_idx]

            else:
                # theta_cl.append(np.interp(s[i], self._co.ref_pos, self._co.ref_theta))
                # theta_cl[i] = (self._co.ref_theta[s_idx + 1] - self._co.ref_theta[s_idx]) * s_lambda + \
                #               self._co.ref_theta[s_idx]
                theta_cl[i] = interpolate_angle(
                    s[i],
                    self._co.ref_pos[s_idx],
                    self._co.ref_pos[s_idx + 1],
                    self._co.ref_theta[s_idx],
                    self._co.ref_theta[s_idx + 1]
                )
                if theta_cl[i] < -np.pi:
                    theta_cl[i] += TWO_PI
                elif theta_cl[i] > np.pi:
                    theta_cl[i] -= TWO_PI
                theta_gl[i] = theta_cl[i]

            # Compute curvature of reference at current position
            k_r = (self._co.ref_curv[s_idx + 1] - self._co.ref_curv[s_idx]) * s_lambda + self._co.ref_curv[
                s_idx]
            k_r_d = (self._co.ref_curv_d[s_idx + 1] - self._co.ref_curv_d[s_idx]) * s_lambda + \
                    self._co.ref_curv_d[s_idx]

            # compute global curvature based on appendix A of Moritz Werling's PhD thesis
            oneKrD = (1 - k_r * d[i])
            cosTheta = math.cos(theta_cl[i])
            tanTheta = np.tan(theta_cl[i])
            kappa_gl[i] = (dpp + k_r * dp * tanTheta) * cosTheta * (cosTheta / oneKrD) ** 2 + (
                    cosTheta / oneKrD) * k_r
            kappa_cl[i] = kappa_gl[i] - k_r

            # velocity
            v[i] = s_velocity[i] * (oneKrD / (math.cos(theta_cl[i])))

            # compute acceleration
            a[i] = s_acceleration[i] * oneKrD / cosTheta + ((s_velocity[i] ** 2) / cosTheta) * (
                    oneKrD * tanTheta * (kappa_gl[i] * oneKrD / cosTheta - k_r) - (
                    k_r_d * d[i] + k_r * d_velocity[i]))

            # check kinematics to already discard infeasible trajectories
            if abs(kappa_gl[i] > self.constraints.kappa_max):
                if DEBUG:
                    print(f"Kappa {kappa_gl[i]} at step {i}")
                feasible = False
                break
            if abs((kappa_gl[i] - kappa_gl[i - 1]) / self.dT if i > 0 else 0.) > self.constraints.kappa_dot_max:
                if DEBUG:
                    print(f"KappaDOT {abs((kappa_gl[i] - kappa_gl[i - 1]) / self.dT if i > 0 else 0.)} between step {i-1} and {i}")
                feasible = False
                break
            if abs(a[i]) > self.constraints.a_max:
                if DEBUG:
                    print(f"Acceleration {a[i]} at step {i}")
                feasible = False
                break
            if v[i] < -0.1:
                if DEBUG:
                    print(f"Velocity {v[i]} at step {i}")
                feasible = False
                break

            if abs((theta_gl[i - 1] - theta_gl[i]) / self.dT if i > 0 else 0.) > self.constraints.theta_dot_max:
                if DEBUG:
                    print(f"Theta_dot {(theta_gl[i - 1] - theta_gl[i]) / self.dT if i > 0 else 0.} between step {i-1} and {i}")
                feasible = False
                break

        if feasible:
            for i in range(0, s_length):
                # compute Global position
                pos: np.ndarray = self._co.convert_to_cartesian_coords(s[i], d[i])

                if pos is not None:
                    x[i] = pos[0]
                    y[i] = pos[1]
                else:
                    feasible = False
                    if DEBUG:
                        print("Out of projection domain")

            if feasible:
                # store Cartesian trajectory
                trajectory.cartesian = CartesianSample(x, y, theta_gl, v, a, kappa_gl,
                                                       np.append([0], np.diff(kappa_gl)), s_length)

                # store Curvilinear trajectory
                trajectory.curvilinear = CurviLinearSample(s, d, theta_gl, current_time_step=s_length,
                                                           ss=s_velocity, sss=s_acceleration,
                                                           dd=d_velocity,
                                                           ddd=d_acceleration)

                feasible_trajectories.append(trajectory)

    if self._DEBUG:
        print('<ReactivePlanner>: Kinematic check of %s trajectories done' % len(trajectories))
    return feasible_trajectories

def check_kinematic_static(trajectories: List[TrajectorySample], dT, N, _co, constraints, low_velocity) -> Optional[TrajectorySample]:
    """
    Checks the kinematics of given trajectories in a bundle and computes the cartesian trajectory information
    Faster function: Lazy evaluation, only kinematically feasible trajectories are evaluated

    :param trajectory_bundle: The trajectory bundle to check
    :return: The list of trajectories which are kinematically feasible
    """
    DEBUG = False
    feasible_trajectories = []
    for trajectory in trajectories:
        # create time array and precompute time interval information
        t = np.arange(0, np.round(trajectory.trajectory_long.delta_tau + dT, 5)-1e-5, dT)
        t2 = np.square(t)
        t3 = t2 * t
        t4 = np.square(t2)
        t5 = t4 * t

        s = np.zeros(N + 1)
        s_velocity = np.zeros(N + 1)
        s_acceleration = np.zeros(N + 1)
        d = np.zeros(N + 1)
        d_velocity = np.zeros(N + 1)
        d_acceleration = np.zeros(N + 1)

        # compute position, velocity, acceleration from trajectory sample
        s[:len(t)] = trajectory.trajectory_long.calc_position(t, t2, t3, t4, t5)  # lon pos
        s_velocity[:len(t)] = trajectory.trajectory_long.calc_velocity(t, t2, t3, t4)  # lon velocity
        s_acceleration[:len(t)] = trajectory.trajectory_long.calc_acceleration(t, t2, t3)  # lon acceleration

        # At low speeds, we have to sample the lateral motion over the travelled distance rather than time.
        if not low_velocity:
            d[:len(t)] = trajectory.trajectory_lat.calc_position(t, t2, t3, t4, t5)  # lat pos
            d_velocity[:len(t)] = trajectory.trajectory_lat.calc_velocity(t, t2, t3, t4)  # lat velocity
            d_acceleration[:len(t)] = trajectory.trajectory_lat.calc_acceleration(t, t2, t3)  # lat acceleration

        else:
            # compute normalized travelled distance for low velocity mode of lateral planning
            s1 = s - s[0]
            s2 = np.square(s1)
            s3 = s2 * s1
            s4 = np.square(s2)
            s5 = s4 * s1

            d[:len(t)] = trajectory.trajectory_lat.calc_position(s1, s2, s3, s4, s5)  # lat pos
            # in LOW_VEL_MODE d_velocity is actually d' (see Diss. Moritz Werling  p.124)
            d_velocity[:len(t)] = trajectory.trajectory_lat.calc_velocity(s1, s2, s3, s4)  # lat velocity
            d_acceleration[:len(t)] = trajectory.trajectory_lat.calc_acceleration(s1, s2, s3)  # lat acceleration

        # Compute cartesian information of trajectory
        s_length = len(t)
        x = np.zeros(N + 1)
        y = np.zeros(N + 1)
        theta_gl = np.zeros(N + 1)
        theta_cl = np.zeros(N + 1)
        v = np.zeros(N + 1)
        a = np.zeros(N + 1)
        kappa_gl = np.zeros(N + 1)
        kappa_cl = np.zeros(N + 1)
        feasible = True

        #quick under-approximative checks
        if np.any(np.abs(s_acceleration) > constraints.a_max):
            if DEBUG:
                print(f"Acceleration {np.max(np.abs(s_acceleration))}")
            feasible = False
            continue
        if np.any(s_velocity < -0.1):
            if DEBUG:
                print(f"Velocity {min(s_velocity)} at step")
            feasible = False
            continue

        for i in range(0, s_length):

            # compute orientations
            if not low_velocity:
                if s_velocity[i] > 0.001:
                    dp = d_velocity[i] / s_velocity[i]
                else:
                    if d_velocity[i] > 0.001:
                        dp = 0.
                    else:
                        dp = 0.
                ddot = d_acceleration[i] - dp * s_acceleration[i]

                if s_velocity[i] > 0.001:
                    dpp = ddot / (s_velocity[i] ** 2)
                else:
                    if np.abs(ddot) > 0.00003:
                        dpp = 0.
                    else:
                        dpp = 0.
            else:
                dp = d_velocity[i]
                dpp = d_acceleration[i]

            s_idx = np.argmax(_co.ref_pos > s[i])
            if s_idx + 1 >= len(_co.ref_pos):
                feasible = False
                break

            s_lambda = (_co.ref_pos[s_idx] - s[i]) / (
                    _co.ref_pos[s_idx + 1] - _co.ref_pos[s_idx])

            # add cl and gl orientation
            if s_velocity[i] > 0.005:
                if low_velocity:
                    theta_cl[i] = np.arctan2(dp, 1.0)
                else:
                    theta_cl[i] = np.arctan2(d_velocity[i], s_velocity[i])
                theta_gl[i] = theta_cl[i] + interpolate_angle(
                    s[i],
                    _co.ref_pos[s_idx],
                    _co.ref_pos[s_idx + 1],
                    _co.ref_theta[s_idx],
                    _co.ref_theta[s_idx + 1]
                )
                if theta_gl[i] < -np.pi:
                    theta_gl[i] += TWO_PI
                elif theta_gl[i] > np.pi:
                    theta_gl[i] -= TWO_PI
                # theta_gl[i] = theta_cl[i] + (
                #         _co.ref_theta[s_idx + 1] - _co.ref_theta[s_idx]) * s_lambda + \
                #               _co.ref_theta[s_idx]

            else:
                # theta_cl.append(np.interp(s[i], _co, _co.ref_theta))
                # theta_cl[i] = (_co.ref_theta[s_idx + 1] - _co.ref_theta[s_idx]) * s_lambda + \
                #               _co.ref_theta[s_idx]
                theta_cl[i] = interpolate_angle(
                    s[i],
                    _co.ref_pos[s_idx],
                    _co.ref_pos[s_idx + 1],
                    _co.ref_theta[s_idx],
                    _co.ref_theta[s_idx + 1]
                )
                if theta_cl[i] < -np.pi:
                    theta_cl[i] += TWO_PI
                elif theta_cl[i] > np.pi:
                    theta_cl[i] -= TWO_PI
                theta_gl[i] = theta_cl[i]

            # Compute curvature of reference at current position
            k_r = (_co.ref_curv[s_idx + 1] - _co.ref_curv[s_idx]) * s_lambda + _co.ref_curv[
                s_idx]
            k_r_d = (_co.ref_curv_d[s_idx + 1] - _co.ref_curv_d[s_idx]) * s_lambda + \
                    _co.ref_curv_d[s_idx]

            # compute global curvature based on appendix A of Moritz Werling's PhD thesis
            oneKrD = (1 - k_r * d[i])
            cosTheta = math.cos(theta_cl[i])
            tanTheta = np.tan(theta_cl[i])
            kappa_gl[i] = (dpp + k_r * dp * tanTheta) * cosTheta * (cosTheta / oneKrD) ** 2 + (
                    cosTheta / oneKrD) * k_r
            kappa_cl[i] = kappa_gl[i] - k_r

            # velocity
            v[i] = s_velocity[i] * (oneKrD / (math.cos(theta_cl[i])))

            # compute acceleration
            a[i] = s_acceleration[i] * oneKrD / cosTheta + ((s_velocity[i] ** 2) / cosTheta) * (
                    oneKrD * tanTheta * (kappa_gl[i] * oneKrD / cosTheta - k_r) - (
                    k_r_d * d[i] + k_r * d_velocity[i]))

            # check kinematics to already discard infeasible trajectories
            if abs(kappa_gl[i] > constraints.kappa_max):
                if DEBUG:
                    print(f"Kappa {kappa_gl[i]} at step {i}")
                feasible = False
                continue
            if abs((kappa_gl[i] - kappa_gl[i - 1]) / dT if i > 0 else 0.) > constraints.kappa_dot_max:
                if DEBUG:
                    print(f"KappaDOT {abs((kappa_gl[i] - kappa_gl[i - 1]) / dT if i > 0 else 0.)} between step {i-1} and {i}")
                feasible = False
                continue
            if abs(a[i]) > constraints.a_max:
                if DEBUG:
                    print(f"Acceleration {a[i]} at step {i}")
                feasible = False
                continue
            if v[i] < -0.1:
                if DEBUG:
                    print(f"Velocity {v[i]} at step {i}")
                feasible = False
                continue

            if abs((theta_gl[i - 1] - theta_gl[i]) / dT if i > 0 else 0.) > constraints.theta_dot_max:
                if DEBUG:
                    print(f"Theta_dot {(theta_gl[i - 1] - theta_gl[i]) / dT if i > 0 else 0.} between step {i-1} and {i}")
                feasible = False
                continue

        if feasible:
            for i in range(0, s_length):
                # compute Global position
                pos: np.ndarray = _co.convert_to_cartesian_coords(s[i], d[i])

                if pos is not None:
                    x[i] = pos[0]
                    y[i] = pos[1]
                else:
                    feasible = False
                    if DEBUG:
                        print("Out of projection domain")

            if feasible:
                # store Cartesian trajectory
                trajectory.cartesian = CartesianSample(x, y, theta_gl, v, a, kappa_gl,
                                                       np.append([0], np.diff(kappa_gl)), s_length)

                # store Curvilinear trajectory
                trajectory.curvilinear = CurviLinearSample(s, d, theta_gl, current_time_step=s_length,
                                                           ss=s_velocity, sss=s_acceleration,
                                                           dd=d_velocity,
                                                           ddd=d_acceleration)
        if feasible:
            feasible_trajectories.append(trajectory)
    return feasible_trajectories
