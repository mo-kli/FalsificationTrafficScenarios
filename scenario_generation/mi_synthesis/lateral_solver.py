import os
import warnings
from typing import Dict, Tuple

import numpy as np
import osqp
import scipy.sparse
from matplotlib import pyplot as plt
from scenario_generation.base_config.scenario_parameters import ScenarioParamsBase
from scenario_generation.common.opt_utils import Constraints
from scenario_generation.common.trajectory import TrajData, StateType


class LateralOSQPSolver:
    def __init__(self, build=False):
        self._lateral_problem = None

    def solve_lateral_vehicle_osqp(self, lon_acceleration: np.ndarray,
                                   constraints: Constraints,
                                   params: ScenarioParamsBase=ScenarioParamsBase(),
                                   lon_velocity=None,
                                   pek_system = False) \
            -> Tuple[bool, Dict[int, np.ndarray], np.ndarray]:

        if pek_system is True:
            params.sys_lat_nx = 4

        """Much faster than cvxpy for this problem size."""
        problem = osqp.OSQP()

        # if self.build is True or self.x_indices is None:
        # var_x = Variable((params.sys_lat_nx, constraints.n_steps + 1))
        # var_u = Variable((params.sys_lat_nu, constraints.n_steps))
        # opt_problems: List[Problem] = []
        A = params.dynamic_lat_A
        B = params.dynamic_lat_B

        # self._lateral_problem = None
        x_target = np.vstack((constraints.d_target, np.zeros((params.sys_lat_nx - 1 + params.sys_lat_nu,
                                                              constraints.n_steps)))).flatten('F')

        # initial condition
        # c0 = var_x[:, 0] == np.array([constraints.d_target[0], 0.0, 0.0]).transpose()

        n_bounds = params.sys_lat_nx * 2 + params.sys_lat_nu
        n_vars = params.sys_lat_nx + params.sys_lat_nu
        lb = -np.inf + np.ones([constraints.n_steps * n_bounds, 1])
        ub = np.inf + np.ones([constraints.n_steps * n_bounds, 1])

        if pek_system is True or self._lateral_problem is None:
            # assemble constraint matrix
            C_mat = np.zeros([constraints.n_steps * n_bounds,
                              constraints.n_steps * n_vars])
            # initial state
            x_k_start = constraints.n_steps * n_bounds - params.sys_lat_nx
            x_k_end = x_k_start + params.sys_lat_nx
            C_mat[x_k_start:x_k_end,
            0:params.sys_lat_nx] = np.eye(params.sys_lat_nx)

            for t in range(constraints.n_steps):
                ## orientation based
                if pek_system is True:
                    A = np.array(
                        [[1, params.dt * lon_velocity[t], (params.dt ** 2) * 0.5 * (lon_velocity[t] ** 2), (params.dt ** 3) / 6 * (lon_velocity[t] ** 2)],
                         [0, 1, params.dt * lon_velocity[t], (params.dt ** 2) * 0.5 * lon_velocity[t]], [0, 0, 1, params.dt], [0, 0, 0, 1]])
                    B = np.array([(params.dt ** 4) / 24 * (lon_velocity[t] ** 2), (params.dt ** 3) / 6 * lon_velocity[t], (params.dt ** 2) * 0.5, params.dt]).reshape((-1,1))
                ##
                x_k_start = n_bounds * t
                x_k_end = n_bounds * t + params.sys_lat_nx
                # indices for states in constraint COLUMNS(!)
                x_k_start_c = n_vars * t
                x_k_end_c = n_vars * t + params.sys_lat_nx

                # x_min / x_max
                C_mat[x_k_start: x_k_end,
                      t * n_vars: t * n_vars + params.sys_lat_nx] = np.eye(params.sys_lat_nx)

                # u_min / u_max
                C_mat[x_k_end : + x_k_end + params.sys_lat_nu,
                      t * n_vars + params.sys_lat_nx: t * n_vars + params.sys_lat_nx + params.sys_lat_nu] \
                    = np.eye(params.sys_lat_nu)

                # x_k+1 = A @ x_k + B @ u
                if t < constraints.n_steps - 1:
                    x_k_start = x_k_end + params.sys_lat_nu
                    x_k_end = x_k_start + params.sys_lat_nx
                    C_mat[x_k_start: x_k_end,
                    x_k_start_c: x_k_end_c, ] = A
                    C_mat[x_k_start: x_k_end,
                    x_k_end_c: n_vars * (t + 1)] = B
                    C_mat[x_k_start: x_k_end,
                    n_vars * (t + 1): n_vars * (t + 1) + params.sys_lat_nx] = -np.eye(params.sys_lat_nx)

        # collect indices of variables
        x_indices = dict()
        a_max_sq = np.append(params.a_max_sq - np.square(lon_acceleration), params.a_max_sq)
        a_max = np.ones_like(a_max_sq)
        a_max[a_max_sq > 1] = np.sqrt(a_max_sq[a_max_sq > 1])

        for t in range(constraints.n_steps):
            # indices for states in constraint ROWS(!)
            x_k_start = n_bounds * t
            x_k_end = n_bounds * t + params.sys_lat_nx
            # indices for states in constraint COLUMNS(!)
            x_k_start_c = n_vars * t
            x_k_end_c = n_vars * t + params.sys_lat_nx
            x_indices[t] = np.arange(x_k_start_c, x_k_end_c)

            # x_min / x_max
            if pek_system:
                # x_min / x_max
                lb[x_k_start: x_k_end, :] = \
                    np.array([constraints.x_min[t], -0.5, -0.2, -0.2]).reshape([-1, 1])

                ub[x_k_start: x_k_end, :] = \
                    np.array([constraints.x_max[t],  0.5,  0.2,  0.2]).reshape([-1, 1])
            else:
                lb[x_k_start: x_k_end, :] = \
                    np.array([constraints.x_min[t], -params.lat_v_max, -a_max[t]]).reshape([-1, 1])

                ub[x_k_start: x_k_end, :] = \
                    np.array([constraints.x_max[t], params.lat_v_max, a_max[t]]).reshape([-1, 1])

            # x_k+1 = A @ x_k + B @ u
            if t < constraints.n_steps - 1:
                x_k_start = x_k_end
                x_k_end = x_k_end + params.sys_lat_nx
                lb[x_k_start: x_k_end] = np.zeros([params.sys_lat_nx, 1])
                ub[x_k_start: x_k_end] = np.zeros([params.sys_lat_nx, 1])
            # # u_min / u_max
            # lb[x_k_end + params.sys_lat_nx:
            #    x_k_end + params.sys_lat_nx + params.sys_lat_nu, :] = \
            #     - params.lat_j_max
            # ub[x_k_end + params.sys_lat_nx:
            #    x_k_end + params.sys_lat_nx + params.sys_lat_nu, :] = \
            #     params.lat_j_max

        # initial state
        x_k_start = constraints.n_steps * n_bounds - params.sys_lat_nx
        x_k_end = x_k_start + params.sys_lat_nx
        if pek_system is False:
            lb[x_k_start:x_k_end, :] = \
                np.array([constraints.d_target[0], 0.0, 0.0]).reshape([-1, 1])
            ub[x_k_start:x_k_end, :] = \
                np.array([constraints.d_target[0], 0.0, 0.0]).reshape([-1, 1])
        else:
            lb[x_k_start:x_k_end, :] = \
                np.array([constraints.d_target[0], 0.0, 0.0, 0.0]).reshape([-1, 1])
            ub[x_k_start:x_k_end, :] = \
                np.array([constraints.d_target[0], 0.0, 0.0, 0.0]).reshape([-1, 1])

        P = np.diag(np.tile(np.hstack([np.diag(params.Q), np.diag(params.R)]), reps=constraints.n_steps))
        # compensate reference trajectory x_target
        q = -x_target.reshape([1, -1]).dot(P).transpose()

        if pek_system is False:
            if self._lateral_problem is None:
                problem.setup(P=scipy.sparse.csc_matrix(P), q=q, A=scipy.sparse.csc_matrix(C_mat), l=lb, u=ub,
                              polish=True, verbose=False)
                # Keep generated binaries out of the installation and working tree.
                from importlib.util import module_from_spec, spec_from_file_location
                from pathlib import Path
                from tempfile import TemporaryDirectory
                with TemporaryDirectory() as work:
                    cwd = os.getcwd()
                    try:
                        os.chdir(work)
                        problem.codegen(os.path.join(work, "build"), FLOAT=False, LONG=False,
                                        python_ext_name="lat_solver", force_rewrite=True)
                        path = next(Path(work).glob("lat_solver*.so"))
                        spec = spec_from_file_location("lat_solver", path)
                        solver = module_from_spec(spec)
                        spec.loader.exec_module(solver)
                        self._lateral_problem = solver
                    finally:
                        os.chdir(cwd)

            try:
                self._lateral_problem.update_lower_bound(lb)
                self._lateral_problem.update_upper_bound(ub)
                self._lateral_problem.update_lin_cost(q)
            except:
                warnings.warn("Problem with setting up solver, maybe it needs to be rebuild?")
                raise

            solution, _, code = self._lateral_problem.solve()[:3]

        else:
            problem.setup(P=scipy.sparse.csc_matrix(P), q=q, A=scipy.sparse.csc_matrix(C_mat), l=lb, u=ub,
                          polish=False, linsys_solver="mkl pardiso", verbose=False)
            self._lateral_problem = problem
            results = self._lateral_problem.solve()
            code = results.info.status_val
            solution = results.x



        # plt.figure()
        # plt.plot(lb)
        # plt.plot(ub)
        # plt.show()
        # problem.codegen(os.path.join(os.path.dirname(__file__)))
        # opt_problem = sum(opt_problems)
        # opt_problem.constraints.append(c0)
        # opt_problem.solve(verbose=params.verbose)

        # check if status == "solved"
        # print("SOLVED WITH CODE", code)
        if code not in (1, 2, -2):
            return False, None, None
        else:
            return True, x_indices, solution

    def _extract_lateral_trajectory_osqp(self, actor_id, traj_data: TrajData, solution: np.ndarray,
                                         indices: Dict[int, np.ndarray]):
        traj = traj_data.get_actor_view(actor_id, (StateType.lat_d, StateType.lat_v, StateType.lat_a))
        lon_state = traj_data.get_actor_view(actor_id, (StateType.lon_v, StateType.lon_a))
        if solution[indices[0]].size  == 3:
            for t, state in enumerate(traj):
                state[:] = solution[indices[t]]
        elif solution[indices[0]].size  == 4:
            for t, state in enumerate(traj):
                state[:] = np.array([solution[indices[t]][0], solution[indices[t]][0] * lon_state[t,0], solution[indices[t]][0] * lon_state[t,1]])
        else:
            raise ValueError(f"{solution[indices[0]].size}")
        traj_data.set_trajectory(traj, actor_id, (StateType.lat_d, StateType.lat_v, StateType.lat_a))
        return traj

    def solve_with_trajdata(self, traj_data: TrajData, actor_id: int, constraints: Constraints, params:ScenarioParamsBase):
        trajectory_array = traj_data.get_actor_view(actor_id, (StateType.lon_v, StateType.lon_a,))
        solved, indices, solution = self.solve_lateral_vehicle_osqp(trajectory_array[:-1,1], constraints=constraints, params=params,
                                                                    lon_velocity=trajectory_array[:,0])
        if solved:
            self._extract_lateral_trajectory_osqp(actor_id, traj_data, solution=solution, indices=indices)
        else:
            j_min = params.j_min
            j_max = params.j_max
            a_min = params.a_min
            a_max = params.a_max

            # params.j_min = -1e8
            # params.j_max = 1e8
            params.a_min = -100
            params.a_max = 100

            solved, indices, solution = self.solve_lateral_vehicle_osqp(trajectory_array[:, 0], constraints=constraints,
                                                                        params=params)
            params.j_min = j_min
            params.j_max = j_max
            params.a_min = a_min
            params.a_max = a_max

            if not solved:
                raise RuntimeError(f"Could not solve lateral trajectory for actor {actor_id}!")
            else:
                self._extract_lateral_trajectory_osqp(actor_id, traj_data, solution=solution, indices=indices)
