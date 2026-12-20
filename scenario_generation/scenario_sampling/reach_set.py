import time
import warnings
from typing import Union
import numpy as np
import matplotlib.pyplot as plt

import tiv_reach as pycrreach
import shapely.geometry
from commonroad.common.util import Interval
from tiv_reach import Polyhedron2VRep
from scenario_generation.base_config.scenario_parameters import ScenarioParamsBase
from scenario_generation.common.math import DoubleIntegratorOrder2
from scenario_generation.scenario_sampling.base_config import ScenarioSamplingParamsBase
from scenario_generation.scenario_sampling.util import FeasibilityError, SamplingDirection
from shapely.geometry import Polygon


class ReachIntCC:
    def __init__(self, poly_init, poly_reach_u: pycrreach.Polyhedron2VRep, time_step: int,
                 poly_reach_u_inv: pycrreach.Polyhedron2VRep, conf: ScenarioSamplingParamsBase):
        self.poly_reach: Polyhedron2VRep = poly_init
        self.poly_reach_u: Polyhedron2VRep = poly_reach_u
        self.poly_reach_u_inv = poly_reach_u_inv
        self.time_step: int = time_step
        self.conf: ScenarioSamplingParamsBase = conf
        # assert type(conf) == TivConf

    @staticmethod
    def create_reach_u(dt, a_min, a_max, constant_input, forward=True):
        """Creates reachable set for one time step dt."""
        if constant_input is True:
            p = pycrreach.Polyhedron2VRep()
            if forward:
                p.add_point(0.5 * dt ** 2 * a_min, dt * a_min)
                p.add_point(0.5 * dt ** 2 * a_max, dt * a_max)
            else:
                p.add_point(-0.5 * dt ** 2 * a_min, -dt * a_min)
                p.add_point(-0.5 * dt ** 2 * a_max, -dt * a_max)
        else:
            if forward is True:
                p = pycrreach.create_reach_u(dt, a_min, a_max)
            else:
                raise NotImplementedError

        return p

    @classmethod
    def initialize(cls, s_min, s_max, v_min, v_max, scenario_params: ScenarioParamsBase):
        poly_init = cls._create_box_poly(s_min, s_max, v_min, v_max)

        poly_reach_u = cls.create_reach_u(scenario_params.dt, a_min=scenario_params.a_min, a_max=scenario_params.a_max,
                                          constant_input=scenario_params.pw_constant_inputs)
        poly_reach_u_inv = cls.create_reach_u(scenario_params.dt, a_min=scenario_params.a_min,
                                              a_max=scenario_params.a_max,
                                              constant_input=scenario_params.pw_constant_inputs, forward=False)

        self = cls(poly_init, poly_reach_u, time_step=0, poly_reach_u_inv=poly_reach_u_inv, conf=scenario_params)
        return self

    @classmethod
    def copy(cls, reach_int_cc):
        return cls(reach_int_cc.poly_reach.copy(),
                   poly_reach_u=reach_int_cc.poly_reach_u,
                   time_step=reach_int_cc.time_step,
                   poly_reach_u_inv=reach_int_cc.poly_reach_u_inv,
                   conf=reach_int_cc.conf)

    def __copy__(self):
        return ReachIntCC.copy(self)

    def __deepcopy__(self, memodict={}):
        memodict[id(self)] = ReachIntCC.copy(self)
        return memodict[id(self)]

    @staticmethod
    def _create_box_poly(s_min, s_max, v_min, v_max):
        assert s_min <= s_max
        assert v_min <= v_max
        poly = pycrreach.Polyhedron2VRep()
        poly.add_point(s_min, v_max)
        poly.add_point(s_min, v_min)
        poly.add_point(s_max, v_min)
        poly.add_point(s_max, v_max)
        return poly

    @property
    def min_x(self):
        return self.poly_reach.min_x()

    @min_x.setter
    def min_x(self, min_x: float):
        # assert not self.is_singular, "trying to constraint singular reachset!"
        if min_x > self.min_x:
            self.poly_reach.intersect_halfspace(-1., 0., -min_x)

    def set_min_x(self, min_x: float, self_min_x: float):
        # assert not self.is_singular, "trying to constraint singular reachset!"
        if min_x > self_min_x:
            self.poly_reach.intersect_halfspace(-1., 0., -min_x)

    @property
    def max_x(self):
        return self.poly_reach.max_x()

    @max_x.setter
    def max_x(self, max_x: float):
        # assert not self.is_singular, "trying to constraint singular reachset!"
        if max_x < self.max_x:
            self.poly_reach.intersect_halfspace(1., 0., max_x)

    def set_max_x(self, max_x: float, self_max_x: float):
        # assert not self.is_singular, "trying to constraint singular reachset!"
        if max_x < self_max_x:
            self.poly_reach.intersect_halfspace(1., 0., max_x)

    @property
    def int_x(self):
        return Interval(self.min_x, self.max_x)

    @property
    def int_y(self):
        return Interval(self.min_y, self.max_y)

    @property
    def min_y(self):
        return self.poly_reach.min_y()

    @min_y.setter
    def min_y(self, min_y: float):
        # assert not self.is_singular, "trying to constraint singular reachset!"
        if min_y > self.min_y:
            self.poly_reach.intersect_halfspace(0., -1., -min_y)

    def set_min_y(self, min_y: float, self_min_y: float):
        # assert not self.is_singular, "trying to constraint singular reachset!"
        if min_y > self_min_y:
            self.poly_reach.intersect_halfspace(0., -1., -min_y)

    @property
    def max_y(self):
        return self.poly_reach.max_y()

    @max_y.setter
    def max_y(self, max_y: float):
        # assert not self.is_singular, "trying to constraint singular reachset!"
        if max_y < self.max_y:
            self.poly_reach.intersect_halfspace(0., 1., max_y)

    def set_max_y(self, max_y: float, self_max_y: float):
        # assert not self.is_singular, "trying to constraint singular reachset!"
        if max_y < self_max_y:
            self.poly_reach.intersect_halfspace(0., 1., max_y)

    # @min_x.setter
    # def min_x(self, min_x: float):
    #     # assert not self.is_singular, "trying to constraint singular reachset!"
    #     self.poly_reach.set_min_x(min_x)
    #
    # def set_min_x(self, min_x: float, self_min_x: float):
    #     # assert not self.is_singular, "trying to constraint singular reachset!"
    #     if min_x > self_min_x:
    #         # self.poly_reach.intersect_halfspace(-1., 0., -min_x)
    #         self.poly_reach.set_min_x(min_x)
    #
    # @property
    # def max_x(self):
    #     return self.poly_reach.max_x()
    #
    # @max_x.setter
    # def max_x(self, max_x: float):
    #     # assert not self.is_singular, "trying to constraint singular reachset!"
    #     self.poly_reach.set_max_x(max_x)
    #
    # def set_max_x(self, max_x: float, self_max_x: float):
    #     # assert not self.is_singular, "trying to constraint singular reachset!"
    #     if max_x < self_max_x:
    #         # self.poly_reach.intersect_halfspace(1., 0., max_x)
    #         self.poly_reach.set_max_x(max_x)

    # @min_y.setter
    # def min_y(self, min_y: float):
    #     # assert not self.is_singular, "trying to constraint singular reachset!"
    #     self.poly_reach.set_min_y(min_y)
    #     # if min_y > self.min_y:
    #     #     self.poly_reach.intersect_halfspace(0., -1., -min_y)
    #
    # def set_min_y(self, min_y: float, self_min_y: float):
    #     # assert not self.is_singular, "trying to constraint singular reachset!"
    #     if min_y > self_min_y:
    #         # self.poly_reach.intersect_halfspace(0., -1., -min_y)
    #         self.poly_reach.set_min_y(min_y)
    #
    # @property
    # def max_y(self):
    #     return self.poly_reach.max_y()
    #
    # @max_y.setter
    # def max_y(self, max_y: float):
    #     # assert not self.is_singular, "trying to constraint singular reachset!"
    #     self.poly_reach.set_max_y(max_y)
    #     # if max_y < self.max_y:
    #     #     self.poly_reach.intersect_halfspace(0., 1., max_y)
    #
    # def set_max_y(self, max_y: float, self_max_y: float):
    #     # assert not self.is_singular, "trying to constraint singular reachset!"
    #     if max_y < self_max_y:
    #         # self.poly_reach.intersect_halfspace(0., 1., max_y)
    #         self.poly_reach.set_max_y(max_y)
    @property
    def min_max_x(self):
        return self.poly_reach.minmax_x()

    @property
    def min_max_y(self):
        return self.poly_reach.minmax_y()

    @property
    def dx(self):
        min_x, max_x = self.min_max_x
        return max_x - min_x

    @property
    def dy(self):
        min_y, max_y = self.min_max_y
        return max_y - min_y

    @property
    def extremal_position_polyhedron(self):
        return self._create_box_poly(**(self.min_max_x + self.min_max_y))

    def point_within(self, point: np.ndarray, x_tol=0.0, y_tol=0.0) -> bool:
        """
        :return: True if point is within reachset
        """
        min_x, max_x = self.min_max_x
        if min_x - x_tol >= point[0] or max_x + x_tol <= point[0]:
            return False
        min_y, max_y = self.velocity_bounds(point[0])
        if min_y is None:
            # when point[0] slightly out of bounds
            if self.min_y - y_tol >= point[1] or self.max_y + y_tol <= point[1]:
                return False
        else:
            if min_y - y_tol >= point[1] or max_y + y_tol <= point[1]:
                return False
        return True

    def velocity_bounds(self, position: float):
        # tmp_poly = self.poly_reach.copy()
        lb, ub = self.poly_reach.get_y_bounds_at_x(position)
        # if lb is None or abs(lb) > 10000:
        #     # print(tmp_poly.get_vertices())
        #     # print('x:', position, "bounds:", tmp_poly.min_x(), tmp_poly.max_x())
        #     import matplotlib.pyplot as plt
        #     plt.figure()
        #     plt.plot([position, position], [self.min_y, self.max_y])
        #     for v in tmp_poly.get_vertices():
        #         plt.scatter(v[0], v[1], c='k')
        #     plt.autoscale()
        #     plt.title('Cannot compute velcoity, out of x bounds')
        #     plt.show(block=False)
        #
        #     # plt.close('all')
        # del tmp_poly
        return lb, ub

    def get_feasible_acceleration_from_state(self, x0: float, v0: float, sampling_direction,
                                             reachs_next: "ReachIntCC" = None):
        assert not np.nan in (x0, v0)
        if sampling_direction == SamplingDirection.FORWARD:
            backwards = False
        elif sampling_direction == SamplingDirection.BACKWARD:
            backwards = True
        else:
            raise ValueError(str(sampling_direction))
        a_min, a_max, state_x, state_v = self.poly_reach.get_bounds_for_a(x0, v0, self.conf.a_min + 0.0,
                                                                          self.conf.a_max + 0.0, self.conf.dt,
                                                                          backwards)
        if a_max is None and a_min is None:
            plot = True
            single_state = None
        else:
            if 0.0 <= a_max - self.conf.a_max < 0.5:
                a_max = self.conf.a_max + 0.0
            if 0.0 <= self.conf.a_min - a_min < 0.5:
                a_min = self.conf.a_min + 0.0
            # print(self.conf.a_min - a_min, self.conf.a_min, a_min)

            single_state = np.array([state_x, state_v]) if state_x is not None else None
            # if single_state is not None:
            #     plt.figure()
            #     v = self.poly_reach.get_vertices()
            #     plt.fill(v[:, 0], v[:, 1], c='k', fill=False)
            #     v = reachs_next.poly_reach.get_vertices()
            #     plt.fill(v[:, 0], v[:, 1], c='b', fill=False)
            #
            #     plt.scatter([x0], [v0], marker='x', c='k')
            #     #backpropo next
            #     draw_plane(a1=-1, a2=-self.conf.dt, b=-(reachs_next.min_x - reachs_next.conf.a_max * self.conf.dt_2),
            #                plot_box=self.poly_reach,
            #                c="r")
            #     draw_plane(a1=1, a2=self.conf.dt, b=reachs_next.max_x - reachs_next.conf.a_min * self.conf.dt_2,
            #                plot_box=self.poly_reach, c="g")
            #
            #     plt.title(f"correction")
            #     plt.show(block=False)

            if None not in (a_min, a_max):
                if 0 < a_min - a_max < 0.5:
                    a_min = min(a_min, a_max)

                # assert a_max >= a_min, f" {a_min} not <= {a_max}"
                if a_max < a_min:
                    plot = True
                else:
                    plot = False
                delta_a = 1e-6
                delta_a = min(delta_a, (a_max - a_min) / 2 - 2 * delta_a)
                if delta_a > 0.0:
                    a_min += delta_a
                    a_max -= delta_a
                    assert a_max >= a_min

        if plot and self.conf.plot_debug is True:  # is not None:#self.time_step<=45-18:#single_state is not None:
            f = DoubleIntegratorOrder2.from_config(self.conf)
            plt.figure()
            plt.scatter([x0], [v0], marker='x', c='k')
            plt.text(x0, v0, "target state", c='k')
            if single_state is not None:
                plt.scatter(single_state[0], single_state[1], marker='x', s=100, c='b', zorder=1000)
                plt.text(single_state[0], single_state[1], "single state")

            a_min2 = self.conf.a_min
            a_max2 = self.conf.a_max
            v = self.poly_reach.get_vertices()
            plt.fill(v[:, 0], v[:, 1], c='k', fill=False)
            plt.scatter(v[:, 0], v[:, 1], c='k')
            for i_v, v_tmp in enumerate(v):
                if i_v < len(v) - 1:
                    plt.text(v_tmp[0], v_tmp[1], str(i_v))
                else:
                    plt.text(v_tmp[0], v_tmp[1], str(i_v) + f" {'prev' if backwards else 'next'} set")

            dt = self.conf.dt
            if backwards is True:
                x0_, v0_ = f.integrate_backward(x0, v0, a_min2)  # x0 - v0 * dt - 0.5 * dt ** 2 * a_min2
                x1, v1 = f.integrate_backward(x0, v0, a_max2)
            else:
                x0_, v0_ = f.integrate_forward(x0, v0, a_min2)  # x0 - v0 * dt - 0.5 * dt ** 2 * a_min2
                x1, v1 = f.integrate_forward(x0, v0, a_max2)
            # v0_ = v0 - a_min2*dt
            # v1 = v0 - a_max2 * dt
            plt.plot([x0_, x1], [v0_, v1], c="b")
            plt.scatter([x0_], [v0_], marker="x", c='g', linewidths=2, zorder=100)
            plt.scatter([x1], [v1], marker="x", c="r", linewidths=2, zorder=100)
            if reachs_next is not None:
                # plot backpropagation of next reachset
                draw_plane(a1=-1, a2=-self.conf.dt, b=-(reachs_next.min_x - reachs_next.conf.a_max * self.conf.dt_2),
                           plot_box=self.poly_reach,
                           c="r")
                draw_plane(a1=1, a2=self.conf.dt, b=reachs_next.max_x - reachs_next.conf.a_min * self.conf.dt_2,
                           plot_box=self.poly_reach, c="g")

            # intersected
            if not None in (a_min, a_max):
                if backwards:
                    x0_, v0_ = f.integrate_backward(x0, v0, a_min)  # x0 - v0 * dt - 0.5 * dt ** 2 * a_min2
                    x1, v1 = f.integrate_backward(x0, v0, a_max)
                else:
                    x0_, v0_ = f.integrate_forward(x0, v0, a_min)  # x0 - v0 * dt - 0.5 * dt ** 2 * a_min2
                    x1, v1 = f.integrate_forward(x0, v0, a_max)
                plt.plot([x0_, x1], [v0_, v1], c="b", ls="--")
                plt.scatter([x0_], [v0_], marker="o", c='b')
                plt.scatter([x1], [v1], marker="o", c="b")
                plt.title(f'feasible (Intersection: o-o), a=[{a_min}, {a_max}]')
            else:
                plt.title('infeasible')

            if backwards:
                ReachIntCC.copy(self)
                prop_prev = ReachIntCC.propagate(ReachIntCC.copy(self))
                v = prop_prev.poly_reach.get_vertices()
                plt.fill(v[:, 0], v[:, 1], c='y', fill=False)
                if reachs_next is not None:
                    v = reachs_next.poly_reach.get_vertices()
                    plt.scatter(v[:, 0], v[:, 1], c='k')

            # reprop
            # draw_plane(a1=-1, a2=self.conf.dt, b=-(self.min_x - self.conf.a_max * self.conf.dt_2),
            #            plot_box=self.poly_reach, c="b")
            # draw_plane(a1=1, a2=-self.conf.dt, b=self.max_x - self.conf.a_min * self.conf.dt_2,
            #            plot_box=self.poly_reach, c="b")

            plt.show(block=False)
            plt.pause(0.01)

        if a_min is None or a_max is None:
            raise FeasibilityError("Reachset unreachable!")

        return a_min, a_max, single_state

    def intersect_x_interval(self, x_interval: Interval):
        self.min_x = x_interval.start
        self.max_x = x_interval.end

    def intersect_y_interval(self, y_interval: Interval):
        self.min_y = y_interval.start
        self.max_y = y_interval.end

    @property
    def is_empty(self):
        return self.poly_reach.is_empty()

    @property
    def is_singular(self):
        # assert not self.is_empty
        return self.poly_reach.is_point()
        # n = self.poly_reach.n_vertices()
        # return n == 1 or (n<5 and 1e-2 > self.poly_reach.max_x() - self.poly_reach.min_x()
        #                       and 1e-2 > self.poly_reach.max_y() - self.poly_reach.min_y())

    @classmethod
    def propagate(cls, reach_int: "ReachIntCC") -> "ReachIntCC":
        poly_prop = reach_int.poly_reach.copy()
        # poly_prop.linear_map(reach_int.conf.dynamic_lon_A[0, 0], reach_int.conf.dynamic_lon_A[0, 1],
        #                      reach_int.conf.dynamic_lon_A[1, 0], reach_int.conf.dynamic_lon_A[1, 1])
        poly_prop.linear_reach(reach_int.conf.dt)
        poly_prop = poly_prop.minkowski_sum(reach_int.poly_reach_u)
        prop_int = cls(poly_prop, reach_int.poly_reach_u, reach_int.time_step + 1, reach_int.poly_reach_u_inv,
                       reach_int.conf)
        return prop_int

    @classmethod
    def propagate_inverse(cls, reach_int: "ReachIntCC") -> "ReachIntCC":
        poly_prop = reach_int.propagate_inverse_polyh()
        prop_int = cls(poly_prop, reach_int.poly_reach_u, reach_int.time_step + 1, reach_int.poly_reach_u_inv,
                       reach_int.conf)
        return prop_int

    def propagate_inverse_polyh(self):
        poly_prop = self.poly_reach.copy()
        poly_prop: Polyhedron2VRep = poly_prop.minkowski_sum(self.poly_reach_u_inv)
        # poly_prop.linear_map(self.conf.dynamic_lon_Ainv[0, 0], self.conf.dynamic_lon_Ainv[0, 1],
        #                      self.conf.dynamic_lon_Ainv[1, 0], self.conf.dynamic_lon_Ainv[1, 1])
        poly_prop.linear_reach(-self.conf.dt)
        return poly_prop

    # def propagate_repeat(self, reachset_next: "ReachIntCC", box_prop=False, tt=-1, force_plot=False) -> bool:
    #     if reachset_next.is_singular:
    #         return True
    #     cpp = reachset_next.poly_reach.copy() # TODO: for debug
    #     assert not reachset_next.is_empty, f"Empty at tt {tt}"
    #
    #     # if box_prop is True:
    #         # prop_box = ReachIntCC(self.extremal_position_polyhedron, self.poly_reach_u, time_step=self.time_step,
    #         #                       conf=self.conf)
    #         # prop_box = ReachIntCC.propagate(prop_box)
    #         # reachset_next.max_x = self.max_x + self.conf.a_max * self.conf.dt_2 + self.max_y * self.conf.dt
    #         # reachset_next.min_x = self.min_x + self.conf.a_min * self.conf.dt_2 + self.min_y * self.conf.dt
    #         # reachset_next.max_y = self.max_y + self.conf.a_max * self.conf.dt
    #         # reachset_next.min_y = self.min_y + self.conf.a_min * self.conf.dt
    #
    #     reachset_next.poly_reach.intersect_halfspace(-1, self.conf.dt,
    #                                                  -(self.min_x + self.conf.a_min * self.conf.dt_2))
    #     conv = True
    #     if not is_convex(reachset_next.poly_reach):
    #         force_plot = True
    #         conv = False
    #     reachset_next.poly_reach.intersect_halfspace(1, -self.conf.dt,
    #                                                  self.max_x + self.conf.a_max * self.conf.dt_2)
    #     if not is_convex(reachset_next.poly_reach):
    #         force_plot = True
    #         conv = False
    #
    #     if reachset_next.is_empty or force_plot is True:
    #         plt.figure()
    #         draw_object(cpp)
    #         # plt.plot([self.min_x + self.conf.a_max * self.conf.dt_2, self.max_x + self.conf.a_min * self.conf.dt_2], [cpp.min_y(), cpp.max_y()])
    #         draw_plane(a1=-1, a2=self.conf.dt, b=-(self.min_x + self.conf.a_min * self.conf.dt_2), plot_box=cpp, c="b")
    #         draw_plane(a1=1, a2=-self.conf.dt, b=  self.max_x + self.conf.a_max * self.conf.dt_2, plot_box=cpp, c="b")
    #
    #         v = cpp.get_vertices()
    #         plt.fill(v[:, 0], v[:, 1], c='k', fill=False)
    #         plt.scatter(v[:, 0], v[:, 1], c='k')
    #         v = self.poly_reach.get_vertices()
    #         plt.fill(v[:,0], v[:,1], c='r', fill=False)
    #         plt.scatter(v[:, 0], v[:, 1], c='r')
    #         v = reachset_next.poly_reach.get_vertices()
    #         plt.fill(v[:, 0], v[:, 1], c='g', fill=False, zorder=100)
    #         plt.scatter(v[:, 0], v[:, 1], c='g')
    #         # actual propagation
    #         prop_actual = ReachIntCC.propagate(self)
    #         v = prop_actual.poly_reach.get_vertices()
    #         plt.fill(v[:, 0], v[:, 1], c='m', fill=False, zorder=100)
    #         plt.scatter(v[:, 0], v[:, 1], c='m')
    #         plt.autoscale()
    #         plt.title('reprop' + str(tt))
    #         plt.show(block=False)
    #         if conv is False:
    #             raise ValueError()
    #     # update relations
    #     reachset_next.pred = self
    #     self.succ = reachset_next
    #     if reachset_next.is_empty:
    #         return False
    #     else:
    #         return True

    def propagate_repeat(self, reachset_next: "ReachIntCC", box_prop=False, tt=-1, force_plot=False,
                         overapproximative=False) -> bool:
        # if force_plot is True:
        #     plt.figure()
        #     v = reachset_next.poly_reach.get_vertices()
        #     plt.fill(v[:, 0], v[:, 1], c='k', lw=2, fill=False)
        #     plt.scatter(v[:, 0], v[:, 1], c='k')
        #
        #     v = self.poly_reach.get_vertices()
        #     plt.fill(v[:, 0], v[:, 1], c='b', fill=False)
        #     plt.scatter(v[:, 0], v[:, 1], c='b')
        #
        #     reprop = ReachIntCC.propagate(self)
        #     reprop.max_x = reachset_next.max_x
        #     reprop.min_x = reachset_next.min_x
        #     reprop.max_y = reachset_next.max_y
        #     reprop.min_y = reachset_next.min_y
        # # if force_plot is True:
        #     v = reprop.poly_reach.get_vertices()
        #     plt.fill(v[:, 0], v[:, 1], c='k', ls="--", fill=False)
        #     plt.scatter(v[:, 0], v[:, 1], c='k')
        #
        #     # draw_plane(a1=-1, a2=self.conf.dt, b=-(self.min_x + self.conf.a_min * self.conf.dt_2), plot_box=reachset_next, c="g")
        #     # draw_plane(a1=1, a2=-self.conf.dt, b=  self.max_x + self.conf.a_max * self.conf.dt_2, plot_box=reachset_next, c="r")
        #
        #     if reachset_fut is not None:
        #         # reachset_fut.backpropagate(reprop, y_crop=False)
        #
        #         v = reprop.poly_reach.get_vertices()
        #         plt.fill(v[:, 0], v[:, 1], c='g', ls="-", fill=False)
        #         plt.scatter(v[:, 0], v[:, 1], c='g')
        #     plt.show(block=False)
        if reachset_next.is_empty:
            return False
        elif reachset_next.is_singular:
            return True

        # reprop = ReachIntCC.propagate(self)
        # if self.is_empty:
        #     return False
        # assert reachset_next.poly_reach.n_vertices() > 0, f"{self.poly_reach.get_vertices()}"
        # assert reprop.poly_reach.n_vertices() > 0, f"{self.poly_reach.get_vertices()}"
        # # raise ValueError()
        # reprop.max_x = reachset_next.max_x
        # reprop.min_x = reachset_next.min_x
        # reprop.max_y = reachset_next.max_y
        # reprop.min_y = reachset_next.min_y
        # reachset_next.poly_reach = reprop.poly_reach
        # if reachset_fut is not None:
        #     reachset_fut.backpropagate(reprop, y_crop=False)
        # # plt.sho
        # if reachset_next.is_empty:
        #     return False
        if self.conf.plot_debug:
            cpp = reachset_next.poly_reach.copy()  # TODO: for debug
        # assert not reachset_next.is_empty, f"Empty at tt {tt}"

        if overapproximative is True:
            def _prop(dt, dt2, min_x, max_x, min_y, max_y, a_min, a_max):
                # normals = []
                b = np.zeros((4,1))
                normals = np.array([[dt, -dt2],
                            [1., -dt],
                            [-dt, dt2],
                            [-1, dt]])

                b[0,0] = normals[0,:] @ np.array([max_x + max_y * dt,
                                                max_y])
                b[1,0] = normals[1,:] @ np.array([max_x + max_y * dt + 0.5 * dt ** 2 * a_min,
                                       max_y + a_min * dt])
                b[2,0] = normals[2,:] @ np.array([min_x + min_y * dt,
                                        min_y])
                b[3,0] = normals[3,:] @ np.array([min_x + min_y * dt + dt2 * a_max,
                                                min_y + a_max * dt])
                return normals, b

            min_x, max_x = self.poly_reach.minmax_x()
            min_y, max_y = self.poly_reach.minmax_y()
            normals, b = _prop(self.conf.dt, self.conf.dt_2, min_x, max_x, min_y, max_y, self.conf.a_min, self.conf.a_max)
            for i in range(4):
                reachset_next.poly_reach.intersect_halfspace(normals[i,0], normals[i,1], b[i])

            # reachset_next.poly_reach.intersect_halfspace(-1, self.conf.dt,
            #                                              -(self.min_x + self.conf.a_min * self.conf.dt_2))
            reachset_next.max_y = self.max_y + self.conf.a_max * self.conf.dt
            reachset_next.min_y = self.min_y + self.conf.a_min * self.conf.dt
        else:
            reprop = ReachIntCC.propagate(self)
            # n0 = reprop.poly_reach.n_vertices()
            reprop.poly_reach.remove_duplicates_start_end(1e-6)
            reachset_next.poly_reach.remove_duplicates_start_end(1e-6)
            # print("REMOVED!!") if reprop.poly_reach.n_vertices() != n0 else None

            if False:
                # SHAPELY
                # reachset_nextccccc = ReachIntCC.copy(reachset_next)
                # reachset_nextccccc_save = ReachIntCC.copy(reachset_next)

                p_prop = shapely.geometry.Polygon(shell=reprop.poly_reach.get_vertices())
                p_next = shapely.geometry.Polygon(shell=reachset_next.poly_reach.get_vertices())
                # if not p_prop.is_valid or not p_next.is_valid:
                #     raise ValueError("INVALID SHAPELY!")
                # print('NExt')
                try:
                    intersection = p_prop.intersection(p_next)
                except shapely.errors.TopologicalError:
                    force_plot = True

                if not force_plot:
                    if isinstance(intersection, shapely.geometry.GeometryCollection):
                        intersection = [ss for ss in intersection if type(ss) == shapely.geometry.Polygon]
                        if len(intersection) not in [1]:
                            print(len(intersection))
                            raise NotImplementedError
                        v = np.array(list(zip(*intersection[0].exterior.coords.xy)))
                    elif isinstance(intersection, shapely.geometry.Polygon):
                        try:
                            v = np.array(list(zip(*intersection.exterior.coords.xy)))
                        except:
                            print("COORDS:", intersection.exterior.coords)
                            force_plot = True
                            # raise FeasibilityError("Empty intersection :(")
                    else:
                        print(type(intersection))
                        print(intersection)
                        raise NotImplementedError

                    if not force_plot:
                        reachset_next.poly_reach = Polyhedron2VRep(v)
            else:
                # CPP
                # print('NEW')
                # translate
                reprop = ReachIntCC.propagate(self)
                reprop.poly_reach.convex_hull()

                # v_trans: np.array = reprop.poly_reach.get_vertices()
                # TOL = 1e-5
                # # v_trans[:, 1] = v_trans[:, 1] - TOL
                # v_trans[:, 0] = v_trans[:, 0] - TOL
                # reprop.poly_reach = Polyhedron2VRep(v_trans.tolist())

                reachset_next.poly_reach.intersect_polyhedron(reprop.poly_reach)

            # pyt_a = shapely.geometry.Polygon(shell=reachset_next.poly_reach.get_vertices()).area
            # if reachset_nextccccc.poly_reach.n_vertices() < 3:
            #     cpp_a = 0
            # else:
            #     cpp_a = shapely.geometry.Polygon(shell=reachset_nextccccc.poly_reach.get_vertices()).area
            #
            # if abs(pyt_a - cpp_a)/max(pyt_a, cpp_a) > 0.01:
            #
            #     print(reachset_nextccccc_save.poly_reach.get_vertices())
            #     plt.figure()
            #     draw_polyh(reachset_nextccccc_save.poly_reach, lw=7, c="k")
            #     draw_polyh(reachset_next.poly_reach, lw=3, c="g")
            #     draw_polyh(reprop.poly_reach, lw=2, ls="--", c="b")
            #     draw_polyh(reachset_nextccccc.poly_reach, lw=1, ls="--", c="r")
            #
            #     v_trans: np.array = reachset_nextccccc_save.poly_reach.get_vertices()
            #     TOL = 1e-5
            #     v_trans[:,1] = v_trans[:,1] - TOL
            #     v_trans[:, 0] = v_trans[:, 0] - TOL
            #     reachset_nextccccc_save.poly_reach = Polyhedron2VRep(v_trans.tolist())
            #     draw_polyh(reachset_nextccccc_save.poly_reach, lw=2, ls="--", c="r")
            #     plt.show(block=False)
            #     reachset_nextccccc_save.poly_reach.intersect_polyhedron(reprop.poly_reach)
            #     draw_polyh(reachset_nextccccc_save.poly_reach, lw=1, ls="--", c="y")
            #     try:
            #         cpp_a = shapely.geometry.Polygon(shell=reachset_nextccccc_save.poly_reach.get_vertices()).area
            #     except ValueError:
            #         cpp_a = 0
            #     plt.title("ratio now " + str(cpp_a/pyt_a))
            #     plt.show(block=True)
            #     reachset_nextccccc = reachset_nextccccc_save
            #     # plt.pause(100)
            # reachset_next.poly_reach = reachset_nextccccc.poly_reach
            # p_next = shapely.geometry.Polygon(shell=reachset_next.poly_reach.get_vertices())
            # if not p_next.is_valid:
            #     raise ValueError("INVALID SHAPELY!")
            # draw_polyh(reachset_next.poly_reach, ls="--", c="b")
            # plt.show(block=True)
            # END CPP

            # for ss in intersection:
            #     if isinstance(ss, shapely.geometry.Polygon):
            #         ii = ss.exterior.coords.xy
            #         ii = np.array(list(zip(*ii)))
            #         plt.fill(ii[:,0], ii[:,1], fill=False)
            #     elif isinstance(ss, shapely.geometry.LineString):
            #         ii = np.array(list(zip(*ss.xy)))
            #         plt.scatter(ii[:, 0], ii[:, 1], c='r')

            # plt.figure()
            # for p in intersection:
            #     p = np.array(p)
            #     plt.fill(p[:,0], p[:,1], fill=False)
            # plt.show()

        conv = True
        if not is_convex(reachset_next.poly_reach):
            force_plot = True
            conv = False
        # reachset_next.poly_reach.intersect_halfspace(1, -self.conf.dt,
        #                                              self.max_x + self.conf.a_max * self.conf.dt_2)
        if not is_convex(reachset_next.poly_reach):
            force_plot = True
            conv = False

        if self.conf.plot_debug is True and (reachset_next.is_empty or force_plot is True):
            # raise ValueError
            f = plt.figure()
            # plt.plot([self.min_x + self.conf.a_max * self.conf.dt_2, self.max_x + self.conf.a_min * self.conf.dt_2], [cpp.min_y(), cpp.max_y()])
            # for n, b in zip(normals, b):
            #     draw_plane(a1=n[0], a2=n[1], b=b, plot_box=cpp, c="b")
            # draw_plane(a1=1, a2=-self.conf.dt, b=  self.max_x + self.conf.a_max * self.conf.dt_2, plot_box=cpp, c="b")

            # v = cpp.get_vertices()
            # plt.fill(v[:, 0], v[:, 1], c='k', fill=False)
            # plt.scatter(v[:, 0], v[:, 1], c='k')
            v = self.poly_reach.get_vertices()
            plt.fill(v[:, 0], v[:, 1], c='r', fill=False)
            plt.scatter(v[:, 0], v[:, 1], c='r')
            plt.text(v[-1, 0], v[-1, 1], s="current set", c='r')
            if not reachset_next.is_empty:
                v = reachset_next.poly_reach.get_vertices()
                plt.fill(v[:, 0], v[:, 1], c='g', lw=2, fill=False, zorder=100)
                plt.scatter(v[:, 0], v[:, 1], c='g')
                for ii, vv in enumerate(v):
                    plt.text(vv[0] + .1 + np.random.uniform(0, 0.03), vv[1] - .1, c='g', s=str(ii))
                plt.text(v[-1, 0], v[-1, 1], s="overapprox reprop result", c='g')
            # actual propagation
            prop_actual = ReachIntCC.propagate(self)
            v = prop_actual.poly_reach.get_vertices()
            plt.fill(v[:, 0], v[:, 1], c='m', ls="--", fill=False, zorder=100)
            plt.scatter(v[:, 0], v[:, 1], c='m')
            for ii, vv in enumerate(v):
                plt.text(vv[0] - .1 + np.random.uniform(0, 0.03), vv[1] + .1, c='m', s=str(ii))
            plt.text(v[-1, 0], v[-1, 1], s="actual reprop", c='m')
            plt.autoscale()
            plt.title('reprop' + str(self.time_step))
            # plt.close('all')
            plt.show(block=False)
            plt.pause(0.0001)

            if conv is False:
                raise ValueError()

        reachset_next.poly_reach.remove_duplicates_start_end(1e-6)
        if reachset_next.is_empty or force_plot:
            return False
        else:
            return True

    # def backpropagate_exakt(self, recursive: bool = True, reachset_pred: "ReachIntCC" = None, plt_debug=False, tt=0, force_plot=False, orig_set=None) -> bool:

    def backpropagate(self, reachset_pred: "ReachIntCC" = None, plt_debug=False, tt=0, force_plot=False, orig_set=None,
                      y_crop=True,
                      overapproximative=False) -> bool:
        """
        Back-propagate intersections of current interval to its predecessor(s).
        :param copy:
        :return:
        """
        assert reachset_pred.time_step == self.time_step - 1, f"{reachset_pred.time_step}"

        if reachset_pred.is_singular:
            return True

        # conv = True
        # cpp = reachset_pred.poly_reach.copy()
        # reach_pred_copy = ReachIntCC.copy(reachset_pred)

        if overapproximative:
            if y_crop:
                reachset_pred.max_y = self.max_y - self.conf.a_min * self.conf.dt
                reachset_pred.min_y = self.min_y - self.conf.a_max * self.conf.dt

            reachset_pred.poly_reach.intersect_halfspace(-1, -self.conf.dt,
                                                         -(self.min_x - self.conf.a_max * self.conf.dt_2))
            if not is_convex(reachset_pred.poly_reach):
                force_plot = True
                conv = False
                print("not OOOOOO")

            reachset_pred.poly_reach.intersect_halfspace(1, self.conf.dt,
                                                         self.max_x - self.conf.a_min * self.conf.dt_2)
            if not is_convex(reachset_pred.poly_reach):
                force_plot = True
                conv = False
                # if not is_convex(cpp):
                #     print("not 1111")
        else:
            CPP = True
            # if CPP:
            #     reachset_pred_CPP = ReachIntCC.copy(reachset_pred)
            #     reachset_pred_ORIG = ReachIntCC.copy(reachset_pred)
            # inverse_prop = ReachIntCC.propagate_inverse(self)
            # inverse_prop_COPY = ReachIntCC.copy(inverse_prop)
            # p_bprop = shapely.geometry.Polygon(shell=inverse_prop.poly_reach.get_vertices())
            # p_pred = shapely.geometry.Polygon(shell=reachset_pred.poly_reach.get_vertices())
            #
            # # if not p_prop.is_valid or not p_next.is_valid:
            # #     raise ValueError("INVALID SHAPELY!")
            # # print('NExt')
            # try:
            #     intersection = p_bprop.intersection(p_pred)
            # except shapely.errors.TopologicalError:
            #     force_plot = True
            #
            # if not force_plot:
            #     if isinstance(intersection, shapely.geometry.GeometryCollection):
            #         intersection = [ss for ss in intersection if type(ss) == shapely.geometry.Polygon]
            #         if len(intersection) not in [1]:
            #             print(len(intersection))
            #             raise NotImplementedError
            #         v = np.array(list(zip(*intersection[0].exterior.coords.xy)))
            #     elif isinstance(intersection, shapely.geometry.Polygon):
            #         try:
            #             v = np.array(list(zip(*intersection.exterior.coords.xy)))
            #         except:
            #             print(intersection.exterior.coords)
            #             raise FeasibilityError("Empty intersection :(")
            #     else:
            #         print(type(intersection))
            #         print(intersection)
            #         raise NotImplementedError
            #
            #     # reachset_pred = ReachIntCC.copy(reachset_pred)
            #     reachset_pred.poly_reach = Polyhedron2VRep(v)
            #     reachset_pred.poly_reach.convex_hull()
            #     reachset_pred.poly_reach.remove_duplicates_start_end(1e-6)
            if CPP is True:
                inverse_prop = self.propagate_inverse_polyh()
                inverse_prop.convex_hull()
                reachset_pred.poly_reach.remove_duplicates_start_end(1e-6)
                inverse_prop.remove_duplicates_start_end(1e-6)
                status = reachset_pred.poly_reach.intersect_polyhedron(inverse_prop)
                if status == 1:
                    return True
                # elif status==-1:
                #     plt.figure()
                #     draw_polyh(reachset_pred_CPP, dx=.2, c="b")
                #     draw_polyh(inverse_prop, dx=0.1, c="r")
                #     plt.show(block=True)
                #     print("Noncovered",status)
                #     raise RuntimeError

                # reachset_pred_CPP.poly_reach.convex_hull()
                # reachset_pred_CPP.poly_reach.remove_duplicates_start_end(1e-6)
                # try:
                    # p1 = shapely.geometry.Polygon(shell=reachset_pred_CPP.poly_reach.get_vertices())
                    # p2 = shapely.geometry.Polygon(shell=reachset_pred.poly_reach.get_vertices())
                    # if abs(p1.area - p2.area) > 1e-2:
                    #     print(p1.area, p2.area)
                    #     plt.figure()
                    #     draw_polyh(reachset_pred_CPP, dx=1.75, c="b")
                    #     draw_polyh(reachset_pred, dx=0.5, c="r")
                    #     draw_polyh(inverse_prop_COPY, dx=-.75, c="g")
                    #     draw_polyh(reachset_pred_ORIG, dx=-.75, c="y")
                    #     plt.title(str(reachset_pred_CPP.poly_reach.n_vertices()) + ", " + str(
                    #         reachset_pred.poly_reach.n_vertices()))
                    #     plt.show(block=True)
                    # reachset_pred.poly_reach = reachset_pred_CPP.poly_reach
                # except ValueError:
                #     raise ValueError

                # reachset_pred.poly_reach = reachset_pred_CPP.poly_reach

        if False:  # conv is False or reachset_pred.is_empty is True or force_plot is True:# or plt_debug is True:
            plt.figure()
            # draw_object(cpp)
            # plt.plot([self.min_x + self.conf.a_max * self.conf.dt_2, self.max_x + self.conf.a_min * self.conf.dt_2], [cpp.min_y(), cpp.max_y()])
            draw_plane(a1=-1, a2=-self.conf.dt, b=-(self.min_x - self.conf.a_max * self.conf.dt_2), plot_box=cpp, c="r")
            draw_plane(a1=1, a2=self.conf.dt, b=self.max_x - self.conf.a_min * self.conf.dt_2, plot_box=cpp, c="g")

            plt.axhline(y=self.max_y - self.conf.a_min * self.conf.dt, color="black", linestyle="--")
            plt.axhline(y=self.min_y - self.conf.a_max * self.conf.dt, color="black", linestyle="--")
            # pre prop
            v = cpp.get_vertices()
            plt.scatter(v[:, 0], v[:, 1], c='k')
            plt.fill(v[:, 0], v[:, 1], c='k', lw=1, ls="--", fill=False)
            for iv, v in enumerate(v):
                plt.text(v[0], v[1] + 1, str(iv), c='k')

            if v.size > 0:
                plt.text(v[0], v[1] + 3, "prev pre-backprop", c="k")

            # post prop
            v_all = reachset_pred.poly_reach.get_vertices()
            plt.fill(v_all[:, 0], v_all[:, 1], c='b', lw=3, fill=False)
            v = None
            for iv, v in enumerate(v_all):
                plt.scatter(v[0], v[1], c='b')
                plt.text(v[0], v[1] - 1, str(iv), c='b')

            if v is not None:
                plt.text(v_all[0][0], v_all[0][1] + 4, "prev post-backprop", c="b")

            # re prop
            prop_prev = ReachIntCC.propagate(reachset_pred)
            v = prop_prev.poly_reach.get_vertices()
            plt.fill(v[:, 0], v[:, 1], c='y', fill=False, lw=2, ls="--")
            for iv, v_ in enumerate(v):
                plt.text(v_[0], v_[1], str(iv), c='y')

            if v.size > 0:
                plt.text(v_[0], v_[1] - 2, "prev re-prop", c="y")

            # # without U set
            # prop_prev_noU = reach_pred_copy.poly_reach.copy()
            # prop_prev_noU.linear_map(self.conf.dynamic_lon_A[0, 0], self.conf.dynamic_lon_A[0, 1],
            #                          self.conf.dynamic_lon_A[1, 0], self.conf.dynamic_lon_A[1, 1])
            # v = prop_prev_noU.get_vertices()
            # plt.fill(v[:, 0], v[:, 1], c=[0.5, 0.5, 0.5], fill=False)
            # # plt.text(v[0], v[1], str(iv))
            # # plot U set
            # v = reach_pred_copy.poly_reach_u.get_vertices()
            # plt.fill(v[:, 0] + prop_prev_noU.max_x(), v[:, 1] +  prop_prev_noU.max_y(), c=[0.1, 0.5, 0.8], fill=False)

            # if orig_set is not None:
            #     v = orig_set.get_vertices()
            #     plt.fill(v[:, 0], v[:, 1], c=[0.5,0.5,0.5], fill=False)

            if self.is_singular:
                plt.scatter(self.min_x, self.min_y, c='r')
                plt.text(self.min_x, self.min_y, "current", c='r')
            # elif self.int_x.length < 0.5:
            #     v = self.poly_reach.get_vertices()
            #     plt.scatter(v[:,0], v[:,1], c='r')
            else:
                v = self.poly_reach.get_vertices()
                plt.fill(v[:, 0], v[:, 1], c='r', ls="--", fill=False)
                plt.text(self.min_x, self.min_y - 1, "current", c='r')

            # # prev re-prop
            # # try:
            # reach_pred_copy.propagate_repeat(prop_prev)
            # v = prop_prev.poly_reach.get_vertices()
            # plt.fill(v[:, 0], v[:, 1], c='m', fill=False)
            # # except:
            # #     rr=0

            # reprop
            reachset_pred_copy = ReachIntCC.copy(reachset_pred)
            reachset_pred_copy.poly_reach = cpp
            prop = ReachIntCC.propagate(reachset_pred_copy)
            v = prop.poly_reach.get_vertices()
            plt.fill(v[:, 0], v[:, 1], c='b', ls="--", fill=False)
            plt.scatter(v[:, 0], v[:, 1], c='b')
            plt.text(v[-1, 0], v[-1, 1], s="prev-pre-backp propgated")

            plt.autoscale()
            plt.title(tt)
            if reachset_pred.is_empty:
                plt.title(str(tt) + ' EMPTY!!!')
            plt.show(block=True)
            if conv is False:
                raise ValueError("Backprop nonconv!")


        # p_next = shapely.geometry.Polygon(shell=reachset_pred.poly_reach.get_vertices())
        # if not p_next.is_valid:
        #     raise ValueError("INVALID SHAPELY!")
        return not reachset_pred.is_empty

    def less_equal(self, other: "ReachIntCC", dist: float = 0.0, axis=0):
        """
        :returns whether interval is at least dist behind other interval
        """
        if self.is_empty or other.is_empty:
            raise ValueError(f'Empty set {"other" if other.is_empty else "self"}!')
        if axis == 0:
            return self.min_x <= other.max_x - dist
        if axis == 1:
            return self.min_y <= other.max_y - dist

    def clip_less_equal(self, other: "ReachIntCC", dist: Union[float, Interval] = 0.0, axis=0):
        """
        Clips intervals where "le" can not be fulfilled (inconsistent states).
        :param other: other Interval
        :param dist:
        :param axis: axis on which the constraint should be applied
        :return: None
        """
        # if self.is_empty or other.is_empty:
        #     logging.getLogger("scenario_generation.scenario_sampling").warning(f'infeasible {dist}')
        # print("In dx=", dist, "axis=",axis)

        # if "Origin" not in (self.__class__.__name__, other.__class__.__name__):
        #     plt.figure()
        #     draw_polyh(self, c="g", lw=2.5, ls="--")
        #     draw_polyh(other, c="r", lw=2.5, ls="--")
        #     plt.show(block=True)
        # out = True
        if axis==0:
            # if other == ORIGIN:
            #     self.max_x(-dist)
            # elif self == ORIGIN:
            #     other.max_x(dist)
            # else:
            out = self.poly_reach.ensure_leq_x(other.poly_reach, dist)[0]
        elif axis==1:
            # if other == ORIGIN:
            #     self.max_y(-dist)
            # elif self == ORIGIN:
            #     other.max_y(dist)
            # else:
            out = self.poly_reach.ensure_leq_y(other.poly_reach, dist)[0]
        else:
            raise ValueError(f"axis = {axis}")
        # if "Origin" not in (self.__class__.__name__, other.__class__.__name__):
        #     draw_polyh(self, c="g")
        #     draw_polyh(other, c="r")
        #     plt.show()
        # plt.close('all')
        # print("out")
        return out
        if type(dist) == Interval:
            dist_min = dist.start
            if dist.end < np.inf:
                dist_max = dist.end
            else:
                dist_max = None
        else:
            dist_min = None
            dist_max = dist

        a_singular = self.is_singular
        b_singular = other.is_singular

        # pp = pycrreach.Polyhedron2VRep()
        # pp.add_point(10.0,12.2)
        # pp.intersect_halfspace(1.,0, 10.0)
        # raise ValueError(str(pp.get_vertices()))
        # v1 = self.poly_reach.get_vertices()
        # v2 = self.poly_reach.get_vertices()
        # adjust self
        def _axis_0():
            a_min_x, a_max_x = self.min_max_x
            b_min_x, b_max_x = other.min_max_x
            if dist_min is not None:
                if not a_singular:
                    self.set_max_x(b_max_x - dist_min, a_max_x)

                if not b_singular:
                    other.set_min_x(a_min_x + dist_min, b_min_x)

            if dist_max is not None:
                if not a_singular:
                    self.set_min_x(b_min_x - dist_max, a_min_x)
                if not b_singular:
                    other.set_max_x(a_max_x + dist_max, b_max_x)

        def _axix_1():
            a_min_y, a_max_y = self.min_max_y
            b_min_y, b_max_y = other.min_max_y
            if dist_min is not None:
                if not a_singular:
                    self.set_max_y(b_max_y - dist_min, a_max_y)

                if not b_singular:
                    other.set_min_y(a_min_y + dist_min, b_min_y)

            if dist_max is not None:
                if not a_singular:
                    self.set_min_y(b_min_y - dist_max, a_min_y)
                if not b_singular:
                    other.set_max_y(a_max_y + dist_max, b_max_y)

        if axis == 0:
            _axis_0()
        elif axis == 1:
            _axix_1()
        else:
            raise ValueError(f'axis must be 0 or 1, but is {axis}')

        if self.is_empty or other.is_empty:
            logging.getLogger("scenario_generation.scenario_sampling").warning(f'infeasible {other.time_step}')
            # raise ValueError(str(v1) + str(v2))
            return False
        else:
            return True

    def draw(self, c='k', dx=0.0, dy=0.0):
        v = self.poly_reach.get_vertices()
        if abs(dy)>=0.0 or abs(dx)>=0.0:
            plt.fill(v[:, 0]+dx, v[:, 1]+dy, fill=False, c=c)
        else:
            plt.fill(v[:, 0], v[:, 1], fill=False, c=c)

    def set_point_with_tol(self, x, y, dx=None, dy=None):
        """
        Set reachset to point with tolerance box.
        :param x:
        :param y:
        :param dx:
        :param dy:
        :return:
        """
        dx = dx if dx is not None else self.conf.point_interval_x
        dy = dy if dy is not None else self.conf.point_interval_y
        self.poly_reach = Polyhedron2VRep([[x + dx, y + dy],
                                           [x + dx, y - dy],
                                           [x + dx, y - dy],
                                           [x - dx, y - dy]])

    def set_pos_with_tol(self, x, dx=None):
        dx = dx if dx is not None else self.conf.point_interval_x
        self.poly_reach.intersect_halfspace(1., 0., x + dx)
        self.poly_reach.intersect_halfspace(-1., 0., -(x - dx))

    @property
    def shapely_polygon(self):
        return Polygon(self.poly_reach.get_vertices())

    @property
    def poly_area(self):
        return self.shapely_polygon.area


def draw_plane(a1, a2, b, plot_box: Union[ReachIntCC, pycrreach.Polyhedron2VRep, list], c='k'):
    if type(plot_box) == pycrreach.Polyhedron2VRep:
        plot_box = [plot_box.min_x(), plot_box.max_x(), plot_box.min_y(), plot_box.max_y()]
    elif type(plot_box) == ReachIntCC:
        plot_box = [plot_box.min_x, plot_box.max_x, plot_box.min_y, plot_box.max_y]

    l = np.linalg.norm([a1, a2])
    a1 /= l
    a2 /= l
    b /= l

    def fy(x):
        return (b - a1 * x) / a2

    def fx(y):
        return (b - a2 * y) / a1

    if abs(a1) > abs(a2):
        plt.axline([plot_box[0], fy(plot_box[0])], [plot_box[1], fy(plot_box[1])], c=c, ls="--")
    else:
        plt.axline([fx(plot_box[2]), plot_box[2]], [fx(plot_box[3]), plot_box[3]], c=c, ls="--")


def draw_polyh(poly, dx=0, dy=0, c="k", ls="-", lw=1.0, draw_vertices=True):
    if type(poly) == ReachIntCC:
        poly = poly.poly_reach
    v = poly.get_vertices()
    plt.fill(v[:, 0], v[:, 1], c=c, ls=ls, lw=lw, fill=False)
    if draw_vertices is True:
        plt.scatter(v[:, 0], v[:, 1], c=c)
        for i, v_ in enumerate(v):
            plt.text(v_[0] + dx, v_[1] + dy, str(i), c=c)


def is_convex(poly: Polyhedron2VRep) -> bool:
    return True
    v = poly.get_vertices()
    sign_old = None
    val_last = 100
    for x0, x1, x2 in zip(v[:-2], v[1:-1], v[2:]):
        dx1 = x1[0] - x0[0]
        dy1 = x1[1] - x0[1]
        dx2 = x2[0] - x1[0]
        dy2 = x2[1] - x1[1]
        sign_new = np.sign(dx1 * dy2 - dy1 * dx2)
        val = dx1 * dy2 - dy1 * dx2
        # print(val)
        if sign_old is None:
            sign_old = sign_new

        if abs(val) > 1e-10 and abs(val_last) > 1e-10 and 0 not in (sign_new, sign_old) and sign_new != sign_old:
            # print(sign_new, sign_old)
            plt.figure()
            plt.fill(v[:, 0], v[:, 1], fill=False)
            plt.scatter(x0[0], x0[1])
            plt.scatter(x1[0], x1[1])
            plt.scatter(x2[0], x2[1])
            plt.show(block=False)
            # raise ValueError()
            return False
        else:
            sign_old = sign_new
            val_last = val

    return True
