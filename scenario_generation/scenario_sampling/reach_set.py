import time
import warnings
from typing import Union
import numpy as np
import matplotlib.pyplot as plt

import tiv_reach as pycrreach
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
        if min_x > self.min_x:
            self.poly_reach.intersect_halfspace(-1., 0., -min_x)

    def set_min_x(self, min_x: float, self_min_x: float):
        if min_x > self_min_x:
            self.poly_reach.intersect_halfspace(-1., 0., -min_x)

    @property
    def max_x(self):
        return self.poly_reach.max_x()

    @max_x.setter
    def max_x(self, max_x: float):
        if max_x < self.max_x:
            self.poly_reach.intersect_halfspace(1., 0., max_x)

    def set_max_x(self, max_x: float, self_max_x: float):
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
        if min_y > self.min_y:
            self.poly_reach.intersect_halfspace(0., -1., -min_y)

    def set_min_y(self, min_y: float, self_min_y: float):
        if min_y > self_min_y:
            self.poly_reach.intersect_halfspace(0., -1., -min_y)

    @property
    def max_y(self):
        return self.poly_reach.max_y()

    @max_y.setter
    def max_y(self, max_y: float):
        if max_y < self.max_y:
            self.poly_reach.intersect_halfspace(0., 1., max_y)

    def set_max_y(self, max_y: float, self_max_y: float):
        if max_y < self_max_y:
            self.poly_reach.intersect_halfspace(0., 1., max_y)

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
        lb, ub = self.poly_reach.get_y_bounds_at_x(position)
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

            single_state = np.array([state_x, state_v]) if state_x is not None else None

            if None not in (a_min, a_max):
                if 0 < a_min - a_max < 0.5:
                    a_min = min(a_min, a_max)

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

        if plot and self.conf.plot_debug is True:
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
                x0_, v0_ = f.integrate_backward(x0, v0, a_min2)
                x1, v1 = f.integrate_backward(x0, v0, a_max2)
            else:
                x0_, v0_ = f.integrate_forward(x0, v0, a_min2)
                x1, v1 = f.integrate_forward(x0, v0, a_max2)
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
                    x0_, v0_ = f.integrate_backward(x0, v0, a_min)
                    x1, v1 = f.integrate_backward(x0, v0, a_max)
                else:
                    x0_, v0_ = f.integrate_forward(x0, v0, a_min)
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
        return self.poly_reach.is_point()

    @classmethod
    def propagate(cls, reach_int: "ReachIntCC") -> "ReachIntCC":
        poly_prop = reach_int.poly_reach.copy()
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
        poly_prop.linear_reach(-self.conf.dt)
        return poly_prop

    def propagate_repeat(self, reachset_next: "ReachIntCC", box_prop=False, tt=-1, force_plot=False,
                         overapproximative=False) -> bool:
        if reachset_next.is_empty:
            return False
        elif reachset_next.is_singular:
            return True

        if self.conf.plot_debug:
            cpp = reachset_next.poly_reach.copy()

        if overapproximative is True:
            def _prop(dt, dt2, min_x, max_x, min_y, max_y, a_min, a_max):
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

            reachset_next.max_y = self.max_y + self.conf.a_max * self.conf.dt
            reachset_next.min_y = self.min_y + self.conf.a_min * self.conf.dt
        else:
            pycrreach.propagate_intersect(
                self.poly_reach, self.poly_reach_u, reachset_next.poly_reach,
                self.conf.dt, False)

        conv = True
        if not is_convex(reachset_next.poly_reach):
            force_plot = True
            conv = False
        if not is_convex(reachset_next.poly_reach):
            force_plot = True
            conv = False

        if self.conf.plot_debug is True and (reachset_next.is_empty or force_plot is True):
            f = plt.figure()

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
            plt.show(block=False)
            plt.pause(0.0001)

            if conv is False:
                raise ValueError()

        reachset_next.poly_reach.remove_duplicates_start_end(1e-6)
        if reachset_next.is_empty or force_plot:
            return False
        else:
            return True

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
        else:
            status = pycrreach.propagate_intersect(
                self.poly_reach, self.poly_reach_u_inv, reachset_pred.poly_reach,
                self.conf.dt, True)
            if status == 1:
                return True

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

        if axis==0:
            out = self.poly_reach.ensure_leq_x(other.poly_reach, dist)[0]
        elif axis==1:
            out = self.poly_reach.ensure_leq_y(other.poly_reach, dist)[0]
        else:
            raise ValueError(f"axis = {axis}")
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
        if sign_old is None:
            sign_old = sign_new

        if abs(val) > 1e-10 and abs(val_last) > 1e-10 and 0 not in (sign_new, sign_old) and sign_new != sign_old:
            plt.figure()
            plt.fill(v[:, 0], v[:, 1], fill=False)
            plt.scatter(x0[0], x0[1])
            plt.scatter(x1[0], x1[1])
            plt.scatter(x2[0], x2[1])
            plt.show(block=False)
            return False
        else:
            sign_old = sign_new
            val_last = val

    return True
