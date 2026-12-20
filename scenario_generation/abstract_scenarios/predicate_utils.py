import math
import warnings

import numpy as np
from matplotlib import pyplot as plt
from tiv_reach import Polyhedron2VRep


def _reverse_safedist_behind(ds, v_lead, t_react_follow=0.1, a_min_follow=-5., a_min_lead=-5.):
    """Maximal velocity of following vehicle at distance ds to leading vehicle."""
    sqrt_sq = (abs(a_min_follow) * t_react_follow) ** 2 + a_min_follow/a_min_lead * v_lead**2 - ds * 2 * a_min_follow
    if sqrt_sq < 0:
        return np.inf
    else:
        vf_max = - abs(a_min_follow) * t_react_follow + np.sqrt(sqrt_sq)
        return vf_max


def _reverse_safedist_infront(ds, v_follow, t_react_follow=0.1, a_min_follow=-5., a_min_lead=-5.):
    """Minimal velocity of leading vehicle at distance ds to following vehicle."""
    v_sq = 2 * a_min_lead * (v_follow ** 2 / (2 * a_min_follow) - v_follow * t_react_follow + ds)
    if v_sq < 0:
        return 0.0
    else:
        return math.sqrt(v_sq)


def _ds_f_at_v_max_safe(s_ref, s_f_min, v_follow_max, v_lead, t_react_follow=0.1, a_min_follow=-5.0, a_min_lead=-5.0):
    """Compute longitudinal position at which the follower can have its max velocity."""
    ds = - v_follow_max**2/ (2 * a_min_follow) + t_react_follow * v_follow_max + v_lead**2 / (2 * a_min_lead)
    s_min = s_ref - ds
    if s_min < s_f_min:
        s_min = s_f_min
        # print(f"dsend: {s_ref - s_min}, vlead {v_lead}")
        max_v_s_min = _reverse_safedist_behind(s_ref - s_min, v_lead, t_react_follow=t_react_follow,
                                               a_min_follow=a_min_follow, a_min_lead=a_min_lead)
    else:
        max_v_s_min = v_follow_max

    return s_min, max_v_s_min


def _ds_l_at_v_min_safe(s_ref, s_l_max, v_lead_min, v_follow_min, t_react_follow=0.1, a_min_follow=-5.0, a_min_lead=-5.0):
    """Compute longitudinal position at which the leader can have its min velocity."""
    ds = v_lead_min ** 2 / (2 * a_min_lead) + t_react_follow * v_follow_min - v_follow_min ** 2 / (2 * a_min_follow)
    # ds = v_lead_min ** 2 / a_min_lead - v_follow_min ** 2 / a_min_follow +  t_react_follow * v_follow_min
    s_min = s_ref + ds
    if s_min > s_l_max:
        s_min = s_l_max
        # print(f"dsend: {s_ref - s_min}, vlead {v_follow_min}")
        max_v_s_min = _reverse_safedist_infront(s_min - s_ref, v_follow_min, t_react_follow=t_react_follow,
                                                a_min_follow=a_min_follow, a_min_lead=a_min_lead)
    else:
        max_v_s_min = v_lead_min

    return s_min, max_v_s_min


def get_safedist_halfspaces(p_behind: Polyhedron2VRep, p_lead: Polyhedron2VRep, t_react: float, a_min_f: float,
                            a_min_l:float, delta_cosy: float = 0.0):
    if abs(delta_cosy) < 0.01:
        delta_cosy = 0.0
    else:
        warnings.warn(f'delta_cosy = {delta_cosy} != 0 not tested for get_safedist_halfspaces', stacklevel=1)

    # return
    # constrain follower
    normal_f = None
    bf = None
    if p_behind.n_vertices() > 1:
        s_min, max_v_s_min = _ds_f_at_v_max_safe(s_ref=p_lead.max_x(), s_f_min=p_behind.min_x(),
                                                 v_follow_max=p_behind.max_y(), v_lead=p_lead.max_y(),
                                                 t_react_follow=t_react, a_min_follow=a_min_f, a_min_lead=a_min_l)
        # p1 = [s_min, max_v_s_min]
        v_max = _reverse_safedist_behind(p_lead.max_x() - p_behind.max_x(), p_lead.max_y(), t_react_follow=t_react,
                                         a_min_follow=a_min_f, a_min_lead=a_min_l)
        if v_max <= p_behind.max_y():
            # p2 = [p_behind.max_x(), v_max]
            normal_f = np.array([-v_max + max_v_s_min, p_behind.max_x()-s_min])  # [-dy, dx]
            bf = s_min * normal_f[0] + max_v_s_min * normal_f[1]    # plt.figure()
    # plt.fill(p_behind.get_vertices()[:,0], p_behind.get_vertices()[:,1], fill=False, c='r')
    # plt.fill(p_lead.get_vertices()[:,0], p_lead.get_vertices()[:,1], fill=False, c='b')
    # plt.plot([p1[0], p2[0]], [p1[1], p2[1]])
    # plt.scatter(p1[0], p1[1])
    # plt.scatter(p2[0], p2[1], c='r')
    # plt.plot([s_min, s_min + 0.1 * normal_f[0]], [max_v_s_min, max_v_s_min + 0.1 * normal_f[1]])
    # plt.show(block=True)
    # raise ValueError('WHY IS NORMAL IN WRONG DIRECTION??')

    # p_behind.intersect_halfspace(normal_f[0], normal_f[1], bf)
    # vf_min_s_min = _reverse_safedist_infront(p_lead.min_x() - p_behind.min_x(), p_behind.min_y(),
    #                                          t_react_follow=t_react, a_min_follow=a_min_f, a_min_lead=a_min_l)
    # # p3 = [p_lead.min_x(), vf_min_s_min]
    #
    #
    # s_max, min_v_s_max = _ds_l_at_v_min_safe(s_ref=p_behind.min_x(), s_l_max=p_lead.max_x(),
    #                                          v_lead_min=p_lead.min_y(), v_follow_min=p_behind.min_y(),
    #                                          t_react_follow=t_react, a_min_follow=a_min_f, a_min_lead=a_min_l)
    # p4 = [s_max, min_v_s_max]
    # normal_l = np.array([min_v_s_max - vf_min_s_min, -s_max + p_lead.min_x()])  # [-dy, dx]

    #plotting
    # plt.figure()
    # plt.fill(p_behind.get_vertices()[:,0], p_behind.get_vertices()[:,1], fill=False, c='r')
    # plt.fill(p_lead.get_vertices()[:,0], p_lead.get_vertices()[:,1], fill=False, c='b')
    # plt.plot([p1[0], p2[0]], [p1[1], p2[1]])
    # plt.scatter(p1[0], p1[1])
    # plt.scatter(p2[0], p2[1], c='r')
    # plt.plot([s_min, s_min + 0.1 * normal_f[0]], [max_v_s_min, max_v_s_min + 0.1 * normal_f[1]])
    # plt.show(block=True)
    # raise ValueError('WHY IS NORMAL IN WRONG DIRECTION??')

    # constrain leader
    normal_l = None
    bl = None
    if p_lead.n_vertices() > 1:
        vf_min_s_min = _reverse_safedist_infront(p_lead.min_x() - p_behind.min_x(), p_behind.min_y(),
                                                 t_react_follow=t_react, a_min_follow=a_min_f, a_min_lead=a_min_l)
        # p3 = [p_lead.min_x(), vf_min_s_min]

        s_max, min_v_s_max = _ds_l_at_v_min_safe(s_ref=p_behind.min_x(), s_l_max=p_lead.max_x(),
                                                 v_lead_min=p_lead.min_y(), v_follow_min=p_behind.min_y(),
                                                 t_react_follow=t_react, a_min_follow=a_min_f, a_min_lead=a_min_l)
        # p4 = [s_max, min_v_s_max]
        if vf_min_s_min > p_behind.min_y():
            normal_l = - np.array([min_v_s_max - vf_min_s_min, -s_max + p_lead.min_x()])  # [-dy, dx]
            bl = s_max * normal_l[0] + min_v_s_max * normal_l[1]

    # plt.plot([s_max, s_max + 0.5 * normal_l[0]], [min_v_s_max, min_v_s_max + 0.5 * normal_l[1]])
    # print('post')
    # print(p_behind.is_empty())
    # print(p_lead.is_empty())
    # print('empty')

    # constrain reachset polytopes
    p_behind_cop = p_behind.copy()
    p_lead_cop = p_lead.copy()
    if normal_f is not None:
        p_behind.intersect_halfspace(normal_f[0], normal_f[1], bf)
    if normal_l is not None:
        p_lead.intersect_halfspace(normal_l[0], normal_l[1], bl)

    """DEBUG PLOTTING"""
    if normal_l is not None:
        f = plt.figure()
        v_f_orig = p_behind_cop.get_vertices()
        v_f = p_behind.get_vertices()

        v_l_orig = p_lead.get_vertices()
        v_l = p_lead_cop.get_vertices()

        def y_by_x(x, n, b):
            return (b - n[0] * x) / n[1]

        xx_f = [p_behind_cop.min_x(), p_behind_cop.max_x()]
        plt.fill(v_f[:, 0], v_f[:, 1], fill=False, color='b')
        plt.fill(v_f_orig[:, 0], v_f_orig[:, 1], fill=False, color='b', ls='--')
        if normal_f is not None:
            plt.plot(xx_f, [y_by_x(xx_f[0], normal_f, bf), y_by_x(xx_f[1], normal_f, bf)], ls="--", c='k', lw=3.0)

        xx_l = [p_lead_cop.min_x(), p_lead_cop.max_x()]
        plt.fill(v_l[:, 0], v_l[:, 1], fill=False, color='r')
        plt.fill(v_l_orig[:, 0], v_l_orig[:, 1], fill=False, color='r', ls="--")
        if normal_l is not None:
            plt.plot(xx_l, [y_by_x(xx_l[0], normal_l, bl), y_by_x(xx_l[1], normal_l, bl)], ls="--", c='k', lw=3.0)
            plt.autoscale()
            plt.show(block=False)

    return [normal_f, normal_l], [bf, bl]