import itertools
import time
from typing import List, Dict, Union, Optional, Callable, Tuple

import cv2
import numpy as np
from commonroad.planning.planning_problem import PlanningProblemSet
from commonroad.scenario.obstacle import DynamicObstacle
from commonroad.scenario.scenario import Scenario
from commonroad.scenario.trajectory import Trajectory
from commonroad.visualization.mp_renderer import MPRenderer
from matplotlib import pyplot as plt


def vis_scenarios(scenarios: List[Scenario], t_f, trajs: Dict[int, Union[DynamicObstacle, Trajectory]],
                  initial_state=None,
                  scenario_colors=("red", "blue", "green"),
                  pp: List[PlanningProblemSet] = (),
                  loops=np.inf, dt_frame=50, frame_steps=1, t0=0,
                  plot_funcs: Tuple[List[Callable], ...] = (),
                  vehicle_colors: Dict[int, str] = None,
                  title: Optional[str] = None,
                  draw_params: Optional[Dict[str, Union[str, dict]]]=None,
                  draw_velocity=True):
    tmp_patches = []

    def draw_labels(cr_scenario: Scenario, t, ax, tmp_patches):
        for p in tmp_patches:
            p.set_visible(False)
        tmp_patches = []
        for obs in cr_scenario.dynamic_obstacles:
            state = obs.state_at_time(t)
            if state is not None and draw_velocity is True:
                tmp_patches.append(ax.text(state.position[0], state.position[1] + 5, f"v: {state.velocity:.1f}", zorder=1e4))
        return tmp_patches

    if len(plot_funcs) > 0:
        n_plots = len(plot_funcs) + 1
        fig, ax = plt.subplots(2, int(np.ceil(n_plots / 2)), figsize=[20, 10])
        try:
            ax = list(itertools.chain.from_iterable(ax))
        except TypeError:
            pass
    else:
        plt.figure(figsize=[20, 10])
        ax = [plt.gca()]
    title_full = "Press 'q' to exit simulation, 'w' to pause!"
    if title:
        title_full += "\n" + title
    plt.suptitle(title_full)
    plot_limits = plot_limits_from_scenario(scenarios)
    rnds = []
    draw_params_all = []
    for i, (s, color) in enumerate(zip(scenarios, scenario_colors[:len(scenarios)])):
        rnds.append(MPRenderer(ax=ax[0], plot_limits=plot_limits))
        draw_params_tmp = {"time_end": 20, "axis_visible": True,
                            "dynamic_obstacle": {"draw_icon": True,
                                                 "vehicle_shape": {"occupancy": {
                                                     "shape": {"polygon": {"facecolor": color,
                                                                           "edgecolor": "#171717"}}
                                                 }}}}
        if draw_params is not None:
            draw_params_tmp.update(draw_params)
        draw_params_all.append(draw_params_tmp)

    for rnd in rnds:
        rnd.ax.clear()
        rnd.render(show=False)

    stop = False
    j = 0
    while stop is False and j < loops:
        for t in range(t0, t_f, frame_steps):
            # plot scenarios
            t0_frame = time.time()
            for rnd in rnds:
                rnd.remove_dynamic()
                rnd.clear(keep_static_artists=False)

            if initial_state is not None:
                initial_state.draw(rnds[0])

            draw_params_tmp = {"time_begin": t, "time_end": t}
            if i in trajs:
                time_end = trajs[i].prediction.trajectory.final_state.time_step if type(trajs[i]) == DynamicObstacle \
                    else trajs[i].final_state.time_step
                draw_params_traj = {"trajectory": {"continuous": True}, "time_begin": t, "time_end": time_end}
                trajs[i].draw(rnds[0], draw_params=draw_params_traj)
            for i_sol, (cr_scenario, rnd) in enumerate(zip(scenarios, rnds)):
                draw_params_all[i_sol].update(draw_params_tmp)
                # update data
                if j == 0 and t == t0:
                    rnd.draw_list([cr_scenario.lanelet_network], draw_params=draw_params_all[i_sol])
                    # cr_scenario.lanelet_network.draw(rnd)
                    rnd.render_static()

                if vehicle_colors is None:
                    rnd.draw_list(cr_scenario.dynamic_obstacles, draw_params=draw_params_all[i_sol])
                else:
                    for veh_id, color_v in vehicle_colors.items():
                        draw_params_all[i_sol]["dynamic_obstacle"]["vehicle_shape"]["occupancy"]["shape"]["polygon"] \
                            ["facecolor"] = color_v
                        cr_scenario._dynamic_obstacles[veh_id].draw(rnd, draw_params=draw_params_all[i_sol])
                tmp_patches = draw_labels(cr_scenario, t, rnd.ax, tmp_patches)
                if i_sol < len(pp):
                    pp[i_sol].draw(rnd, draw_params=draw_params_all[i_sol])
                rnd.render_dynamic()
            # plot additional subfigures
            for funcs, _ax in zip(plot_funcs, ax[1:]):
                for func in funcs:
                    func(t, frame_steps, _ax)

            # redraw the canvas
            rnds[0].f.canvas.draw()

            # convert canvas to image
            img = np.fromstring(rnd.f.canvas.tostring_rgb(), dtype=np.uint8,
                                sep='')
            img = img.reshape(rnd.f.canvas.get_width_height()[::-1] + (3,))
            # img is rgb, convert to opencv's default bgr
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            # display image with opencv or any operation you like
            cv2.imshow("plot", img)
            time0 = (time.time() - t0_frame) * 100
            pressedKey = cv2.waitKey(max(int(dt_frame - time0), 1)) & 0xFF
            if pressedKey == ord('w'):
                title_full = "Press 'q' to exit simulation, any key to continue!"
                if title:
                    title_full += "\n" + title
                plt.suptitle(title_full)
                pressedKey = cv2.waitKey(0) & 0xFF

            if pressedKey == ord('q'):
                stop = True
                cv2.destroyAllWindows()
                break

        if stop is True:
            break
        j += 1
    cv2.destroyAllWindows()


def plot_limits_from_scenario(scenarios: List[Scenario]):
    def get_obstacle_positions(scenario):
        xs, ys = [], []

        for obstacle in scenario.obstacles:
            xs.append(obstacle.initial_state.position[0])
            ys.append(obstacle.initial_state.position[1])

        for dynamic_obstacle in scenario.dynamic_obstacles:
            xs += [
                state.position[0]
                for state in dynamic_obstacle.prediction.trajectory.state_list
            ]
            ys += [
                state.position[1]
                for state in dynamic_obstacle.prediction.trajectory.state_list
            ]

        return xs, ys

    def get_bounds(x_points, y_points, padding=10):
        min_x, max_x, min_y, max_y = (
            min(x_points),
            max(x_points),
            min(y_points),
            max(y_points),
        )
        return [min_x - padding, max_x + padding, min_y - padding, max_y + padding]

    all_p_x, all_p_y = [], []
    for s in scenarios:
        obst_p_x, obst_p_y = get_obstacle_positions(s)
        all_p_x += obst_p_x
        all_p_y += obst_p_y
    return get_bounds(all_p_x, all_p_y, padding=10)
