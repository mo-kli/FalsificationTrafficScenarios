// Time-based Frenet to Cartesian kinematics, following the original
// CommonRoad reactive planner's check_kinematics (Werling, Appendix A).
#include <cmath>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

namespace py = pybind11;
using Array = py::array_t<double, py::array::c_style | py::array::forcecast>;

static py::object evaluate(Array s, Array velocity, Array acceleration,
                           Array d, Array lateral_v, Array lateral_a,
                           Array pos, Array heading, Array curvature, Array derivative,
                           int count, double dt, double max_a, double max_k,
                           double max_k_dot, double max_turn) {
    const auto n = s.size();
    const auto m = pos.size();
    if (count < 1 || count > n || m < 2 || !(dt > 0))
        throw py::value_error("Invalid sample count, reference path or time step");
    for (auto arr : {s, velocity, acceleration, d, lateral_v, lateral_a})
        if (arr.ndim() != 1 || arr.size() != n)
            throw py::value_error("Inconsistent trajectory arrays");
    for (auto arr : {pos, heading, curvature, derivative})
        if (arr.ndim() != 1 || arr.size() != m)
            throw py::value_error("Inconsistent reference arrays");

    const auto *v = velocity.data(), *a = acceleration.data();
    for (int i = 0; i < count; ++i)
        if (std::abs(a[i]) > max_a || v[i] < -0.1) return py::none();

    Array out({py::ssize_t(4), n});
    auto *theta = out.mutable_data(), *speed = theta + n;
    auto *acc = speed + n, *k = acc + n;
    std::fill(theta, theta + out.size(), 0.);
    constexpr double pi = 3.14159265358979323846;
    for (int i = 0; i < count; ++i) {
        const double x = s.data()[i], y = d.data()[i], dy = lateral_v.data()[i];
        const double dp = v[i] > 0.001 ? dy / v[i] : 0.;
        const double dpp = v[i] > 0.001 ? (lateral_a.data()[i] - dp * a[i]) / (v[i] * v[i]) : 0.;
        // Match argmax(pos > x), including its index-zero fallback.
        py::ssize_t j = 0;
        while (j < m && !(pos.data()[j] > x)) ++j;
        if (j == m) j = 0;
        if (j + 1 == m) return py::none();
        const double span = pos.data()[j+1] - pos.data()[j];
        const double lambda = (pos.data()[j] - x) / span;
        double ref = (heading.data()[j+1] - heading.data()[j]) * (x - pos.data()[j]) / span + heading.data()[j];
        if (!std::isfinite(ref)) return py::none();
        if (std::abs(ref) > 4*pi) ref = std::fmod(ref, 2*pi);
        if (ref > 2*pi) ref -= 2*pi;
        if (ref < -2*pi) ref += 2*pi;
        const bool moving = v[i] > 0.005;
        const double angle = moving ? std::atan2(dy, v[i]) : 0.;
        theta[i] = angle + ref;
        if (theta[i] < -pi) theta[i] += 2*pi;
        else if (theta[i] > pi) theta[i] -= 2*pi;
        const double local = moving ? angle : theta[i];
        const double kr = (curvature.data()[j+1] - curvature.data()[j]) * lambda + curvature.data()[j];
        const double kd = (derivative.data()[j+1] - derivative.data()[j]) * lambda + derivative.data()[j];
        const double scale = 1 - kr * y;
        const double c = std::cos(local), t = std::tan(local), ratio = c / scale;
        k[i] = (dpp + kr * dp * t) * c * (ratio * ratio) + ratio * kr;
        speed[i] = v[i] * (scale / c);
        acc[i] = a[i] * scale / c + (v[i] * v[i] / c) *
                 (scale * t * (k[i] * scale / c - kr) - (kd * y + kr * dy));
        // The published planner uses a one-sided curvature bound.
        if (k[i] > max_k || std::abs(acc[i]) > max_a || speed[i] < -0.1 ||
            (i && (std::abs((k[i] - k[i-1]) / dt) > max_k_dot ||
                   std::abs((theta[i-1] - theta[i]) / dt) > max_turn)))
            return py::none();
    }
    return out;
}

PYBIND11_MODULE(_kinematics, module) {
    module.def("evaluate", &evaluate);
}
