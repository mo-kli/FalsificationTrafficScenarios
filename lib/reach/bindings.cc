#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include "reach_u.h"
#include "bounds.h"

namespace py = pybind11;
using Polygon = reach::Polyhedron2VRep<double>;

PYBIND11_MODULE(tiv_reach, m) {
  m.def("actor_bounds", &actor_bounds);
  m.def("propagate_intersect", [](const Polygon &source, Polygon &input,
                                  Polygon &target, double dt, bool backward) {
    Polygon state(source);
    if (!backward) state.linearReach(dt);
    auto propagated = state.minkowskiSum(input);
    if (backward) propagated->linearReach(-dt);
    propagated->convexHull();
    target.removeDuplicateStartEnd(1e-6);
    if (backward) propagated->removeDuplicateStartEnd(1e-6);
    return target.intersectPolyhedron(*propagated);
  });
  py::class_ <reach::Polyhedron2VRep<double>, std::shared_ptr<reach::Polyhedron2VRep<double>>> (m, "Polyhedron2VRep")
      .def(py::init<>())
      .def(py::init<const std::vector<std::vector<double>>>())
      .def("add_polyhedron", &reach::Polyhedron2VRep<double>::addPolyhedron)
      .def("add_point", [](reach::Polyhedron2VRep<double> &poly, double x, double y) {
        poly.addPoint(x, y);
      })
      .def("get_vertices", [](reach::Polyhedron2VRep<double> &poly) {
        auto vert = poly.getVertices();
        py::array_t<double> ret;
        int n_vertices = vert.size();
        ret.resize({n_vertices, 2});
        double *ret_buf = (double *) ret.request().ptr;
        for (int i = 0; i < n_vertices; i++) {
          ret_buf[2 * i] = vert[i].x;
          ret_buf[2 * i + 1] = vert[i].y;
        }
        return ret;
      })
      .def("n_vertices", [](reach::Polyhedron2VRep<double> &poly) {
        return poly.getRawVertices().size();
      })
      .def("is_point", [](reach::Polyhedron2VRep<double> &poly) {
        const std::size_t nv = poly.getRawVertices().size();
        return nv == 1 || ( 0 < nv <= 6 && (poly.maxY() - poly.minY()) < 1e-3 && (poly.maxX() - poly.minX()) < 1e-3);
      })
      .def("is_empty", [](reach::Polyhedron2VRep<double> &poly) {
        return poly.empty();
      })
      .def("copy", [](reach::Polyhedron2VRep<double> &poly) {
        return new reach::Polyhedron2VRep<double>(poly);
      })
      .def("convex_hull", &reach::Polyhedron2VRep<double>::convexHull)
      .def("simplify", &reach::Polyhedron2VRep<double>::simplifyVertices)
      .def("remove_duplicates_start_end", &reach::Polyhedron2VRep<double>::removeDuplicateStartEnd)
      .def("remove_duplicates_all", [](reach::Polyhedron2VRep<double> &poly, const double &tolerance){
        poly.removeDuplicateVec2(tolerance);
      })
      .def("linear_map", &reach::Polyhedron2VRep<double>::linearMap)
      .def("linear_reach", &reach::Polyhedron2VRep<double>::linearReach)
      .def("minkowski_sum", &reach::Polyhedron2VRep<double>::minkowskiSum)
      .def("min_x", &reach::Polyhedron2VRep<double>::minX)
      .def("max_x", &reach::Polyhedron2VRep<double>::maxX)
      .def("min_y", &reach::Polyhedron2VRep<double>::minY)
      .def("max_y", &reach::Polyhedron2VRep<double>::maxY)
      .def("minmax_x", &reach::Polyhedron2VRep<double>::minMaxX)
      .def("minmax_y", &reach::Polyhedron2VRep<double>::minMaxY)
      .def("set_min_x", [](reach::Polyhedron2VRep<double> &poly, const double &min_x){
        return poly.set_minX(min_x);
      })
      .def("set_max_x", [](reach::Polyhedron2VRep<double> &poly, const double &max_x){
        return poly.set_maxX(max_x);
      })
      .def("set_min_y", [](reach::Polyhedron2VRep<double> &poly, const double &min_y){
        return poly.set_minY(min_y);
      })
      .def("set_max_y", [](reach::Polyhedron2VRep<double> &poly, const double &max_y){
        return poly.set_maxY(max_y);
      })
      .def("intersect_halfspace", &reach::Polyhedron2VRep<double>::intersectHalfspace)
      .def("sort_vertices_bottom_left_first", &reach::Polyhedron2VRep<double>::sortVerticesBottomLeftFirst)
      .def("get_y_bounds_at_x", [] (reach::Polyhedron2VRep<double> &poly, double x){
        bool valid_input;
        reach::Polyhedron2VRep<double>::Vec2 bounds = poly.getVelocityBoundsAtX(x, valid_input);
        if (!valid_input) { return py::make_tuple(py::none(), py::none());
        }
        return py::make_tuple(bounds.x, bounds.y);
      })
      .def("get_bounds_for_a", [] (reach::Polyhedron2VRep<double> &poly, double x0, double v0,
            double a_min, double a_max, double dt, bool &backwards){
        // int valid_input;
        // std::vector<double> bounds;
        // std::vector<double> singular_state;
        auto [bounds, singular_state, valid_input] = poly.getAccelerationLimits(x0, v0, a_min, a_max, dt, backwards);
        if (valid_input==-2) {
            return py::make_tuple(py::none(), py::none(), py::none(), py::none());
        }
        else if (valid_input == -1)
        {
          return py::make_tuple(bounds[0], bounds[1], singular_state[0], singular_state[1]);
        } else {
            return py::make_tuple(bounds[0], bounds[1], py::none(), py::none());
        }
      })
      .def("intersect_polyhedron", [] (reach::Polyhedron2VRep<double> &poly_self, reach::Polyhedron2VRep<double> &poly_other){
        return poly_self.intersectPolyhedron(poly_other);
      })
      .def("ensure_leq_x", [] (reach::Polyhedron2VRep<double> &poly_self, reach::Polyhedron2VRep<double> &poly_other, const double dx){
        return poly_self.leqX(poly_other, dx);
      })
      .def("ensure_leq_y", [] (reach::Polyhedron2VRep<double> &poly_self, reach::Polyhedron2VRep<double> &poly_other, const double dx){
        return poly_self.leqY(poly_other, dx);
      })
      .def("filter_inconsistent_states", [] (reach::Polyhedron2VRep<double> &poly_self, reach::Polyhedron2VRep<double> &poly_other,
                                             const int x_leq, const int y_leq, const double dx, const double dy){
        return poly_self.filterInconsistentStates(poly_other, x_leq, y_leq, dx, dy);
      })
//      .def("reprogate_polygon",[] (reach::Polyhedron2VRep<double> &poly, reach::Polyhedron2VRep<double> &nextPolyH, double a11, double a12, double a_min, double a_max){
//        poly.repropagatePolyhedron(nextPolyH, a11, a12, a_min, a_max);
//      })
      // .def("remove_duplicate_points", &reach::Polyhedron2VRep<double>::removeDuplicateVec2())
      .def("__str__", [](reach::Polyhedron2VRep<double> &poly) {
        auto vert = poly.getVertices();
        std::string str;
        for (auto &v : vert) {
          str = str + std::to_string(v.x) + "," + std::to_string(v.y) + "\n";
        }
        return str;
      })
      .def(py::pickle(
          [](reach::Polyhedron2VRep<double> &poly) { // __getstate__
            /* Return a tuple that fully encodes the state of the object */
            std::vector<reach::Polyhedron2VRep<double>::Vec2> vertices = poly.getVertices();
            py::list x;
            py::list y;
            for (const auto &point : vertices) {
              x.append(point.x);
              y.append(point.y);
            }

            return py::make_tuple(x, y);
          },
          [](py::tuple t) { // __setstate__
            if (t.size() != 2)
              throw std::runtime_error("Invalid state!");

            /* Create a new C++ instance */
            reach::Polyhedron2VRep<double> poly;

            py::list x = t[0];
            py::list y = t[1];
            for (int i = 0; i < x.size(); i++) {
              poly.addPoint(x[i].cast<double>(), y[i].cast<double>());
            }
            return poly;
          }
      ));
  m.def("create_reach_u", [](double T, double a_max) {
    auto ret = reach::createReachU(T, a_max);
    return ret;
  });
  m.def("create_reach_u", [](double T, double a_min, double a_max) {
    auto ret = reach::createReachU(T, a_min, a_max);
    return ret;
  });
}
