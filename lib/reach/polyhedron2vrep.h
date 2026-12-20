#ifndef POLYHEDRON2VREP_H_
#define POLYHEDRON2VREP_H_

#include <algorithm>
#include <cassert>
#include <iostream>
#include <vector>
#include <memory>
// #define BOOST_GEOMETRY_NO_ROBUSTNESS
#include <boost/geometry.hpp>
#include <boost/geometry/geometries/geometries.hpp>
#include <boost/geometry/geometries/point_xy.hpp>

namespace reach {

namespace bg = boost::geometry;

// template<typename T>
//  using Vec2Boost = typename  bg::model::point<T, 2, bg::cs::cartesian>;

//  template<typename T>
//  using BoostPolygon = typename bg::model::polygon<Vec2Boost<T>> ;

template<typename T>
using point_type = bg::model::d2::point_xy<T>;

template<typename T>
// ensure same format like Polyhedron2VRep: Clockwise=false, Closed=false
using poly_type = bg::model::polygon<point_type<T>,false,false>;

template<typename T>
class Polyhedron2VRep {
 public:
  // typedef bg::model::point<T, 2, bg::cs::cartesian> Vec2Boost;
  // typedef  bg::model::polygon<Vec2Boost<T>> BoostPolygon;
  struct Vec2 {
    T x;
    T y;
    Vec2 operator-(const Vec2 &op) const { return Vec2{x - op.x, y - op.y}; }
    Vec2 operator+(const Vec2 &op) const { return Vec2{x + op.x, y + op.y}; }
  };


  Polyhedron2VRep();
  Polyhedron2VRep(const Polyhedron2VRep<T> &other) = default;
  Polyhedron2VRep(const std::vector<std::vector<T>> &point_list);
  // construct from list of vertices sorted CCW
  Polyhedron2VRep(const std::vector<Vec2> &ccw_vertices);
  Polyhedron2VRep(const std::vector<const Polyhedron2VRep<T> *> &poly_list);
  void addPolyhedron(const Polyhedron2VRep<T> &poly);
  void addPoint(T x, T y);
  void addPoint(Vec2 v);
  void intersectHalfspace(T a1, T a2, T b); //a1*x+a2*y<=b
  std::pair<bool, std::tuple<T,T,T,T>> leqX(Polyhedron2VRep<T> &poly, const T dx);
  std::pair<bool, std::tuple<T,T,T,T>> leqY(Polyhedron2VRep<T> &poly, const T dy);
  // filter inconsistent states of other polyhedron and constraints x_leq and y_leq in {-1: this.x <= other.x,0: None, this.x >= other.x}.
  bool filterInconsistentStates(Polyhedron2VRep<T> &poly, const int x_leq, const int y_leq, const T& dx, const T& dy); //a1*x+a2*y<=b
  Vec2 getVelocityBoundsAtX(const T x, bool &valid_input) const;
  std::tuple<std::vector<T>, std::vector<T>, int>getAccelerationLimits(const T x0, const T v0, const T a_min, const T a_max, const T dt, const bool &backwards);
//  void repropagatePolyhedron(Polyhedron2VRep<T> &nextPolyH, T a11, T a12, T a_min, T a_max);
  void linearMap(T a11, T a12, T a21, T a22);
  void linearReach(T dt);
  std::shared_ptr<Polyhedron2VRep<T>> minkowskiSum(Polyhedron2VRep<T> &poly_b);
  T minX() const;
  T maxX() const;
  T minY() const;
  T maxY() const;
  std::pair<T,T> minMaxX() const;
  std::pair<T,T> minMaxY() const;
  bool set_maxX(const T &x_max, const T &current_max_x);
  bool set_maxY(const T &y_max, const T &current_max_y);
  bool set_maxX(const T &x_max);
  bool set_maxY(const T &y_max);
  bool set_minX(const T &x_min, const T &current_min_x);
  bool set_minY(const T &y_min, const T &current_min_y);
  bool set_minX(const T &x_min);
  bool set_minY(const T &y_min);
  std::vector<Vec2> const &getVertices();
  std::vector<Vec2> const &getRawVertices() const;
  bool empty() const;
  void convexHull();
  // downsample number of vertices using Douglas Peucker algorithm
  void simplifyVertices(const T &max_distance, const int &min_n_vertices_before, const int &min_n_vertices_after);
  void sortVerticesBottomLeftFirst();
  void removeDuplicateVec2();
  void removeDuplicateVec2(const T& tolerance);
  void removeDuplicateStartEnd(const T &tolerance);
  int intersectPolyhedron(Polyhedron2VRep& other);
  poly_type<T> create_boost(const Polyhedron2VRep<T> &p);
  poly_type<T> create_boost(const std::vector<Vec2>& p);

private:
  enum SortingState { unsorted = 0, sortedLeftToRight = 1, sortedCCW = 10, sortedCCWBottomLeftFirst = 11 };

  std::pair<bool, std::tuple<T,T,T,T>> leq(Polyhedron2VRep<T> &poly, const T &dx, const bool use_y);
  bool set_bound(const T &x_max, const T &current_max_x,
                 const std::function <bool (const Vec2&, const T &)> &comparator,
                 const std::function <Vec2 (const Vec2&, const Vec2&, const T&)> &intersection);

  void sortVerticesLeftToRight();
  void removeDuplicateVec2_(std::function<bool(const Vec2&, const Vec2&)> is_same);
  Vec2 const &getVec2Cycl(int i) const;
  // update vertices with vertices from boost polytope
  void updateVerticesWithBoostPoly(const poly_type<T> &boost_poly);

 private:
  std::vector<Vec2> vertices_{};
  SortingState sorting_state_{unsorted};
  int angleLess(const Vec2 &e1, const Vec2 &e2);
};

typedef std::shared_ptr<Polyhedron2VRep<double>> Polyhedron2VRepPtr;

}

#endif
