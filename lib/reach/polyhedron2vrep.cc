#include "polyhedron2vrep.h"
#include <cmath>
#include <functional>
//#include <boost/bind/bind.hpp>

#ifndef NDEBUG
  #define ASSERT(left,operator,right) { if(!((left) operator (right))){ std::cerr << "ASSERT FAILED: " << #left << #operator << #right << " @ " << __FILE__ << " (" << __LINE__ << "). " << #left << "=" << (left) << "; " << #right << "=" << (right) << std::endl; } }
#endif

namespace reach {

template<typename T>
Polyhedron2VRep<T>::Polyhedron2VRep(){};

template<typename T>
Polyhedron2VRep<T>::Polyhedron2VRep(const std::vector<std::vector<T>> &point_list) {
  vertices_.reserve(point_list.size());
  for (const auto &point : point_list) {
    this->addPoint(point[0], point[1]);
  }
  sorting_state_ = unsorted;
}

template<typename T>
Polyhedron2VRep<T>::Polyhedron2VRep(const std::vector<Vec2> &ccw_vertices) {
  vertices_ = std::move(ccw_vertices);
  sorting_state_ = sortedCCW;
}

template<typename T>
Polyhedron2VRep<T>::Polyhedron2VRep(const std::vector<const Polyhedron2VRep<T> *> &poly_list) {
  // TODO: replace by k-merge
  int n = vertices_.size();
  for (auto &k : poly_list) {
    n += k->vertices_.size();
  }
  vertices_.reserve(n);
  for (auto &k : poly_list) {
    for (auto &kk : k->vertices_) {
      vertices_.push_back(kk);
    }
  }
  sorting_state_ = unsorted;
}

template<typename T>
void Polyhedron2VRep<T>::addPolyhedron(const Polyhedron2VRep<T> &poly) {
  vertices_.insert(vertices_.end(), poly.vertices_.begin(), poly.vertices_.end());
  sorting_state_ = unsorted;
}

template<typename T>
void Polyhedron2VRep<T>::addPoint(T x, T y) {
  this->addPoint(Vec2{x, y});
}

template<typename T>
void Polyhedron2VRep<T>::addPoint(Vec2 v) {
  vertices_.push_back(v);
}

template<typename T>
void Polyhedron2VRep<T>::intersectHalfspace(T a1, T a2, T b) {
  // Searches in counter-clockwise order through vertices for two vertices
  // marked by index r and q:
  // vertex[q] is inside the intersected polyhedron, but its previous vertex not
  // vertex[r] is inside the intersected polyhedron, but its successor vertex not
  // If the intersected polyhedron is empty or equals the original one, then
  // there is no valid q and r.
  // The new polyhedron is constructed using the vertices[r..q] plus the two
  // intersections point with the halfspace.

  convexHull();

  if (!vertices_.size()) { return; }

  bool any_inside = false;

  auto inside = [&a1, &a2, &b, &any_inside, this](std::size_t i) {
    // add std::copysign(1e-10, a1 * b)) for numerical stability due to rounding errors in propagations
    bool ret = (a1*vertices_[i].x + a2*vertices_[i].y < b + std::copysign(1e-8, a1 * b));
    if (ret) { any_inside = true; };
    return ret;
  };

  auto on_plane = [&a1, &a2, &b, this](std::size_t i) {
//    bool ret = (a1*vertices_[i].x + a2*vertices_[i].y == b);
    bool ret = std::abs(a1*vertices_[i].x + a2*vertices_[i].y - b) <= 1e-8;
    return ret;
  };

  // intersection between a line in parametric representation and another line
  // given by two points
  auto intersection = [&a1, &a2, &b](Vec2 &pt1, Vec2 &pt2) {
    T a21 = pt2.y - pt1.y;
    T a22 = -(pt2.x - pt1.x);
    T b2 = a21*pt2.x + a22*pt2.y;
    T detA = a1*a22 - a2*a21;
    assert(detA!=0);
    return Vec2{(b*a22 - b2*a2)/detA, (a1*b2 - a21*b)/detA};
  };

  if (vertices_.size()==1) {
    if (inside(0) || on_plane(0)) {
      return;
    } else {
      vertices_.clear();
      sorting_state_ = sortedCCW;
      return;
    }
  }

  int q = -1; // q is inside, prev(q) is not inside
  int r = -1; // r is inside, next(r) is not inside

  for (std::size_t i = 1; i < vertices_.size() - 1; i++) {
    if (inside(i)) {
      if (!inside(i - 1)) { q = i; }
      if (!inside(i + 1)) { r = i; }
    }
  }
  if (!inside(vertices_.size() - 1) && inside(0)) { q = 0; }
  if (!inside(vertices_.size() - 2) && inside(vertices_.size() - 1)) { q = vertices_.size() - 1; }

  if (inside(vertices_.size() - 1) && !inside(0)) { r = vertices_.size() - 1; }
  if (inside(0) && !inside(1)) { r = 0; }

  assert(q==-1 ? r==q : true); // if q==-1 then also r==-1
  if (q==-1) {
    if (any_inside) {
      return;
    } else {
      // polyhedron is empty
      vertices_.clear();
      sorting_state_ = sortedCCW;
      return;
    }
  }

  int qq = q - 1 < 0 ? vertices_.size() - 1 : q - 1; // qq = prev(q)
  int rr = r + 1 > vertices_.size() - 1 ? 0 : r + 1; // rr = next(rr)

  // create new polygon by taking i elements from old and add two intersection
  // points.
  // This is not correct if the polyhedron has only two vertices, but
  // "removeDuplicateVec2" corrects this.
  std::size_t n = (r >= q ? r - q + 1 : r + vertices_.size() - q + 1);
  std::vector<Vec2> vertices_new;
  vertices_new.reserve(n + 2);
  for (std::size_t i = 0; i < n; i++) {
    vertices_new.push_back(getVec2Cycl(q + i));
  }

  vertices_new.push_back(intersection(vertices_[r], vertices_[rr]));
  vertices_new.push_back(intersection(vertices_[q], vertices_[qq]));

  vertices_ = vertices_new;
  sorting_state_ = sortedCCW;
  removeDuplicateVec2(1e-7);
  // removeDuplicateVec2();
}

template<typename T>
bool Polyhedron2VRep<T>::set_minX(const T &x_min) {
  return set_minX(x_min, minX());
}

template<typename T>
bool Polyhedron2VRep<T>::set_maxX(const T &x_max) {
  return set_maxX(x_max, maxX());
}

template<typename T>
bool Polyhedron2VRep<T>::set_minY(const T &y_min) {
  return set_minY(y_min, minY());
}

template<typename T>
bool Polyhedron2VRep<T>::set_maxY(const T &y_max) {
  return set_maxY(y_max, maxY());
}

template<typename T>
bool Polyhedron2VRep<T>::set_maxX(const T &x_max, const T &current_max_x) {
  // std::cout << "set x_max " << x_max << "with current max" << current_max_x<<std::endl;
  if (x_max >= current_max_x) { return true;};
  auto is_x_leq = [](const Vec2& v, const T &x_max) {
    return v.x <= x_max;
  };

  auto intersection = [](const Vec2 &pt1, const Vec2 &pt2, const T &x_max) {
    return Vec2{ x_max,
                 pt1.y + (pt2.y - pt1.y) * (x_max - pt1.x) / (pt2.x - pt1.x) };
  };

  return set_bound(x_max, current_max_x, is_x_leq, intersection);
}

template<typename T>
bool Polyhedron2VRep<T>::set_maxY(const T &y_max, const T &current_max_y) {
  // std::cout << "set y_max " << y_max << "with current max" << current_max_y<<std::endl;
  if (y_max >= current_max_y) { return true;};
  auto is_y_leq = [](const Vec2& v, const T &y_max) {
    return v.y <= y_max;
  };

  auto intersection = [](const Vec2 &pt1, const Vec2 &pt2, const T &y_max) {
    return Vec2{ pt1.x + (pt2.x - pt1.x) * (y_max - pt1.y) / (pt2.y - pt1.y),
                 y_max};
  };

  return set_bound(y_max, current_max_y, is_y_leq, intersection);
}

template<typename T>
bool Polyhedron2VRep<T>::set_minX(const T &x_min, const T &current_min_x) {
  // std::cout << "set x_min " << x_min << "with current_min_x" << current_min_x<<std::endl;
  if (x_min <= current_min_x) { return true;};
  auto is_x_geq = [](const Vec2& v, const T &x_min) {
    // std::cout << v.x <<">="<< x_min << ": "<< (v.x >= x_min) << "\n";
    return v.x >= x_min;
  };

  auto intersection = [](const Vec2 &pt1, const Vec2 &pt2, const T &x_min) {
    return Vec2{ x_min,
                 pt1.y + (pt2.y - pt1.y) * (x_min - pt1.x) / (pt2.x - pt1.x) };
  };

  return set_bound(x_min, current_min_x, is_x_geq, intersection);
}

template<typename T>
bool Polyhedron2VRep<T>::set_minY(const T &y_min, const T &current_min_y) {
  // std::cout << "set y_min " << y_min << "with current_min_y" << current_min_y<<std::endl;
  if (y_min <= current_min_y) { return true;};
  auto is_y_geq = [](const Vec2& v, const T &y_min) {
    return v.y >= y_min;
  };

  auto intersection = [](const Vec2 &pt1, const Vec2 &pt2, const T &y_min) {
    return Vec2{ pt1.x + (pt2.x - pt1.x) * (y_min - pt1.y) / (pt2.y - pt1.y),
                 y_min};
  };

  return set_bound(y_min, current_min_y, is_y_geq, intersection);
}


template<typename T>
bool Polyhedron2VRep<T>::set_bound(const T &x_max, const T &current_max_x,
                                   const std::function <bool (const Polyhedron2VRep<T>::Vec2&, const T&)> &comparator,
                                   const std::function <Polyhedron2VRep<T>::Vec2 (const Polyhedron2VRep<T>::Vec2&, const Polyhedron2VRep<T>::Vec2&, const T&)> &intersection) {

  // bool any_inside = false;
  std::vector<bool> is_x_leq_vec{};

  is_x_leq_vec.reserve(vertices_.size());
  std::transform(std::begin(vertices_), std::end(vertices_), std::back_inserter(is_x_leq_vec), std::bind(comparator, std::placeholders::_1, x_max));

  // // intersection between a line in parametric representation and another line
  // // given by two points


  auto findIntersections = [](const std::vector<bool> &vec) {
    int q_ = -1;
    int r_ = -1;
    for (std::size_t i = 1; i < vec.size() - 1; i++) {
      if (vec[i]) {
        if (!vec[i - 1]) { q_ = i; }
        if (!vec[i + 1]) { r_ = i; }
      // } else if (q != -1 && r != -1) {
      //     break;
      }
    }

    if ( !vec.back() && vec.front() ) { q_ = 0; };
    if ( !vec[vec.size() - 2] && vec.back() ) { q_ = vec.size() - 1; };
    if ( vec.back() && !vec.front() ) { r_ = vec.size() - 1; };
    if ( vec.front() && !vec[1] ) { r_ = 0; };

    return std::make_pair(q_, r_);
  };

  int q; // q is inside, prev(q) is not inside
  int r; // r is inside, next(r) is not inside
  std::tie(q, r) = findIntersections(is_x_leq_vec);

  // std::cout << "q,r" << q << r << std::endl;
  //assert(q==-1 ? r==q : true); // if q==-1 then also r==-1
  if (q==-1 && r==-1) {
      // polyhedron is empty
      // std::cout << "empty" << std::endl;
      // for (auto it:  is_x_leq_vec) {
      //   std::cout << it <<std::endl;
      // }

      vertices_.clear();
      sorting_state_ = sortedCCW;
      return false;
  }

  int qq = q - 1 < 0 ? vertices_.size() - 1 : q - 1; // qq = prev(q)
  int rr = r + 1 > vertices_.size() - 1 ? 0 : r + 1; // rr = next(rr)

  // create new polygon by taking i elements from old and add two intersection
  // points.
  // This is not correct if the polyhedron has only two vertices, but
  // "removeDuplicateVec2" corrects this.
  std::size_t n = (r >= q ? r - q + 1 : r + vertices_.size() - q + 1);
  std::vector<Vec2> vertices_new;
  vertices_new.reserve(n + 2);
  for (std::size_t i = 0; i < n; i++) {
    vertices_new.push_back(getVec2Cycl(q + i));
  }
  // TODO catch case that equal maxX
  vertices_new.push_back(intersection(vertices_[r], vertices_[rr], x_max));
  vertices_new.push_back(intersection(vertices_[q], vertices_[qq], x_max));

  vertices_ = vertices_new;
  sorting_state_ = sortedCCW;
  removeDuplicateVec2(1e-7);
  // removeDuplicateVec2();
  return true;
}

template<typename T>
std::pair<bool, std::tuple<T,T,T,T>> Polyhedron2VRep<T>::leqX(Polyhedron2VRep<T> &poly, const T dx) {
  return leq(poly, dx, false);
}

template<typename T>
std::pair<bool, std::tuple<T,T,T,T>> Polyhedron2VRep<T>::leqY(Polyhedron2VRep<T> &poly, const T dy) {
  return leq(poly, dy, true);
}

template<typename T>
std::pair<bool, std::tuple<T,T,T,T>> Polyhedron2VRep<T>::leq(Polyhedron2VRep<T> &poly, const T &dx, const bool use_y) {
  auto set_min = [&, this, use_y](const T &x_min, const T &current_min){
    if (!use_y) {
      return this->set_minX(x_min, current_min);;
    } else {
      return this->set_minY(x_min, current_min);;
    };
    return false;
  };

  auto set_max = [&, use_y](const T &x_max, const T &current_max){
    if (!use_y) {
      return poly.set_maxX(x_max, current_max);
    } else {
      return poly.set_maxY(x_max, current_max);
    };
    return false;
  };

  if (vertices_.empty()) { return {false, std::make_tuple(std::numeric_limits<T>::max(), std::numeric_limits<T>::lowest(),
                                                          std::numeric_limits<T>::max(), std::numeric_limits<T>::lowest()) };};

  T poly_lx_minX, poly_lx_maxX;
  T poly_gx_minX, poly_gx_maxX;
  if (!use_y){
    std::tie(poly_lx_minX, poly_lx_maxX) = minMaxX();
    std::tie(poly_gx_minX, poly_gx_maxX) = poly.minMaxX();
  } else {
    std::tie(poly_lx_minX, poly_lx_maxX) = minMaxY();
    std::tie(poly_gx_minX, poly_gx_maxX) = poly.minMaxY();
  };

  auto bound_intervals = std::make_tuple(poly_lx_minX, poly_lx_maxX, poly_gx_minX, poly_gx_maxX);

  bool valid_l{true};
  bool valid_g{true};

  // check if any infeasible states possible
  if (poly_gx_minX - dx >= poly_lx_maxX) { return {true, bound_intervals};};

  // enforce min max values
  T lb_lx = poly_gx_minX - dx;
  if (poly_lx_minX < lb_lx) {
    valid_g = set_min(lb_lx, poly_lx_minX);
    std::get<0>(bound_intervals) = lb_lx;
  };
  if (!valid_g) { return {false, bound_intervals};};

  T ub_gx = poly_lx_maxX + dx;
  if (poly_gx_maxX > ub_gx) {
    valid_l = set_max(ub_gx, poly_gx_maxX);
    std::get<3>(bound_intervals) = ub_gx;
  };
  if (!valid_l) { return {false, bound_intervals};};

  return {true, bound_intervals};
}

template<typename T>
bool Polyhedron2VRep<T>::filterInconsistentStates(Polyhedron2VRep<T> &poly, const int x_leq, const int y_leq, const T& dx, const T& dy) {
  convexHull();

  if (!vertices_.size()) { return false; }

  bool any_inside = false;

  Polyhedron2VRep<T> *poly_lx;
  Polyhedron2VRep<T> *poly_gx;
  Polyhedron2VRep<T> *poly_ly;
  Polyhedron2VRep<T> *poly_gy;

  // quick checks
  switch(x_leq) {
    case 1 :
      poly_lx = &poly;
      poly_gx = this;
      break;
    case -1 :
      poly_lx = this;
      poly_gx = &poly;
      break;
    case 0:
      poly_ly = nullptr;
      poly_gy = nullptr;
      break;
    default:
      throw std::invalid_argument("received value not in (-1, 0, 1) for argument x_leq: " + std::to_string(x_leq));
  }

  switch(y_leq) {
    case 1:
      poly_ly = &poly;
      poly_gy = this;
      break;
    case -1:
      poly_ly = this;
      poly_gy = &poly;
      break;
    case 0:
      poly_ly = nullptr;
      poly_gy = nullptr;
      break;
    default:
      throw std::invalid_argument("received value not in (-1, 0, 1) for argument y_leq" + std::to_string(x_leq));
  }

  bool valid(false);
  T poly_lx_minX, poly_lx_maxX, poly_gx_minX, poly_gx_maxX;
  if (x_leq != 0) {
    std::forward_as_tuple(valid, std::tie(poly_gx_minX, poly_gx_maxX, poly_lx_minX, poly_lx_maxX)) = poly_gx->leqX(*poly_lx, dx);
    if (!valid){
      return false;
    }
  }

  T poly_ly_minY, poly_ly_maxY, poly_gy_minY, poly_gy_maxY;
  if (y_leq != 0) {
    std::forward_as_tuple(valid, std::tie(poly_gy_minY, poly_gy_maxY, poly_ly_minY, poly_ly_maxY)) = poly_gy->leqY(*poly_ly, dy);
    if (!valid){
      return false;
    };
  }

  bool is_all_x_leq = poly_lx_maxX <= poly_gx_minX + dx;
  bool is_all_y_leq = poly_ly_maxY <= poly_gy_minY + dy;
  // only continue if further regions can be exluded
  if (x_leq == 0 || y_leq == 0 || (is_all_x_leq && is_all_y_leq)) {
    return true;
  }

  auto copyFromXToY = [](typename std::vector<Vec2>::iterator start, typename std::vector<Vec2>::iterator end, std::vector<Vec2> &copy_target,
                         const bool ccw, std::function<bool (const Vec2 &)> criterion_start, std::function<bool (const Vec2 &)> criterion_end){
    auto start_copy = std::find_if(start, end, criterion_start);
    if (end-start_copy == 0) { std::invalid_argument("criterion_end not found");};
    auto end_copy = std::find_if(start, end, criterion_end);
    if (end-end_copy == 0) { std::invalid_argument("criterion_end not found");};
    end_copy = std::next(end_copy);
    if (ccw){
      if (start_copy < end_copy) {
        std::copy(start_copy, end_copy, std::back_inserter(copy_target));
      } else {
        std::copy(start_copy, end, std::back_inserter(copy_target));
        std::copy(start, end_copy, std::back_inserter(copy_target));
      }
    } else { // !ccw
      if (start_copy < end_copy) {
        std::copy(std::prev(end_copy), end, std::back_inserter(copy_target));
        std::copy(start, std::next(start_copy), std::back_inserter(copy_target));
      } else {
        std::copy(std::prev(end_copy), std::next(start_copy), std::back_inserter(copy_target));
      }
    };
  };

  std::vector<Vec2> valid_vertices_1;
  std::vector<Vec2> valid_vertices_2;
  valid_vertices_1.reserve(vertices_.size());
  valid_vertices_2.reserve(vertices_.size());
  typename std::vector<Vec2>::iterator start_iter1;
  typename std::vector<Vec2>::iterator end_iter1;
  typename std::vector<Vec2>::iterator start_iter2;
  typename std::vector<Vec2>::iterator end_iter2;
  bool ccw;
  T extreme_y1;
  T extreme_y2;

  if (x_leq == y_leq) {
    // poly_ly is same polyhedron as poly_lx -> we start at minX and want to reach minY in CCW direction
    extreme_y1 = poly_ly_minY;
    start_iter1 = poly_lx->vertices_.begin();
    end_iter1 = poly_lx->vertices_.end();
    ccw = true;
    // opposite directions for second polyhedron, we start at maxX (we iterate over polygx, which is the same as poly_gy)
    extreme_y2 = poly_gy_maxY;
    start_iter2 = poly_gx->vertices_.begin();
    end_iter2 = poly_gx->vertices_.end();

  } else {
    // poly_gy is same polyhedron as poly_lx -> we start at minX and want to reach maxY in CW direction
    extreme_y1 = poly_gy_maxY;
    start_iter1 = poly_lx->vertices_.begin();
    end_iter1 = poly_lx->vertices_.end();
    ccw = false;
    // opposite directions for second polyhedron, we start at maxX  (we iterate over poly_gx, which is the same as poly_ly)
    extreme_y2 = poly_ly_minY;
    start_iter2 = poly_gx->vertices_.begin();
    end_iter2 = poly_gx->vertices_.end();
  }

  copyFromXToY(start_iter1, end_iter1, valid_vertices_1, ccw, [&poly_lx_minX](const Vec2 & v){ return v.x == poly_lx_minX; }, [&extreme_y1](const Vec2 & v){ return v.y == extreme_y1; });
  if (valid_vertices_1.empty()) {
    return false;
  }
  copyFromXToY(start_iter2, end_iter2, valid_vertices_2, ccw, [&poly_gx_maxX](const Vec2 & v){ return v.x == poly_gx_maxX; }, [&extreme_y2](const Vec2 & v){ return v.y == extreme_y2; });

  if (valid_vertices_2.empty()) {
    return false;
  }

  auto expandPoly = [](auto &vertices_tmp, const bool x_dir, const bool y_dir){
    //first vertex
    T min_val = -1e5;//std::numeric_limits<T>::lowest();
    T max_val = 1e5;//std::numeric_limits<T>::max();
    if (y_dir && x_dir){
      vertices_tmp.emplace_back(Vec2{
        max_val,
        vertices_tmp.back().y
      });
    };

    if (!y_dir && x_dir){
      vertices_tmp.emplace_back(Vec2{
        vertices_tmp.back().x,
        min_val
      });
    };
    if (!y_dir && !x_dir){
      vertices_tmp.emplace_back(Vec2{
        min_val,
        vertices_tmp.back().y
      });
    };
    if (y_dir && !x_dir){
      vertices_tmp.emplace_back(Vec2{
        vertices_tmp.back().x,
        max_val
      });
    }
    //second vertex
    vertices_tmp.emplace_back(Vec2{
      x_dir ? max_val : min_val,
      y_dir ? max_val : min_val,
    });
    //third vertex
    if (y_dir && x_dir){
      vertices_tmp.emplace_back(Vec2{
        vertices_tmp.front().x,
        max_val
      });
    };
    if (!y_dir && x_dir){
      vertices_tmp.emplace_back(Vec2{
        max_val,
        vertices_tmp.front().y
      });
    };
    if (!y_dir && !x_dir){
      vertices_tmp.emplace_back(Vec2{
        vertices_tmp.front().x,
        min_val
      });
    };
    if (y_dir && !x_dir){
      vertices_tmp.emplace_back(Vec2{
        min_val,
        vertices_tmp.front().y
      });
    };
    for (auto& it: vertices_tmp) {
    }
  };
  // return true;
  // if size = 1, every point will be included anyway
  if (valid_vertices_1.size() > 1) {
    expandPoly(valid_vertices_1, true, ccw);
    // move polygon
    if (dx != 0.0 || dy != 0.0) {
      std::for_each(std::begin(valid_vertices_1), std::end(valid_vertices_1), [&, dx, dy](auto &v){v.x += dx; v.y += dy;});
    }
    Polyhedron2VRep valid_poly_1(valid_vertices_1);
    poly_gx->intersectPolyhedron(valid_poly_1);//poly_gx
  };

  if (valid_vertices_2.size() > 1) {
    expandPoly(valid_vertices_2, false, !ccw);
    // move polygon
    if (dx != 0.0 || dy != 0.0) {
      std::for_each(std::begin(valid_vertices_2), std::end(valid_vertices_2), [&, dx, dy](auto &v){v.x += dx; v.y += dy;});
    }
    Polyhedron2VRep valid_poly_2(valid_vertices_2);
    if (poly_gx == poly_gy){
      poly_ly->intersectPolyhedron(valid_poly_2);
    } else {
      poly_gx->intersectPolyhedron(valid_poly_2);
    }
  };
  // TODO: expand vertices till infty!!!!
  return true;
}

template<typename T>
// typename Polyhedron2VRep<T>::Vec2 Polyhedron2VRep<T>::getVelocityBoundsAtX(T x, bool &valid_input) {
typename Polyhedron2VRep<T>::Vec2 Polyhedron2VRep<T>::getVelocityBoundsAtX(const T x, bool &valid_input) const {
  // Find bounds in y direction at position x. Searches in counter-clockwise order through
  // vertices for two vertices marked by index r and q:
  // vertex[q] is inside the intersected polyhedron, but its previous vertex not
  // vertex[r] is inside the intersected polyhedron, but its successor vertex not
  // The y values are computed using the intersection between the line between r and q
  // with their neighbours and x. If x is not within the polygon, valid_input is false.

  Vec2 y_bounds = Vec2{std::numeric_limits<T>::lowest(), std::numeric_limits<T>::max()};
  // Vec2 y_bounds = Vec2{std::numeric_limits<T>::min(), std::numeric_limits<T>::max()};

  if (!vertices_.size()) {
    std::cout << "getVelocityBoundsAtX called on empty polyhedron!\n";
    return y_bounds;
  }
  bool any_inside = false;

  auto inside = [&x, &any_inside, this](std::size_t i) {
    bool ret = (vertices_[i].x < x);
    if (ret) { any_inside = true; };
    return ret;
  };

  // intersection between a line in parametric representation and another line
  // given by two points
  auto intersection = [&x](const Vec2 &pt1, const Vec2 &pt2) {
  // auto intersection = [&x](Vec2 &pt1, Vec2 &pt2) {
    T dy2 = pt2.y - pt1.y;
    T dx1 = x - pt1.x;
    T dx2 = pt2.x - pt1.x;
    return pt1.y + dy2 * dx1/dx2;
  };

  if (vertices_.size() == 1) {
    if (vertices_[0].x == x) {
        y_bounds.x = vertices_[0].y;
        y_bounds.y = vertices_[0].y;
        valid_input = true;
      return y_bounds;
    } else {
      // std::cout << "ret 3!\n";
      // std::cout << vertices_[0].x << "\n";
      // std::cout << vertices_.back().x << "\n";
      // std::cout << x << "\n";
      // std::cout << maxX() << "\n";
      // std::cout << minX() << "\n";
      return y_bounds;
    }
  }

  int q = -1; // q is inside, prev(q) is not inside
  int r = -1; // r is inside, next(r) is not inside

  for (std::size_t i = 1; i < vertices_.size() - 1; i++) {
    if (inside(i)) {
      if (q == -1 && !inside(i - 1)) { q = i; }
      if (r == -1 && !inside(i + 1)) { r = i; }
    }
    if (vertices_[i].x == x) {
         if (vertices_[i+1].x == x) {
          y_bounds.x = std::min(vertices_[i].y, vertices_[i+1].y);
          y_bounds.y = std::max(vertices_[i].y, vertices_[i+1].y);
          valid_input = true;
          return y_bounds;
        }
        if (vertices_[i-1].x == x) {
          y_bounds.x = std::min(vertices_[i].y, vertices_[i-1].y);
          y_bounds.y = std::max(vertices_[i].y, vertices_[i-1].y);
          valid_input = true;
          return y_bounds;
        }
        if (!inside(i-1) && !inside(i+1)){
          y_bounds.x = vertices_[i].y;
          y_bounds.y = vertices_[i].y;
          valid_input = true;
          return y_bounds;
          }
    }
    if (q != -1 && r != -1) { break; }
  }

  if (!inside(vertices_.size() - 1) && inside(0)) { q = 0; }
  if (!inside(vertices_.size() - 2) && inside(vertices_.size() - 1)) { q = vertices_.size() - 1; }

  if (inside(vertices_.size() - 1) && !inside(0)) { r = vertices_.size() - 1; }
  if (inside(0) && !inside(1)) { r = 0; }

  if (vertices_[0].x == x && vertices_.back().x == x) {
    y_bounds.x = std::min(vertices_[0].y, vertices_.back().y);
    y_bounds.y = std::max(vertices_[0].y, vertices_.back().y);
    valid_input = true;
    return y_bounds;
  }

  assert(q==-1 ? r==q : true); // if q==-1 then also r==-1
//  std::cout << "QR: "<< q << r << "\n";
  if (q==-1) {
    if (any_inside) {
      valid_input = false;
      // std::cout << "ret4!\n";
      // std::cout << vertices_[0].x << "\n";
      // std::cout << vertices_.back().x << "\n";
      // std::cout << x << "\n";
      // std::cout << maxX() << "\n";
      // std::cout << minX() << "\n";
      return y_bounds;
    } else {
      if (vertices_.back().x == x) {
      // last vertice on border
        y_bounds.x = vertices_.back().y;
        y_bounds.y = vertices_.back().y;
        valid_input = true;
        return y_bounds;
      } else if (vertices_[0].x == x) {
        // first vertice on border
        y_bounds.x = vertices_[0].y;
        y_bounds.y = vertices_[0].y;
        valid_input = true;
        return y_bounds;
      } else {
        // polyhedron is empty
        valid_input = false;
        // std::cout << "ret 5!\n";
        return y_bounds;
      }
    }
  }

  valid_input = true;
  int qq = q - 1 < 0 ? vertices_.size() - 1 : q - 1; // qq = prev(q)
  int rr = r + 1 > vertices_.size() - 1 ? 0 : r + 1; // rr = next(rr)

//  // create new polygon by taking i elements from old and add two intersection
//  // points.
//  // This is not correct if the polyhedron has only two vertices, but
//  // "removeDuplicateVec2" corrects this.
//  std::size_t n = (r >= q ? r - q + 1 : r + vertices_.size() - q + 1);
//  std::vector<Vec2> vertices_new;
//  vertices_new.reserve(n + 2);
//  for (std::size_t i = 0; i < n; i++) {
//    vertices_new.push_back(getVec2Cycl(q + i));
//  }

  y_bounds.x = intersection(vertices_[r], vertices_[rr]);
  y_bounds.y = intersection(vertices_[q], vertices_[qq]);
  if (y_bounds.x <= y_bounds.x) {
    return y_bounds;
  } else {
    T y_tmp = y_bounds.x;
    y_bounds.x = y_bounds.y;
    y_bounds.y = y_tmp;
    return y_bounds;
    }

}

template<typename T>
std::tuple<std::vector<T>, std::vector<T>, int> Polyhedron2VRep<T>::getAccelerationLimits(const T x0, const T v0, const T a_min, const T a_max, const T dt, const bool &backwards) {
  // Find bounds in y direction at position x. Searches in counter-clockwise order through
  // vertices for two vertices marked by index r and q:
  // vertex[q] is inside the intersected polyhedron, but its previous vertex not
  // vertex[r] is inside the intersected polyhedron, but its successor vertex not
  // The y values are computed using the intersection between the line between r and q
  // with their neighbours and x. If x is not within the polygon, valid_input is false.


  // init - only filled if set cannot be reached due to numerical rounding errors
//  singular_state = std::vector<T>;

  int valid_input{0};
  std::vector<T> singular_state;
  convexHull();
//  sortVerticesBottomLeftFirst();
//  T x_min = tmp + 0.5 * dt_squared * a_min;
//  T x_max = tmp + 0.5 * dt_squared * a_min;
  std::vector<T> a_bounds = { a_min, a_max };

  Vec2 p_amin{};
  Vec2 p_amax{};

  if (backwards == false) {
      T tmp = x0 + v0 * dt;
      p_amin = Vec2{tmp + 0.5 * std::pow(dt,2) * a_min,
                         v0 + dt * a_min};
      p_amax = Vec2{tmp + 0.5 * std::pow(dt,2) * a_max,
                         v0 + dt * a_max};
 } else if (backwards == true){
      // using implicit integration to preserve preserve time-reversal symmetry
      T tmp_v = v0 - dt * a_max;
      p_amax = Vec2{x0 - tmp_v * dt - 0.5 * std::pow(dt,2) * a_max,
                    tmp_v};

      tmp_v = v0 - dt * a_min;
      p_amin = Vec2{x0 - tmp_v * dt - 0.5 * std::pow(dt,2) * a_min,
                    tmp_v};
 } else {
   throw;
 };
//std::cout << "prev_points:\n" << p_amin.x << ", " <<p_amin.y << "\n" << p_amax.x << ", " << p_amax.y << "\n";
  // compute normal and b
  T a1 = p_amin.y - p_amax.y;
  T a2 = p_amax.x - p_amin.x;
  double l = std::sqrt(std::pow(a1, 2) + std::pow(a2, 2));
  a1 /= l;
  a2 /= l;

  T b = p_amax.x * a1 + p_amax.y * a2;


  if (!vertices_.size()) {
    valid_input = -2;
    // std::cout << "e1: no vertices" << "\n";
    return {a_bounds, singular_state, valid_input};
    }

  // bool any_inside = false;
  std::vector<double> dist_vec;
  dist_vec.reserve(vertices_.size());
  std::vector<bool> inside_vec;
  inside_vec.reserve(vertices_.size());

  auto halfspace_dist = [&a1, &a2, &b](const Vec2& vertice)  {
    // add std::copysign(1e-10, a1 * b)) for numerical stability due to rounding errors in propagations
//    std::cout << a1*vertices_[i].x + a2*vertices_[i].y - b << "\n";
    return a1*vertice.x + a2*vertice.y - b;
  };

  std::transform(std::begin(vertices_), std::end(vertices_), std::back_inserter(dist_vec), halfspace_dist);
  bool any_inside{std::any_of(std::begin(dist_vec), std::end(dist_vec), [](double& dist){return dist < 0.0;})};
  // std::transform(std::begin(dist_vec), std::end(dist_vec), std::begin(on_plane), [](auto &dist) { return std::abs(dist) == 0.0; });
  std::transform(std::begin(dist_vec), std::end(dist_vec), std::back_inserter(inside_vec), [](auto &dist) -> bool { return dist < 0.0; });

  auto on_plane = [&a1, &a2, &b, this](std::size_t i) {
//    bool ret = (a1*vertices_[i].x + a2*vertices_[i].y == b);
    bool ret = std::abs(a1*vertices_[i].x + a2*vertices_[i].y - b) <= 1e-6;
    return ret;
  };

  auto compute_acc_from_points = [&,a_min, a_max, v0, dt, x0, backwards] (std::vector<T> &a_bounds, Vec2 &p1,
        Vec2 &p2) {
      std::vector<T> acc{};
      acc.reserve(2);
      if (backwards == false) {
          acc.emplace_back((p1.y - v0) / dt);
          #ifndef NDEBUG
            ASSERT(fabs(x0 + 0.5 * std::pow(dt,2) * acc[0] + v0*dt - p1.x), < ,1e-6);
          #endif
    //      std::cout << "acc[0]:" << acc[0] << "\n";
          acc.emplace_back((p2.y - v0) / dt);
    //      std::cout << "acc[1]:" << acc[1] << "\n";
          #ifndef NDEBUG
            ASSERT(fabs(x0 + 0.5 * std::pow(dt,2) * acc[1] + v0*dt  - p2.x), <,1e-6);
          #endif
      } else {
          acc.emplace_back((v0 - p1.y) / dt);
          T tmp_v = v0 - dt * acc[0];
          auto x_tmp{x0 - tmp_v * dt - 0.5 * std::pow(dt, 2) * acc[0]};
          #ifndef NDEBUG
            ASSERT(fabs(x_tmp- p1.x), <, 1e-5);
          #endif
    //      std::cout << "acc[0]:" << acc[0] << "\n";
          acc.emplace_back((v0 - p2.y) / dt);
    //      std::cout << "acc[1]:" << acc[1] << "\n";
          tmp_v = v0 - dt * acc[1];
          x_tmp = x0 - tmp_v * dt - 0.5 * std::pow(dt, 2) * acc[1];
          #ifndef NDEBUG
            ASSERT(fabs(x_tmp- p2.x), <, 1e-5);
          #endif
      }

      std::sort(std::begin(acc), std::end(acc));
      // std::cout << "compute abounds from: " << "acc1/2: "<< acc[0] << ", "<< acc[1] << ", bounds: " << a_bounds[0]<< ", " << a_bounds[1] << "\n";
      if (acc[1] < a_bounds[0]) {
        a_bounds[0] = acc[1];
        a_bounds[1] = acc[1];
      }
      else if (acc[0] > a_bounds[1]) {
        a_bounds[0] = acc[0];
        a_bounds[1] = acc[0];
      } else {
        a_bounds[0] = std::max(a_bounds[0], acc[0]);
        a_bounds[1] = std::min(a_bounds[1], acc[1]);
      };
      // std::cout << "resulting abounds: " << a_bounds[0]<< ", " << a_bounds[1] << "\n";
      #ifndef NDEBUG
        ASSERT(a_bounds[0], <=, a_bounds[1]);
      #endif

  };

  // intersection between a line in parametric representation and another line
  // given by two points
  auto intersection = [&, a1, a2, b](const Vec2 &pt1, const Vec2 &pt2) {
    T a21 = pt2.y - pt1.y;
    T a22 = -(pt2.x - pt1.x);
    T b2 = a21*pt2.x + a22*pt2.y;
    T detA = a1*a22 - a2*a21;
    assert(detA!=0);
    return Vec2{(b*a22 - b2*a2)/detA, (a1*b2 - a21*b)/detA};
  };

  if (vertices_.size()==1) {
    if (inside_vec[0] || on_plane(0)) {
      compute_acc_from_points(a_bounds, vertices_[0], vertices_[0]);
      // std::cout << "s2: success" << "\n";
      return {a_bounds, singular_state, valid_input};
    } else {
      valid_input = -2;
      // std::cout << "e2: one point" << "\n";
      return {a_bounds, singular_state, valid_input};
    }
  }

  int q = -1; // q is inside, prev(q) is not inside
  int r = -1; // r is inside, next(r) is not inside

  // })
  for (std::size_t i = 1; i < vertices_.size() - 1; i++) {
//    std::cout << i <<":" << inside(i) <<"\n";
    if (inside_vec[i]) {
      if (!inside_vec[i - 1]) { q = i; }
      if (!inside_vec[i + 1]) { r = i; }
    // } else if (q != -1 && r != -1) {
    //     break;
    }
  }
//  std::cout << "init halfspace q, r:" << q << ", " << r << "\n";

  if (q == -1 || r == -1) {
      if (!inside_vec.back() && inside_vec[0])                    { q = 0; }
      if (!inside_vec[vertices_.size() - 2] && inside_vec.back()) { q = vertices_.size() - 1; }

      if (inside_vec.back() && !inside_vec[0])                    { r = vertices_.size() - 1; }
      if (inside_vec[0] && !inside_vec[1])                        { r = 0; }
  }

  assert(q==-1 ? r==q : true); // if q==-1 then also r==-1
  assert(r==-1 ? r==q : true);
  if (q==-1) {
      // all vertices in/not in halfspace (usually due to rounding errors) -> check for closest vertex
      typename std::vector<T>::iterator min_element;
      if (any_inside) {
        // => all in halfspace
        min_element = std::max_element(std::begin(dist_vec), std::end(dist_vec));
      } else {
        // => none in halfspace
        min_element = std::min_element(std::begin(dist_vec), std::end(dist_vec));
      }

      if (std::abs(*min_element) < 9e-1) {
          valid_input = -1; // fix numerical rounding error
          std::size_t min_index = min_element - std::begin(dist_vec);
          // std::cout << "WWWW1: get closest vertex with distance d=" << *min_element << "x="<<(vertices_[min_index]).x<<" y="<<vertices_[min_index].y<<"\n";
          compute_acc_from_points(a_bounds, vertices_[min_index], vertices_[min_index]);
          singular_state.push_back(vertices_[min_index].x);
          singular_state.push_back(vertices_[min_index].y);
      } else {
        // polyhedron unreachable!
        std::size_t min_index = min_element - std::begin(dist_vec);
        // std::cout << "polyhedron unreachable d=" << *min_element << "x="<<(vertices_[min_index]).x<<" y="<<vertices_[min_index].y<<"\n";
        valid_input = -2;
      }

  return {a_bounds, singular_state, valid_input};
}

//  std::cout << "halfspace q, r:" << q << ", " << r << "\n";
  int qq = q - 1 < 0 ? vertices_.size() - 1 : q - 1; // qq = prev(q)
  int rr = r + 1 > vertices_.size() - 1 ? 0 : r + 1; // rr = next(rr)
////  std::cout << "halfspace qq, rr:" << qq << ", " << rr << "\n";
//  // create new polygon by taking i elements from old and add two intersection
//  // points.
//  // This is not correct if the polyhedron has only two vertices, but
//  // "removeDuplicateVec2" corrects this.
//  std::size_t n = (r >= q ? r - q + 1 : r + vertices_.size() - q + 1);
//  std::vector<Vec2> vertices_new;
//  vertices_new.reserve(n + 2);
//  for (std::size_t i = 0; i < n; i++) {
//    vertices_new.push_back(getVec2Cycl(q + i));
//  }

  Vec2 int1 = intersection(vertices_[r], vertices_[rr]);
  Vec2 int2 = intersection(vertices_[q], vertices_[qq]);
  compute_acc_from_points(a_bounds, int1, int2);
  // std::cout << "s1: success" << "\n";
  return {a_bounds, singular_state, valid_input};
//  vertices_ = vertices_new;
//  sorting_state_ = sortedCCW;
//  sortVerticesBottomLeftFirst();
//  removeDuplicateVec2();
}

template<typename T>
poly_type<T> Polyhedron2VRep<T>::create_boost(const Polyhedron2VRep<T>& p) {
    return create_boost(p.vertices_);
}

template<typename T>
poly_type<T> Polyhedron2VRep<T>::create_boost(const std::vector<Vec2>& p) {
    poly_type<T> poly_b;
    std::for_each(std::begin(p),
                  std::end(p),
                  [&poly_b](const Vec2 &v) {
                    bg::append(poly_b, point_type<T>{v.x, v.y});
                  });
    // close polygon!
    // bg::append(poly_b, point_type<T>{p.vertices_.back().x, p.vertices_.back().y});
    bg::correct(poly_b);
    // assert(bg::is_valid(poly_b));
    // std::string m;
    // bool valid = bg::is_valid(poly_b, m);
    // if (!valid){
    //   std::cout << "INVALID GEO: " << m <<"\n"<<"vertices:"<<std::endl;
    //   std::for_each(std::begin(p),
    //                 std::end(p),
    //                 [](auto &p){std::cout<<p.x<<", "<<p.y<<std::endl;});
    // };

    return poly_b;
}

template<typename T>
int Polyhedron2VRep<T>::intersectPolyhedron(Polyhedron2VRep<T>& other) {
  // typedef point_type<T> Vec2Boost;
  convexHull();
  // removeDuplicateVec2(1e-6);
  other.removeDuplicateVec2(1e-6);
  other.convexHull();
  const auto p_self = create_boost(*this);
  const auto p_other = create_boost(other);

  // auto plotsvg = [](poly_type<T> &p_self,
  //                   poly_type<T> &p_other) {

  //   // plot polys
  //   bg::svg_mapper<point_type<T>> mapper(svg, 10, 30);
  //   boost::geometry::model::linestring<point_type<T>> c;
  //   c.push_back(point_type<T>(3, 4));
  //   c.push_back(point_type<T>(4, 5));


  //   mapper.add(p_self);
  //   mapper.add(p_other);
  //   mapper.add(c);
  //   mapper.map(p_self, "fill-opacity:0.3;fill:rgb(51,51,153);stroke:rgb(51,51,153);stroke-width:2");
  //   mapper.map(p_other, "fill-opacity:0.3;fill:rgb(51,51,153);stroke:rgb(51,51,153);stroke-width:2");
  //   mapper.map(c, "opacity:0.4;fill:none;stroke:rgb(212,0,0);stroke-width:5");

  // };

  // plotsvg(p_self, p_other);

  // std::string message;
  // std::cout << boost::geometry::dsv(p_self) << std::endl;

  // std::cout << boost::geometry::dsv(p_other) << std::endl;

  // assert(boost::geometry::is_valid(p_other));
  // std::cout << "is valid? " << (valid ? "yes" : "no") << std::endl;
  // if (!valid)
  // {
  //   std::cout << "p_self why not valid? " << message << std::endl;
  // }
  // assert(boost::geometry::is_valid(p_other));
  // std::cout << "is valid? " << (valid ? "yes" : "no") << std::endl;
  // if (!valid)
  // {
  //   std::cout << "p_other why not valid? " << message << std::endl;
  // }
  // assert(valid==true);

  std::vector<poly_type<T>> p_out;
  bg::intersection(p_self, p_other, p_out);

  // std::cout << "intersects:" << bg::intersects(p_self, p_other) << "\n";
  //   std::cout << "intersects:" << bg::intersects(p_other, p_self) << "\n";

  auto get_vertices_from_poly = [this](poly_type<T>& p){
    if (!bg::is_valid(p)) {
      // std::cout << "invalid geo!" << "\n";
      bg::correct(p);
      // if (!bg::is_valid(p)) {
        // std::cout << "can be corrected!" << "\n";
      // } else {
        // std::cout << "can NOT be corrected!" << std::endl;
      // };
    };
    vertices_.clear();
    vertices_.reserve(bg::num_points(p) - 1);
    std::for_each(
        bg::exterior_ring(p).begin(),
        bg::exterior_ring(p).end(),
            [this](auto &point) {
              vertices_.emplace_back(Vec2{bg::get<0>(point), bg::get<1>(point)});
            }
        // std::transform(bg::exterior_ring(p).begin(),
        //                bg::exterior_ring(p).end(),
        //                std::begin(v),
        //                [](const point_type<T> &point) {
        //                  double x = bg::get<0>(point);
        //                  double y = bg::get<1>(point);
        //                  return Vec2{x, y};
        //                });
    );
  };

  if (std::size(p_out) != 1)
  {
    // std::cout << "WEIRD INTERSECTION! " << std::size(p_out) << bg::intersects(p_self, p_other) << std::endl;
    bg::model::linestring<point_type<T>> int1;
    bg::intersection(p_self, p_other, int1);
    if (bg::length(int1) == 0 && bg::covered_by(p_self, p_other)) {
      return 1;
    } else {
      return -1;
    }
  };

  if (std::size(p_out) > 0) {
    get_vertices_from_poly(p_out[0]);
  } else {
    vertices_.clear();
  };
  // vertices_ = std::move(get_vertices_from_poly(p_self));
  removeDuplicateVec2(1e-6);
  return 0;
}

template<typename T>
void Polyhedron2VRep<T>::linearMap(T a11, T a12, T a21, T a22) {
  convexHull();
  for (auto &v : vertices_) {
    T tmp = a11*v.x + a12*v.y;
    v.y = a21*v.x + a22*v.y;
    v.x = tmp;
  }
  sorting_state_ = sortedCCW;
  removeDuplicateVec2();
}

template<typename T>
void Polyhedron2VRep<T>::linearReach(T dt) {
  convexHull();
  for (auto &v : vertices_) {
    v.x = v.x + dt*v.y;
  }
  sorting_state_ = sortedCCW;
  removeDuplicateVec2();
}

template<typename T>
std::shared_ptr<Polyhedron2VRep<T>> Polyhedron2VRep<T>::minkowskiSum(Polyhedron2VRep<T> &poly_j) {
  std::shared_ptr<Polyhedron2VRep<T>> ret_poly(std::make_shared<Polyhedron2VRep<T>>());

  if (!poly_j.vertices_.size() || !vertices_.size()) {
    return ret_poly;
  }

  convexHull();
  poly_j.convexHull();
  sortVerticesBottomLeftFirst();
  poly_j.sortVerticesBottomLeftFirst();

  int i = 0, j = 0;
  const int n_i = vertices_.size(), n_j = poly_j.vertices_.size();
  bool arr_i = false, arr_j = false;
  Vec2 vec_i, vec_j;
  bool angle_same = false;
  int angle_comp1;
  int angle_comp2;
  while (true) {
    assert(i < n_i);
    assert(j < n_j);
    ret_poly->addPoint(getVec2Cycl(i) + poly_j.getVec2Cycl(j));

    angle_same = false;
    vec_i = getVec2Cycl(i + 1) - getVec2Cycl(i);
    vec_j = poly_j.getVec2Cycl(j + 1) - poly_j.getVec2Cycl(j);
    angle_comp1 = angleLess(vec_i, vec_j);
    angle_comp2 = angleLess(vec_j, vec_i);
    if (arr_i) {
      j++;
    } else if (arr_j) {
      i++;
    } else if (angle_comp1 == -1) {
      i++;
    } else if (angle_comp2 == -1) {
      j++;
    } else {
      i++;
      j++;
    }

    angle_same = angle_comp1 == 0 || angle_comp2 == 0;

    if (i >= n_i) {
      arr_i = true;
      i = 0;
    }
    if (j >= n_j) {
      arr_j = true;
      j = 0;
    }
    if (arr_i && arr_j) {
      break;
    }

  }

  ret_poly->sorting_state_ = sortedCCWBottomLeftFirst;

  ret_poly->removeDuplicateVec2();
  return ret_poly;
}

template<typename T>
T Polyhedron2VRep<T>::minX() const {
  assert(vertices_.size() > 0);
  // T min_x = vertices_[0].x;
  // for (std::size_t i = 1; i < vertices_.size(); i++) {
  //   if (min_x > vertices_[i].x) {
  //     min_x = vertices_[i].x;
  //   }
  // }
  // return min_x;

  return std::min_element(std::begin(vertices_), std::end(vertices_), [](const auto& a, const auto& b){return a.x < b.x;}) -> x;
}

template<typename T>
T Polyhedron2VRep<T>::maxX() const {
  assert(vertices_.size() > 0);
  // T max_x = vertices_[0].x;
  // for (std::size_t i = 1; i < vertices_.size(); i++) {
  //   if (max_x < vertices_[i].x) {
  //     max_x = vertices_[i].x;
  //   }
  // }
  // return max_x;

  return std::max_element(std::begin(vertices_), std::end(vertices_), [](const auto& a, const auto& b){return a.x < b.x;}) -> x;
}

template<typename T>
T Polyhedron2VRep<T>::minY() const {
  assert(vertices_.size() > 0);
  // T min_y = vertices_[0].y;
  // for (std::size_t i = 1; i < vertices_.size(); i++) {
  //   if (min_y > vertices_[i].y) {
  //     min_y = vertices_[i].y;
  //   }
  // }
  // return min_y;

  return std::min_element(std::begin(vertices_), std::end(vertices_), [](const auto& a, const auto& b){return a.y < b.y;}) -> y;
}

template<typename T>
T Polyhedron2VRep<T>::maxY() const {
  assert(vertices_.size() > 0);
  // T max_y = vertices_[0].y;
  // for (std::size_t i = 1; i < vertices_.size(); i++) {
  //   if (max_y < vertices_[i].y) {
  //     max_y = vertices_[i].y;
  //   }
  // }
  // return max_y;

  return std::max_element(std::begin(vertices_), std::end(vertices_), [](const auto& a, const auto& b){return a.y < b.y;}) -> y;
}

template<typename T>
std::pair<T,T>  Polyhedron2VRep<T>::minMaxX() const {
  assert(vertices_.size() > 0);
  const auto [min, max] = std::minmax_element(std::begin(vertices_), std::end(vertices_), [](const auto& a, const auto& b){return a.x < b.x;});
  return std::make_pair(min->x, max->x);
}

template<typename T>
std::pair<T,T>  Polyhedron2VRep<T>::minMaxY() const {
  assert(vertices_.size() > 0);
  const auto [min, max] = std::minmax_element(std::begin(vertices_), std::end(vertices_), [](const auto& a, const auto& b){return a.y < b.y;});
  return std::make_pair(min->y, max->y);
}

template<typename T>
std::vector<typename Polyhedron2VRep<T>::Vec2> const &Polyhedron2VRep<T>::getVertices() {
  convexHull();
  return vertices_;
}

template<typename T>
std::vector<typename Polyhedron2VRep<T>::Vec2> const &Polyhedron2VRep<T>::getRawVertices() const {
  return vertices_;
}

template<typename T>
bool Polyhedron2VRep<T>::empty() const {
  return vertices_.empty();
}

template<typename T>
void Polyhedron2VRep<T>::convexHull() {

  if (sorting_state_==sortedCCW || sorting_state_==sortedCCWBottomLeftFirst) {
    return;
  }
  // Andrew monotone chain
  // https://en.wikibooks.org/wiki/Algorithm_Implementation/Geometry/Convex_hull/Monotone_chain
  sortVerticesLeftToRight();
  removeDuplicateVec2();

  if (vertices_.size() < 3) {
    sorting_state_ = sortedCCW;
    return;
  }

  auto cross = [](const Vec2 &o, const Vec2 &a, const Vec2 &b) {
    return (a.x - o.x)*(b.y - o.y) - (a.y - o.y)*(b.x - o.x);
  };

  std::vector<Vec2> hull(2*vertices_.size());
  int k = 0;

  // Build lower hull
  for (int i = 0; i < vertices_.size(); ++i) {
    while (k >= 2 && cross(hull[k - 2], hull[k - 1], vertices_[i]) <= 0) {
      k--;
    }
    hull[k++] = vertices_[i];
  }

  // Build upper hull
  for (int i = vertices_.size() - 2, t = k + 1; i >= 0; i--) {
    while (k >= t && cross(hull[k - 2], hull[k - 1], vertices_[i]) <= 0) {
      k--;
    }
    hull[k++] = vertices_[i];
  }

  hull.resize(k - 1); // modified from originally version
  vertices_ = hull;
  sorting_state_ = sortedCCW;
}

template<typename T>
void Polyhedron2VRep<T>::simplifyVertices(const T &max_distance, const int &min_n_vertices_before, const int &min_n_vertices_after) {
  // simplify only if number of min_n_vertices not violated prior or after simplification
  assert(min_n_vertices_before > 0);
  assert(min_n_vertices_after > 0);
  assert(min_n_vertices_before >= min_n_vertices_after);
  // std::cout << "minbefore"<< min_n_vertices_before << std::endl;
  // std::cout << "minafter"<< min_n_vertices_after << std::endl;
  if (vertices_.size() <= min_n_vertices_before) {
    return;
  }
  const auto boost_poly = std::move(create_boost(*this));
  poly_type<T> simplified_poly;
  bg::simplify(boost_poly, simplified_poly, max_distance);

  assert(bg::is_valid(simplified_poly));
  // std::cout << bg::num_points(simplified_poly) << std::endl;
  // std::cout << vertices_.size() << std::endl;
  // std::cout << (min_n_vertices_after <= bg::num_points(simplified_poly) < vertices_.size() ) << std::endl;
  if (min_n_vertices_after <= bg::num_points(simplified_poly) < vertices_.size()) {
    updateVerticesWithBoostPoly(simplified_poly);
    // convexHull();
  }
}

template<typename T>
void Polyhedron2VRep<T>::sortVerticesLeftToRight() {
  if (sorting_state_==sortedLeftToRight) { return; }
  auto cmp = [](const Vec2 &a, const Vec2 &b) {
    if (a.x < b.x) { return true; };
    if (a.x > b.x) { return false; };
    if (a.y < b.y) { return true; };
    if (a.y > b.y) { return false; };
    return false;
  };

  std::sort(vertices_.begin(), vertices_.end(), cmp);
  assert(std::is_sorted(vertices_.begin(), vertices_.end(), cmp));
  sorting_state_ = sortedLeftToRight;
}

template<typename T>
void Polyhedron2VRep<T>::sortVerticesBottomLeftFirst() {
  if (sorting_state_==sortedCCWBottomLeftFirst) { return; }
  convexHull();

  // find bottom, left element
  std::size_t min_i = 0;
  for (std::size_t i = 1; i < vertices_.size(); i++) {
    if (vertices_[min_i].y > vertices_[i].y) {
      min_i = i;
    } else if (vertices_[min_i].y==vertices_[i].y) {
      if (vertices_[min_i].x > vertices_[i].x) {
        min_i = i;
      } else if (vertices_[min_i].x==vertices_[i].x) {
        std::cout << i << " " << vertices_[min_i].x << " " << vertices_[i].x << std::endl;

        assert(false);
      }
    }
  }

  // swap all elements
  std::vector<Vec2> vertices_swap;
  vertices_swap.resize(vertices_.size());
  for (std::size_t i = 0; i < vertices_.size(); i++) {
    vertices_swap[i] = getVec2Cycl(min_i + i);
  }
  vertices_ = vertices_swap;
  sorting_state_ = sortedCCWBottomLeftFirst;
}

// Removes an element if it predecessor is equal. The first element is compared
// with the last element. The meaning of the operation depends on how the
// vertex array is sorted.
template<typename T>
void Polyhedron2VRep<T>::removeDuplicateVec2() {
  this->removeDuplicateVec2_([]( const Vec2& a, const Vec2& b ) {return a.x == b.x && a.y == b.y;;});
}

// Removes an element if it predecessor is equal within a give tolerance. The first element is compared
// with the last element. The meaning of the operation depends on how the
// vertex array is sorted.
template<typename T>
void Polyhedron2VRep<T>::removeDuplicateVec2(const T& tolerance) {
  this->removeDuplicateVec2_([&tolerance](const Vec2 &a, const Vec2 &b) { return fabs(a.x - b.x) < tolerance && fabs(a.y - b.y) < tolerance; });
}

// Removes an element if it predecessor is equal which is evaluated using the Boolean predicate is_same.
// The first element is compared with the last element. The meaning of the operation depends on how the
// vertex array is sorted.
template<typename T>
void Polyhedron2VRep<T>::removeDuplicateVec2_(std::function<bool(const Vec2&, const Vec2&)> is_same) {
  auto last = std::unique(vertices_.begin(), vertices_.end(), is_same);
  vertices_.erase(last, vertices_.end());
  if (vertices_.size() > 1 && is_same(vertices_.front(), vertices_.back())) {
    vertices_.pop_back();
  };
}

// Removes an element if it predecessor is equal. The first element is compared
// with the last element. The meaning of the operation depends on how the
// vertex array is sorted.
template<typename T>
void Polyhedron2VRep<T>::removeDuplicateStartEnd(const T &tolerance) {
  auto compare_tol = [&tolerance](const Vec2 &a, const Vec2 &b) {
    return fabs(a.x - b.x) < tolerance &&
           fabs(a.y - b.y) < tolerance;
  };

  // auto last = std::unique(vertices_.begin(), vertices_.end(), compare_tol);
  // vertices_.erase(last, vertices_.end());
  if (vertices_.size() > 1 &&
        compare_tol(vertices_.back(), vertices_.front())) {
      vertices_.pop_back();
  }
}


template<typename T>
typename Polyhedron2VRep<T>::Vec2 const &Polyhedron2VRep<T>::getVec2Cycl(int i) const {
  assert(i >= 0);
  return vertices_[i%vertices_.size()];
}

template<typename T>
void Polyhedron2VRep<T>::updateVerticesWithBoostPoly(const poly_type<T> &boost_poly){
  vertices_.clear();
  vertices_.reserve(bg::num_points(boost_poly) - 1);
  std::for_each(
      bg::exterior_ring(boost_poly).begin(),
      bg::exterior_ring(boost_poly).end(),
          [this](auto &point) {
            vertices_.emplace_back(Vec2{bg::get<0>(point), bg::get<1>(point)});
          }
    );
}

template<typename T>
int Polyhedron2VRep<T>::angleLess(const Vec2 &v1, const Vec2 &v2) {
// TO BE REPLACED BY A GENERIC METHOD FOR ANY T
  double e1[2]{v1.x, v1.y};
  double e2[2]{v2.x, v2.y};

  double sgn1, sgn2, add1 = 1, add2 = 1;
  double c1 = e1[0]*e1[0]/(e1[0]*e1[0] + e1[1]*e1[1]);
  double c2 = e2[0]*e2[0]/(e2[0]*e2[0] + e2[1]*e2[1]);

  if (e1[0] < 0) {
    sgn1 = 1;
  } else {
    sgn1 = -1;
  }
  if (e1[1] < 0) {
    add1 = 3;
    sgn1 = sgn1*-1;
  } else {
    add1 = 1;
  }

  if (e2[0] < 0) {
    sgn2 = 1;
  } else {
    sgn2 = -1;
  }
  if (e2[1] < 0) {
    add2 = 3;
    sgn2 = sgn2*-1;
  } else {
    add2 = 1;
  }

  c1 = add1 + sgn1*c1;
  c2 = add2 + sgn2*c2;

  if (abs(c1-c2) < 1e-10){
    return 0;
  } else if (c1 < c2) {
    return -1;
  } else {
    return 1;
  }

}

template
class Polyhedron2VRep<double>;

}
