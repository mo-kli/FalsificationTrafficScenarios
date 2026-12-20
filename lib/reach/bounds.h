#pragma once

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <tuple>
#include <vector>

using Edge = std::tuple<int, int, double>;

// Vertex zero is the origin. Keep each lower-bound path in its original
// direction: reversing the sum can change decisions at touching intervals.
inline std::vector<std::pair<double, double>> actor_bounds(
    std::vector<Edge> edges, const std::vector<std::tuple<int, double, double>>& intervals) {
  edges.reserve(edges.size() + 2 * intervals.size());
  for (const auto& [actor, lo, hi] : intervals) {
    edges.emplace_back(0, actor, hi);
    edges.emplace_back(actor, 0, -lo);
  }
  int last = 0;
  for (const auto& [u, v, weight] : edges) {
    if (u < 0 || v < 0) throw std::invalid_argument("Negative actor index");
    last = std::max({last, u, v});
  }
  std::stable_sort(edges.begin(), edges.end(), [](const Edge& a, const Edge& b) {
    return std::get<0>(a) < std::get<0>(b);
  });
  std::vector<double> dist(static_cast<size_t>(last) + 1);
  auto relax = [&](int source) {
    std::fill(dist.begin(), dist.end(), std::numeric_limits<double>::infinity());
    dist[source] = 0.;
    for (size_t pass = 0; pass < dist.size(); ++pass) {
      bool changed = false;
      for (const auto& [u, v, weight] : edges) {
        const double candidate = dist[u] + weight;
        if (candidate < dist[v]) {
          dist[v] = candidate;
          changed = true;
        }
      }
      if (!changed) break;
    }
  };
  relax(0);
  const auto upper = dist;
  std::vector<std::pair<double, double>> result;
  result.reserve(intervals.size());
  for (const auto& interval : intervals) {
    int actor = std::get<0>(interval);
    relax(actor);
    result.emplace_back(-dist[0], upper[actor]);
  }
  return result;
}
