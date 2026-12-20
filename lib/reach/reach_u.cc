#include "reach_u.h"

namespace reach {

reach::Polyhedron2VRepPtr createReachU(double T, double a_max) {
  reach::Polyhedron2VRepPtr ret = std::make_shared<Polyhedron2VRep<double> >();

  // bounding box
  ret->addPoint(0.5*a_max*T*T + 0.5, a_max*T + 0.5);
  ret->addPoint(0.5*a_max*T*T + 0.5, -a_max*T - 0.5);
  ret->addPoint(-0.5*a_max*T*T - 0.5, a_max*T + 0.5);
  ret->addPoint(-0.5*a_max*T*T - 0.5, -a_max*T - 0.5);

  double gamma[3] = {0, 0.5, 1};
  int gamma_n = 3;
  double x_h, vx_h, dx_h, dvx_h, x_l, vx_l, dx_l, dvx_l, hs[3];
  for (int i = 0; i < gamma_n; i++) {
    x_h = a_max*T*T*(0.5 - 2*gamma[i] + gamma[i]*gamma[i]);
    vx_h = a_max*(1 - 2*gamma[i])*T;
    dx_h = a_max*T*T*(-2 + 2*gamma[i]);
    dvx_h = a_max*(-2)*T;

    x_l = -a_max*T*T*(0.5 - 2*gamma[i] + gamma[i]*gamma[i]);
    vx_l = -a_max*(1 - 2*gamma[i])*T;
    dx_l = -a_max*T*T*(-2 + 2*gamma[i]);
    dvx_l = -a_max*(-2)*T;

    hs[0] = dvx_l;
    hs[1] = -dx_l;
    hs[2] = dvx_l*x_l - dx_l*vx_l;
    ret->intersectHalfspace(hs[0], hs[1], hs[2]);

    hs[0] = dvx_h;
    hs[1] = -dx_h;
    hs[2] = dvx_h*x_h - dx_h*vx_h;
    ret->intersectHalfspace(hs[0], hs[1], hs[2]);
  }

  return ret;
}

reach::Polyhedron2VRepPtr createReachU(double T, double a_min, double a_max) {
  reach::Polyhedron2VRepPtr ret = std::make_shared<Polyhedron2VRep<double> >();

  // bounding box
  ret->addPoint(0.5*a_max*T*T + 0.5, a_max*T + 0.5); // gamma = 0, (x_h, vx_h)
  ret->addPoint(0.5*a_max*T*T + 0.5, a_min*T - 0.5); // gamma = 0, (x_h, vx_l)
  ret->addPoint(0.5*a_min*T*T - 0.5, a_max*T + 0.5); // gamma = 0, (x_l, vx_h)
  ret->addPoint(0.5*a_min*T*T - 0.5, a_min*T - 0.5); // gamma = 0, (x_l, vx_l)

  double gamma[3] = {0, 0.5, 1};
  int gamma_n = 3;
  double x_h, vx_h, dx_h, dvx_h, x_l, vx_l, dx_l, dvx_l, hs[3];
  for (int i = 0; i < gamma_n; i++) {
    x_h = a_max*T*T*(0.5 - gamma[i] + 0.5*gamma[i]*gamma[i]) +
        a_min*T*T*(gamma[i] - 0.5*gamma[i]*gamma[i]);
    vx_h = a_min*gamma[i]*T + a_max*(1 - gamma[i])*T;
    dx_h = a_max*T*T*(-1 + gamma[i]) + a_min*T*T*(1 - gamma[i]);
    dvx_h = a_min*T - a_max*T;

    x_l = a_min*T*T*(0.5 - gamma[i] + 0.5*gamma[i]*gamma[i]) +
        a_max*T*T*(gamma[i] - 0.5*gamma[i]*gamma[i]);
    vx_l = a_max*gamma[i]*T + a_min*(1 - gamma[i])*T;
    dx_l = a_min*T*T*(-1 + gamma[i]) + a_max*T*T*(1 - gamma[i]);
    dvx_l = a_max*T - a_min*T;

    hs[0] = dvx_l;
    hs[1] = -dx_l;
    hs[2] = dvx_l*x_l - dx_l*vx_l;
    ret->intersectHalfspace(hs[0], hs[1], hs[2]);

    hs[0] = dvx_h;
    hs[1] = -dx_h;
    hs[2] = dvx_h*x_h - dx_h*vx_h;
    ret->intersectHalfspace(hs[0], hs[1], hs[2]);
  }

  return ret;
}
}
