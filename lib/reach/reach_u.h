#ifndef REACHU_H_
#define REACHU_H_

#include "polyhedron2vrep.h"

namespace reach {

reach::Polyhedron2VRepPtr createReachU(double T, double a_max);
reach::Polyhedron2VRepPtr createReachU(double T, double a_min, double a_max);

}

#endif
