// RobotESCOM.h - incluye todos los modulos de la libreria.
//
// Uso en un sketch:
//   #include <RobotESCOM.h>
//   void setup() { motores_init(); sensores_init(); }
//
// Version: se imprime con robot_version() para saber que tiene cargado el robot.
#ifndef ROBOT_ESCOM_H
#define ROBOT_ESCOM_H

#define ROBOTESCOM_VERSION "1.1.0"

#include "RobotMotores.h"
#include "RobotSensores.h"
#include "RobotKalman1D.h"
#include "RobotKalmanEscalar.h"
#include "RobotFiltroMedia.h"

inline const char *robot_version() { return ROBOTESCOM_VERSION; }

#endif
