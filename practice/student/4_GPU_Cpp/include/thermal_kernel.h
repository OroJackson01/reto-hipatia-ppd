#ifndef THERMAL_KERNEL_H
#define THERMAL_KERNEL_H

#include "hipatia_types.h"

// Solver térmico anual mantenido en CPU OpenMP para evitar overhead PCIe en las 8.761 iteraciones horarias
int run_thermal_model_c(const ThermalInputsPlanar* in, ThermalOutputsPlanar* out);

#endif // THERMAL_KERNEL_H
