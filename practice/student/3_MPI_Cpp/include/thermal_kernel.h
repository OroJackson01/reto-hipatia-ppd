#ifndef THERMAL_KERNEL_H
#define THERMAL_KERNEL_H

#include "hipatia_types.h"

// Función secuencial de alto rendimiento para simulación térmica anual
int run_thermal_model_c(const ThermalInputsPlanar* in, ThermalOutputsPlanar* out);

#endif // THERMAL_KERNEL_H
