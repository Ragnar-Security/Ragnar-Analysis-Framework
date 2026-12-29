#ifndef FUNCTIONS_H
#define FUNCTIONS_H

#include <stdint.h>

/* Argument lists for the function counts that functions.def uses. */
#define PARAMETERS_1 (uint32_t a)
#define PARAMETERS_2 (uint32_t a, uint32_t b)
#define PARAMETERS_3 (uint32_t a, uint32_t b, uint32_t c)
#define PARAMETERS_4 (uint32_t a, uint32_t b, uint32_t c, uint32_t d)

#define FUNCTION(count, name) uint32_t name PARAMETERS_##count;
#include "functions.def"
#undef FUNCTION

#endif
