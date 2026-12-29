#include <stdint.h>

/* Form thirteen times the input as four triples plus the input. */
uint32_t fixture_195cae73(uint32_t value)
{
    uint32_t triple = (value << 1) + value;

    return (triple << 2) + (value + UINT32_C(19));
}

uint32_t fixture_bac894f1(uint32_t value)
{
    uint32_t triple = (value << 1) + value;

    return (triple << 2) + (value + UINT32_C(31));
}

/* Extract the overlapping bytes first and mix the constant into the low byte. */
uint32_t fixture_96c3bb15(uint32_t value)
{
    uint32_t low = (value & UINT32_C(0xff)) ^ UINT32_C(0x35);
    uint32_t middle = (value & UINT32_C(0xff0)) >> 4;

    return low ^ middle;
}

uint32_t fixture_eff526ca(uint32_t value)
{
    uint32_t low = (value & UINT32_C(0xff)) ^ UINT32_C(0x3d);
    uint32_t middle = (value & UINT32_C(0xff0)) >> 4;

    return low ^ middle;
}
