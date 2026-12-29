#include <stdint.h>

/* Multiply directly and add the constant in unsigned arithmetic. */
uint32_t fixture_f6a4b28d(uint32_t value)
{
    return value * UINT32_C(13) + UINT32_C(19);
}

uint32_t fixture_81b0e543(uint32_t value)
{
    return value * UINT32_C(13) + UINT32_C(31);
}

/* Fold adjacent nibbles before taking the low byte of the result. */
uint32_t fixture_210acd98(uint32_t value)
{
    uint32_t fold = value ^ (value >> 4);

    return (fold & UINT32_C(0xff)) ^ UINT32_C(0x35);
}

uint32_t fixture_c7a591d3(uint32_t value)
{
    uint32_t fold = value ^ (value >> 4);

    return (fold & UINT32_C(0xff)) ^ UINT32_C(0x3d);
}
