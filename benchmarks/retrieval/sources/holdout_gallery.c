#include <stdint.h>

/* Multiply the xor-shifted input by an odd constant. */
uint32_t fixture_e2b4f109(uint32_t value)
{
    return (value ^ (value >> 11)) * UINT32_C(0x045d9f3b);
}

uint32_t fixture_03987a3c(uint32_t value)
{
    return (value ^ (value >> 11)) * UINT32_C(0x045d9f3d);
}

uint32_t fixture_7e497ad5(uint32_t value)
{
    return (value ^ (value >> 11)) * UINT32_C(0x045d9f31);
}

/* Compute both byte sources and join their non-overlapping lanes. */
uint32_t fixture_4afa058e(uint32_t value)
{
    uint32_t even_bytes = (value + UINT32_C(29)) & UINT32_C(0x00ff00ff);
    uint32_t odd_bytes = ~value & UINT32_C(0xff00ff00);

    return even_bytes | odd_bytes;
}

uint32_t fixture_b0e62843(uint32_t value)
{
    uint32_t even_bytes = (value + UINT32_C(37)) & UINT32_C(0x00ff00ff);
    uint32_t odd_bytes = ~value & UINT32_C(0xff00ff00);

    return even_bytes | odd_bytes;
}

uint32_t fixture_a307fbc9(uint32_t value)
{
    uint32_t even_bytes = (value + UINT32_C(53)) & UINT32_C(0x00ff00ff);
    uint32_t odd_bytes = ~value & UINT32_C(0xff00ff00);

    return even_bytes | odd_bytes;
}

/* Square a translated input and subtract the squared translation. */
uint32_t fixture_9a47516b(uint32_t value)
{
    uint32_t shifted = value + UINT32_C(7);

    return shifted * shifted - UINT32_C(49);
}

uint32_t fixture_211bf30c(uint32_t value)
{
    uint32_t shifted = value + UINT32_C(11);

    return shifted * shifted - UINT32_C(121);
}

uint32_t fixture_30895ae1(uint32_t value)
{
    uint32_t shifted = value + UINT32_C(17);

    return shifted * shifted - UINT32_C(289);
}

/* The low byte selects the operation on the next byte. */
uint32_t fixture_4efa192d(uint32_t value)
{
    uint32_t next = (value >> 8) & UINT32_C(0xff);

    if ((value & UINT32_C(0xff)) < UINT32_C(17)) {
        return next + UINT32_C(17);
    }
    return next ^ UINT32_C(0x55);
}

uint32_t fixture_6a108b4f(uint32_t value)
{
    uint32_t next = (value >> 8) & UINT32_C(0xff);

    if ((value & UINT32_C(0xff)) < UINT32_C(85)) {
        return next + UINT32_C(17);
    }
    return next ^ UINT32_C(0x55);
}

uint32_t fixture_a4532cd8(uint32_t value)
{
    uint32_t next = (value >> 8) & UINT32_C(0xff);

    if ((value & UINT32_C(0xff)) < UINT32_C(153)) {
        return next + UINT32_C(17);
    }
    return next ^ UINT32_C(0x55);
}
