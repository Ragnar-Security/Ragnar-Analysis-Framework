#include <stdint.h>

/* Mix the shifted input into its disjoint high and low bit groups. */
uint32_t fixture_183541fa(uint32_t value)
{
    uint32_t low = value & UINT32_C(0x000007ff);
    uint32_t high = value & UINT32_C(0xfffff800);

    return ((value >> 11) ^ low ^ high) * UINT32_C(0x045d9f3b);
}

uint32_t fixture_ca11f093(uint32_t value)
{
    uint32_t low = value & UINT32_C(0x000007ff);
    uint32_t high = value & UINT32_C(0xfffff800);

    return ((value >> 11) ^ low ^ high) * UINT32_C(0x045d9f3d);
}

uint32_t fixture_14cb0da6(uint32_t value)
{
    uint32_t low = value & UINT32_C(0x000007ff);
    uint32_t high = value & UINT32_C(0xfffff800);

    return ((value >> 11) ^ low ^ high) * UINT32_C(0x045d9f31);
}

/* Start with the complement and patch the selected lanes with an XOR delta. */
uint32_t fixture_e93b7621(uint32_t value)
{
    uint32_t base = ~value;
    uint32_t delta = base ^ (value + UINT32_C(29));

    return base ^ (delta & UINT32_C(0x00ff00ff));
}

uint32_t fixture_c231ba7f(uint32_t value)
{
    uint32_t base = ~value;
    uint32_t delta = base ^ (value + UINT32_C(37));

    return base ^ (delta & UINT32_C(0x00ff00ff));
}

uint32_t fixture_48bf27a0(uint32_t value)
{
    uint32_t base = ~value;
    uint32_t delta = base ^ (value + UINT32_C(53));

    return base ^ (delta & UINT32_C(0x00ff00ff));
}

/* Use the factored difference of squares: x multiplied by x plus twice the offset. */
uint32_t fixture_3582dd4b(uint32_t value)
{
    return (value + UINT32_C(14)) * value;
}

uint32_t fixture_3a1792b8(uint32_t value)
{
    return (value + UINT32_C(22)) * value;
}

uint32_t fixture_6b4f912c(uint32_t value)
{
    return (value + UINT32_C(34)) * value;
}

/* Expand the comparison to a word mask and select between two candidates. */
uint32_t fixture_7bb03e49(uint32_t value)
{
    uint32_t data = (value & UINT32_C(0xff00)) >> 8;
    uint32_t lower = (value & UINT32_C(0xff)) < UINT32_C(17);
    uint32_t mask = UINT32_C(0) - lower;

    return ((data + UINT32_C(17)) & mask) | ((data ^ UINT32_C(0x55)) & ~mask);
}

uint32_t fixture_978f0d26(uint32_t value)
{
    uint32_t data = (value & UINT32_C(0xff00)) >> 8;
    uint32_t lower = (value & UINT32_C(0xff)) < UINT32_C(85);
    uint32_t mask = UINT32_C(0) - lower;

    return ((data + UINT32_C(17)) & mask) | ((data ^ UINT32_C(0x55)) & ~mask);
}

uint32_t fixture_53cf60de(uint32_t value)
{
    uint32_t data = (value & UINT32_C(0xff00)) >> 8;
    uint32_t lower = (value & UINT32_C(0xff)) < UINT32_C(153);
    uint32_t mask = UINT32_C(0) - lower;

    return ((data + UINT32_C(17)) & mask) | ((data ^ UINT32_C(0x55)) & ~mask);
}
