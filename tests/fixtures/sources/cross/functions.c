/*
 * Small integer functions with results that expose architecture details.
 *
 * Every tested function takes and returns 32-bit values, so one test harness
 * can call all of them.  Wider types appear inside the functions and in the
 * calls between them.
 */

#include "functions.h"

/* The compiler must keep these calls, because the calls are what is tested. */
#define NOINLINE __attribute__((noinline))

/* A packed structure is the only way to ask for an unaligned load in C. */
struct __attribute__((packed)) unaligned_word {
    uint32_t value;
};

struct record {
    uint8_t tag;
    int8_t delta;
    uint16_t count;
    uint32_t total;
    int16_t bias;
    uint64_t wide;
};

struct pair {
    uint32_t first;
    uint32_t second;
    uint32_t third;
};

typedef uint32_t (*operation)(uint32_t, uint32_t);

static uint64_t join(uint32_t high, uint32_t low)
{
    return ((uint64_t)high << 32) | low;
}

/* Combine both halves, so that an error in either one changes the result. */
static NOINLINE uint32_t fold(uint64_t value)
{
    uint32_t high = (uint32_t)(value >> 32);
    uint32_t low = (uint32_t)value;

    return (high * 31u) ^ low;
}

/* ---- Shifts and rotates ------------------------------------------------ */

uint32_t shift_left(uint32_t a, uint32_t b)
{
    return a << (b & 31u);
}

uint32_t shift_right(uint32_t a, uint32_t b)
{
    return a >> (b & 31u);
}

uint32_t shift_right_signed(uint32_t a, uint32_t b)
{
    return (uint32_t)((int32_t)a >> (b & 31u));
}

uint32_t rotate_left(uint32_t a, uint32_t b)
{
    return (a << (b & 31u)) | (a >> ((32u - b) & 31u));
}

uint32_t rotate_right(uint32_t a, uint32_t b)
{
    uint32_t variable = (a >> (b & 31u)) | (a << ((32u - b) & 31u));
    uint32_t constant = (a >> 13) | (a << 19);

    return variable + constant;
}

uint32_t shift_left_64(uint32_t a, uint32_t b, uint32_t c)
{
    return fold(join(a, b) << (c & 63u));
}

uint32_t shift_right_64(uint32_t a, uint32_t b, uint32_t c)
{
    return fold(join(a, b) >> (c & 63u));
}

uint32_t shift_right_signed_64(uint32_t a, uint32_t b, uint32_t c)
{
    return fold((uint64_t)((int64_t)join(a, b) >> (c & 63u)));
}

/* ---- Multiplication and division --------------------------------------- */

uint32_t multiply_low(uint32_t a, uint32_t b)
{
    return a * b;
}

uint32_t multiply_high(uint32_t a, uint32_t b)
{
    return (uint32_t)(((uint64_t)a * b) >> 32);
}

uint32_t multiply_high_signed(uint32_t a, uint32_t b)
{
    int64_t product = (int64_t)(int32_t)a * (int32_t)b;

    return (uint32_t)((uint64_t)product >> 32);
}

uint32_t divide(uint32_t a, uint32_t b)
{
    if (b == 0) {
        return 0xffffffffu;
    }
    return a / b;
}

/* Signed division has two undefined cases: zero, and the smallest value by -1. */
static int is_undefined(uint32_t a, uint32_t b)
{
    return b == 0 || (a == 0x80000000u && b == 0xffffffffu);
}

uint32_t divide_signed(uint32_t a, uint32_t b)
{
    if (is_undefined(a, b)) {
        return 0x7fffffffu;
    }
    return (uint32_t)((int32_t)a / (int32_t)b);
}

uint32_t remainder_unsigned(uint32_t a, uint32_t b)
{
    if (b == 0) {
        return a;
    }
    return a % b;
}

uint32_t remainder_signed(uint32_t a, uint32_t b)
{
    if (is_undefined(a, b)) {
        return 0;
    }
    return (uint32_t)((int32_t)a % (int32_t)b);
}

uint32_t divide_by_constants(uint32_t a)
{
    uint32_t tenth = a / 10u;
    uint32_t seventh = (uint32_t)((int32_t)a / -7);
    uint32_t eighth = (uint32_t)((int32_t)a / 8);

    return tenth ^ (seventh * 3u) ^ (eighth * 5u) ^ (a % 1000u);
}

/* ---- 64-bit arithmetic ------------------------------------------------- */

uint32_t add_64(uint32_t a, uint32_t b, uint32_t c, uint32_t d)
{
    return fold(join(a, b) + join(c, d));
}

uint32_t subtract_64(uint32_t a, uint32_t b, uint32_t c, uint32_t d)
{
    return fold(join(a, b) - join(c, d));
}

uint32_t multiply_64(uint32_t a, uint32_t b, uint32_t c, uint32_t d)
{
    return fold(join(a, b) * join(c, d));
}

uint32_t compare_64(uint32_t a, uint32_t b, uint32_t c, uint32_t d)
{
    uint64_t left = join(a, b);
    uint64_t right = join(c, d);
    uint32_t result = 0;

    if (left < right) {
        result |= 1u;
    }
    if (left == right) {
        result |= 2u;
    }
    if ((int64_t)left < (int64_t)right) {
        result |= 4u;
    }
    if ((int64_t)left >= (int64_t)right) {
        result |= 8u;
    }
    if (left > right) {
        result |= 16u;
    }
    return result;
}

uint32_t negate_64(uint32_t a, uint32_t b)
{
    return fold(0u - join(a, b));
}

/* Long division by shifting and subtracting, without a runtime library. */
static NOINLINE uint64_t long_division(uint64_t dividend, uint32_t divisor)
{
    uint64_t quotient = 0;
    uint64_t rest = 0;
    int bit;

    for (bit = 63; bit >= 0; bit--) {
        rest = (rest << 1) | ((dividend >> bit) & 1u);
        if (rest >= divisor) {
            rest -= divisor;
            quotient |= (uint64_t)1 << bit;
        }
    }
    return quotient + rest;
}

uint32_t divide_64(uint32_t a, uint32_t b, uint32_t c)
{
    return fold(long_division(join(a, b), c | 1u));
}

/* ---- Extension and byte swaps ------------------------------------------ */

uint32_t extend_signed(uint32_t a, uint32_t b)
{
    int32_t byte = (int8_t)a;
    int32_t half = (int16_t)b;

    return (uint32_t)byte + ((uint32_t)half << 1);
}

uint32_t extend_unsigned(uint32_t a, uint32_t b)
{
    uint32_t byte = (uint8_t)a;
    uint32_t half = (uint16_t)b;

    return byte * 3u + half;
}

uint32_t extend_to_64(uint32_t a, uint32_t b)
{
    int64_t with_sign = (int32_t)a;
    uint64_t without_sign = b;

    return fold((uint64_t)with_sign + without_sign);
}

uint32_t swap_bytes(uint32_t a, uint32_t b)
{
    uint32_t word = (a << 24) | ((a & 0xff00u) << 8) | ((a >> 8) & 0xff00u) | (a >> 24);
    uint16_t half = (uint16_t)((b << 8) | ((b >> 8) & 0xffu));

    return word + half;
}

uint32_t swap_bytes_64(uint32_t a, uint32_t b)
{
    uint64_t value = join(a, b);
    uint64_t swapped = 0;
    int index;

    for (index = 0; index < 8; index++) {
        swapped = (swapped << 8) | (value & 0xffu);
        value >>= 8;
    }
    return fold(swapped);
}

/* ---- Memory ------------------------------------------------------------ */

/* The result depends on the byte order of the target. */
uint32_t mixed_width_memory(uint32_t a, uint32_t b)
{
    volatile union {
        uint32_t words[2];
        uint16_t halves[4];
        uint8_t bytes[8];
    } memory;
    uint32_t result;

    memory.words[0] = a;
    memory.words[1] = b;
    result = memory.bytes[0];
    result = result * 7u + memory.halves[1];
    result = result * 7u + memory.bytes[6];
    memory.bytes[5] = (uint8_t)(a >> 4);
    memory.halves[0] = (uint16_t)b;
    result = result * 7u + memory.words[0];
    result = result * 7u + memory.words[1];
    return result;
}

static NOINLINE uint32_t load_unaligned(const uint8_t *address)
{
    const struct unaligned_word *word = (const struct unaligned_word *)address;

    return word->value;
}

static NOINLINE void store_unaligned(uint8_t *address, uint32_t value)
{
    struct unaligned_word *word = (struct unaligned_word *)address;

    word->value = value;
}

uint32_t unaligned_memory(uint32_t a, uint32_t b, uint32_t c)
{
    uint8_t buffer[12];
    uint32_t index;

    for (index = 0; index < 12u; index++) {
        buffer[index] = (uint8_t)(a + index * b);
    }
    store_unaligned(&buffer[1u + (c & 3u)], a);
    return load_unaligned(&buffer[2]) + load_unaligned(&buffer[5]);
}

/* ---- Comparisons ------------------------------------------------------- */

uint32_t compare_signed(uint32_t a, uint32_t b)
{
    int32_t left = (int32_t)a;
    int32_t right = (int32_t)b;
    uint32_t result = (uint32_t)(left < right);

    result |= (uint32_t)(left <= right) << 1;
    result |= (uint32_t)(left > right) << 2;
    result |= (uint32_t)(left >= right) << 3;
    result |= (uint32_t)(left == right) << 4;
    result |= (uint32_t)(left != 0) << 5;
    result |= (uint32_t)(right < 0) << 6;
    return result;
}

uint32_t compare_unsigned(uint32_t a, uint32_t b)
{
    uint32_t result = (uint32_t)(a < b);

    result |= (uint32_t)(a <= b) << 1;
    result |= (uint32_t)(a > b) << 2;
    result |= (uint32_t)(a >= b) << 3;
    result |= (uint32_t)(a != b) << 4;
    result |= (uint32_t)(b == 0) << 5;
    result |= (uint32_t)(a > 1000u) << 6;
    return result;
}

uint32_t clamp(uint32_t a, uint32_t b, uint32_t c)
{
    int32_t value = (int32_t)a;
    int32_t low = (int32_t)b;
    int32_t high = (int32_t)c;

    if (low > high) {
        int32_t swap = low;

        low = high;
        high = swap;
    }
    if (value < low) {
        return (uint32_t)low;
    }
    if (value > high) {
        return (uint32_t)high;
    }
    return (uint32_t)value;
}

/* ---- Control flow ------------------------------------------------------ */

/* The cases are dense, so the compiler builds a jump table. */
uint32_t dispatch(uint32_t a, uint32_t b, uint32_t c)
{
    uint32_t result = b;

    switch (a % 11u) {
    case 0:
        result = b + c;
        break;
    case 1:
        result = b - c;
        break;
    case 2:
        result = b * c;
        break;
    case 3:
        result = b & c;
        break;
    case 4:
        result = b | c;
        break;
    case 5:
        result = b ^ c;
        break;
    case 6:
        result = ~b;
        break;
    case 7:
        result = b << 3;
        break;
    case 8:
        result = (c >> 5) + 9u;
        break;
    default:
        result ^= 0x5a5a5a5au;
        break;
    }
    return result + 1u;
}

uint32_t count_bits(uint32_t a)
{
    uint32_t count = 0;

    while (a != 0) {
        a &= a - 1u;
        count++;
    }
    return count;
}

/* The builtin selects the count-leading-zeros instruction where one exists. */
uint32_t leading_zeros(uint32_t a)
{
    if (a == 0) {
        return 32u;
    }
    return (uint32_t)__builtin_clz(a);
}

uint32_t greatest_divisor(uint32_t a, uint32_t b)
{
    a &= 0xffffu;
    b &= 0xffffu;
    while (b != 0) {
        uint32_t rest = a % b;

        a = b;
        b = rest;
    }
    return a;
}

uint32_t nested_loops(uint32_t a, uint32_t b)
{
    uint32_t grid[3][4];
    uint32_t total = 0;
    uint32_t row;
    uint32_t column;

    for (row = 0; row < 3u; row++) {
        for (column = 0; column < 4u; column++) {
            grid[row][column] = a * row + (b ^ column);
        }
    }
    for (column = 0; column < 4u; column++) {
        for (row = 0; row < 3u; row++) {
            total = total * 5u + grid[row][column];
        }
    }
    return total;
}

/* ---- Calls ------------------------------------------------------------- */

static NOINLINE uint32_t tree_sum(uint32_t depth, uint32_t value)
{
    if (depth == 0) {
        return value;
    }
    return tree_sum(depth - 1u, value + 1u) * 3u + tree_sum(depth - 1u, value ^ depth);
}

uint32_t recursive_sum(uint32_t a)
{
    return tree_sum(a & 3u, a);
}

static uint32_t operation_add(uint32_t a, uint32_t b)
{
    return a + b;
}

static uint32_t operation_subtract(uint32_t a, uint32_t b)
{
    return a - b;
}

static uint32_t operation_mix(uint32_t a, uint32_t b)
{
    return (a ^ b) * 9u;
}

static uint32_t operation_low(uint32_t a, uint32_t b)
{
    return (a & 0xffffu) | (b << 16);
}

static const operation operations[4] = {
    operation_add,
    operation_subtract,
    operation_mix,
    operation_low,
};

uint32_t call_through_table(uint32_t a, uint32_t b, uint32_t c)
{
    return operations[c & 3u](a, b) + 1u;
}

/* The later arguments do not fit in registers on any target. */
static NOINLINE uint32_t take_many(uint32_t a, uint8_t b, int16_t c, uint64_t d, uint32_t e,
                                   int8_t f, uint32_t g, uint64_t h, uint32_t i, int16_t j,
                                   uint32_t k, uint8_t l)
{
    uint32_t result = a;

    result = result * 3u + b;
    result = result * 3u + (uint32_t)(int32_t)c;
    result = result * 3u + (uint32_t)(d >> 32);
    result = result * 3u + (uint32_t)d;
    result = result * 3u + e;
    result = result * 3u + (uint32_t)(int32_t)f;
    result = result * 3u + g;
    result = result * 3u + (uint32_t)(h >> 32);
    result = result * 3u + (uint32_t)h;
    result = result * 3u + i;
    result = result * 3u + (uint32_t)(int32_t)j;
    result = result * 3u + k;
    result = result * 3u + l;
    return result;
}

uint32_t many_arguments(uint32_t a, uint32_t b)
{
    uint32_t result = take_many(a, (uint8_t)b, (int16_t)a, join(b, a), a + 1u, (int8_t)(b >> 8),
                                b + 2u, join(a, b), a ^ b, (int16_t)(b >> 4), a - b,
                                (uint8_t)(a >> 24));

    return result ^ 0x1234u;
}

static NOINLINE void fill_record(struct record *record, uint32_t a, uint32_t b)
{
    record->tag = (uint8_t)a;
    record->delta = (int8_t)(a >> 8);
    record->count = (uint16_t)b;
    record->total = a * 5u;
    record->bias = (int16_t)(b >> 8);
    record->wide = join(b, a);
}

/* A structure of this size is returned through memory. */
static NOINLINE struct pair summarize(const struct record *record)
{
    struct pair result;

    result.first = record->tag + (uint32_t)(int32_t)record->delta;
    result.second = record->count * record->total;
    result.third = (uint32_t)(int32_t)record->bias + fold(record->wide);
    return result;
}

uint32_t record_access(uint32_t a, uint32_t b, uint32_t c)
{
    struct record records[3];
    struct pair summary;
    uint32_t index;

    for (index = 0; index < 3u; index++) {
        fill_record(&records[index], a + index, b ^ index);
    }
    summary = summarize(&records[c % 3u]);
    return summary.first + summary.second * 3u + summary.third * 5u;
}

/* One variable is initialized and the other one starts as zero. */
static uint32_t initialized = 0x01020304u;
static uint32_t history[4];

uint32_t global_state(uint32_t a, uint32_t b)
{
    uint32_t result = initialized;

    history[a & 3u] = b;
    history[(a + 1u) & 3u] = a;
    initialized = a ^ b;
    result += history[a & 3u] * 3u + history[(a + 1u) & 3u] + initialized;

    /* Restore the first value, so that every call gives the same result. */
    initialized = 0x01020304u;
    return result;
}

static const uint32_t checksum_table[16] = {
    0x00000000u, 0x1db71064u, 0x3b6e20c8u, 0x26d930acu, 0x76dc4190u, 0x6b6b51f4u,
    0x4db26158u, 0x5005713cu, 0xedb88320u, 0xf00f9344u, 0xd6d6a3e8u, 0xcb61b38cu,
    0x9b64c2b0u, 0x86d3d2d4u, 0xa00ae278u, 0xbdbdf21cu,
};

/* CRC-32 of the eight argument bytes, least significant byte first. */
uint32_t checksum(uint32_t a, uint32_t b)
{
    uint8_t message[8];
    uint32_t crc = 0xffffffffu;
    uint32_t index;

    for (index = 0; index < 4u; index++) {
        message[index] = (uint8_t)(a >> (index * 8u));
        message[index + 4u] = (uint8_t)(b >> (index * 8u));
    }
    for (index = 0; index < 8u; index++) {
        crc ^= message[index];
        crc = (crc >> 4) ^ checksum_table[crc & 15u];
        crc = (crc >> 4) ^ checksum_table[crc & 15u];
    }
    return ~crc;
}

static NOINLINE uint32_t finish(uint32_t a, uint32_t b)
{
    return (a >> 3) + b * 7u;
}

/* An optimizing compiler ends this function with a jump instead of a call. */
uint32_t tail_call(uint32_t a, uint32_t b)
{
    return finish(b + 1u, a ^ 0xffu);
}
