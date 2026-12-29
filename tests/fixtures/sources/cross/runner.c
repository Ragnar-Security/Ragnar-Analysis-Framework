/*
 * Runs the tested functions under QEMU user mode.
 *
 * Standard input holds records of five 32-bit big-endian numbers: the position
 * of a function in functions.def, and four arguments.  For every record the
 * program writes the 32-bit big-endian result to standard output.
 */

#include "functions.h"

typedef uint32_t (*function_1) PARAMETERS_1;
typedef uint32_t (*function_2) PARAMETERS_2;
typedef uint32_t (*function_3) PARAMETERS_3;
typedef uint32_t (*function_4) PARAMETERS_4;

struct entry {
    uint32_t count;
    union {
        function_1 with_1;
        function_2 with_2;
        function_3 with_3;
        function_4 with_4;
    } function;
};

#define FUNCTION(count, name) {count, {.with_##count = name}},
static const struct entry entries[] = {
#include "functions.def"
};
#undef FUNCTION

#if defined(__aarch64__)
#define SYSCALL_READ 63
#define SYSCALL_WRITE 64
#define SYSCALL_EXIT 93
#elif defined(__x86_64__)
#define SYSCALL_READ 0
#define SYSCALL_WRITE 1
#define SYSCALL_EXIT 60
#elif defined(__mips64)
#define SYSCALL_READ 5000
#define SYSCALL_WRITE 5001
#define SYSCALL_EXIT 5058
#elif defined(__mips__)
#define SYSCALL_READ 4003
#define SYSCALL_WRITE 4004
#define SYSCALL_EXIT 4001
#else
#define SYSCALL_READ 3
#define SYSCALL_WRITE 4
#define SYSCALL_EXIT 1
#endif

/* System calls need inline assembly, because there is no C library here. */
static long system_call(long number, long first, void *second, long third)
{
#if defined(__aarch64__)
    register long x8 __asm__("x8") = number;
    register long x0 __asm__("x0") = first;
    register void *x1 __asm__("x1") = second;
    register long x2 __asm__("x2") = third;

    __asm__ volatile("svc #0" : "+r"(x0) : "r"(x8), "r"(x1), "r"(x2) : "memory");
    return x0;
#elif defined(__x86_64__)
    long result;

    __asm__ volatile("syscall" : "=a"(result) : "a"(number), "D"(first), "S"(second), "d"(third)
                     : "rcx", "r11", "memory");
    return result;
#elif defined(__i386__)
    long result;

    __asm__ volatile("int $0x80" : "=a"(result) : "a"(number), "b"(first), "c"(second), "d"(third)
                     : "memory");
    return result;
#elif defined(__arm__)
    /* Thumb code uses r7 as the frame pointer, so it is saved around the call. */
    register long r0 __asm__("r0") = first;
    register void *r1 __asm__("r1") = second;
    register long r2 __asm__("r2") = third;
    register long r3 __asm__("r3") = number;

    __asm__ volatile("mov r12, r7\n\tmov r7, r3\n\tsvc #0\n\tmov r7, r12"
                     : "+r"(r0) : "r"(r1), "r"(r2), "r"(r3) : "r12", "memory");
    return r0;
#elif defined(__mips__)
    register long v0 __asm__("$2") = number;
    register long a0 __asm__("$4") = first;
    register void *a1 __asm__("$5") = second;
    register long a2 __asm__("$6") = third;

    __asm__ volatile("syscall" : "+r"(v0) : "r"(a0), "r"(a1), "r"(a2)
                     : "$1", "$3", "$7", "$8", "$9", "$10", "$11", "$12", "$13", "$14", "$15",
                       "$24", "$25", "memory");
    return v0;
#elif defined(__powerpc__)
    register long r0 __asm__("r0") = number;
    register long r3 __asm__("r3") = first;
    register void *r4 __asm__("r4") = second;
    register long r5 __asm__("r5") = third;

    __asm__ volatile("sc" : "+r"(r0), "+r"(r3), "+r"(r4), "+r"(r5) :
                     : "r6", "r7", "r8", "r9", "r10", "r11", "r12", "cr0", "ctr", "memory");
    return r3;
#else
#error "This target has no system call sequence."
#endif
}

static uint32_t read_number(const uint8_t *bytes)
{
    return ((uint32_t)bytes[0] << 24) | ((uint32_t)bytes[1] << 16) | ((uint32_t)bytes[2] << 8)
           | bytes[3];
}

static uint32_t call_entry(const struct entry *entry, const uint32_t *arguments)
{
    switch (entry->count) {
    case 1:
        return entry->function.with_1(arguments[0]);
    case 2:
        return entry->function.with_2(arguments[0], arguments[1]);
    case 3:
        return entry->function.with_3(arguments[0], arguments[1], arguments[2]);
    default:
        return entry->function.with_4(arguments[0], arguments[1], arguments[2], arguments[3]);
    }
}

/* Read one whole record.  Returns 0 at the end of the input. */
static int read_record(uint8_t *record, long size)
{
    long filled = 0;

    while (filled < size) {
        long count = system_call(SYSCALL_READ, 0, record + filled, size - filled);

        if (count <= 0) {
            return 0;
        }
        filled += count;
    }
    return 1;
}

_Noreturn void runner_entry(void)
{
    uint8_t record[20];

    while (read_record(record, (long)sizeof(record))) {
        uint32_t arguments[4];
        uint32_t result;
        uint8_t output[4];
        int index;

        for (index = 0; index < 4; index++) {
            arguments[index] = read_number(&record[4 + 4 * index]);
        }
        result = call_entry(&entries[read_number(record)], arguments);
        for (index = 0; index < 4; index++) {
            output[index] = (uint8_t)(result >> (24 - 8 * index));
        }
        system_call(SYSCALL_WRITE, 1, output, (long)sizeof(output));
    }
    for (;;) {
        system_call(SYSCALL_EXIT, 0, 0, 0);
    }
}
