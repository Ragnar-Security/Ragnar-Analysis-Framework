/*
 * Passes more integer arguments than the System V AMD64 ABI has argument
 * registers, so the last two travel on the stack.
 */
#include <stdio.h>

long weigh(long a, long b, long c, long d, long e, long f, long g, long h)
{
    return a + 2 * b + 3 * c + 4 * d + 5 * e + 6 * f + 7 * g + 8 * h;
}

int main(void)
{
    long total = weigh(1, 2, 3, 4, 5, 6, 7, 8);

    printf("%ld\n", total);
    return 0;
}
