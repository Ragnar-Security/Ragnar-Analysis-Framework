/*
 * Keeps several values live at once, so the compiled code moves them
 * between the argument registers, the return register and the stack.
 */
#include <stdio.h>

int mix(int a, int b, int c, int d)
{
    int sum = a + b;
    int difference = c - d;
    int product = a * c;

    return (sum ^ product) + difference;
}

int main(void)
{
    int result = mix(11, 7, 29, 3);

    printf("%d\n", result);
    return 0;
}
