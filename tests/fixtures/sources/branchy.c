#include <stdio.h>

/* Force `classify` to remain a separate, named function even under -Os
 * with `strip -x`. Two annotations work together:
 *   * `__attribute__((noinline))` keeps clang from inlining it into main.
 *   * Removing `static` (the function is now extern) keeps the symbol
 *     in the binary after `strip -x`, which strips local symbols only.
 * Without these, the integration test reports
 * `expected a classify or _classify function; got ['_main', '_printf']`. */
__attribute__((noinline)) int classify(int x) {
    if (x < 0) return -1;
    if (x == 0) return 0;
    int n = 0;
    while (x > 0) {
        n++;
        x >>= 1;
    }
    return n;
}

int main(int argc, char **argv) {
    int sum = 0;
    for (int i = 1; i < argc; i++) {
        sum += classify(argv[i][0]);
    }
    printf("sum=%d\n", sum);
    return sum & 0xff;
}
