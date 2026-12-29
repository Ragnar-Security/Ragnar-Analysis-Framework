/*
 * A byte-decoding loop: main calls check(), which decodes a stored string
 * one byte at a time and compares it with the first argument.
 */
#include <stdio.h>

#define KEY 0x37

/* "harbor", with every byte XORed with KEY. */
static const unsigned char encoded[] = {
    'h' ^ KEY,
    'a' ^ KEY,
    'r' ^ KEY,
    'b' ^ KEY,
    'o' ^ KEY,
    'r' ^ KEY,
};

int check(const char *word)
{
    unsigned int i;

    for (i = 0; i < sizeof(encoded); i++) {
        if ((unsigned char)word[i] != (encoded[i] ^ KEY)) {
            return 0;
        }
    }

    return word[i] == '\0';
}

int main(int argc, char **argv)
{
    if (argc > 1 && check(argv[1])) {
        puts("match");
        return 0;
    }

    puts("no match");
    return 1;
}
