#include <stdint.h>

/* Distinct markers give the IL analysis an observable branch destination. */
int calendar_wednesday(void)
{
    return 1;
}

int calendar_other(void)
{
    return 0;
}

int calendar_classify(uint8_t day)
{
    if (day == 3u) {
        return calendar_wednesday();
    }

    return calendar_other();
}

/* Both bytes matter. The leading zero is data, not a string terminator. */
int calendar_tag(const uint8_t tag[2])
{
    if (tag[0] == 0u && tag[1] == 0xe3u) {
        return calendar_wednesday();
    }

    return calendar_other();
}
