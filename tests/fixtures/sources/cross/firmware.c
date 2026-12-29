/* Bare-metal program that asks for a password on a PL011-style UART. */

#include <stdint.h>

#define UART_BASE 0x10009000u
#define UART_DATA (*(volatile uint32_t *)(uintptr_t)(UART_BASE + 0x00u))
#define UART_FLAGS (*(volatile const uint32_t *)(uintptr_t)(UART_BASE + 0x18u))
#define UART_RECEIVE_EMPTY 0x10u
#define UART_TRANSMIT_FULL 0x20u
#define PASSWORD_LENGTH 9u

/* Each stored byte is ((character ^ 0x5a) + 3 * index) modulo 256. */
static const uint8_t encoded[PASSWORD_LENGTH] = {
    0x35, 0x2f, 0x45, 0x31, 0x83, 0x4e, 0x4d, 0x3e, 0x3b,
};

static void send(char character)
{
    while ((UART_FLAGS & UART_TRANSMIT_FULL) != 0) {
    }
    UART_DATA = (uint8_t)character;
}

static void print(const char *text)
{
    while (*text != '\0') {
        send(*text);
        text++;
    }
}

static uint8_t receive(void)
{
    while ((UART_FLAGS & UART_RECEIVE_EMPTY) != 0) {
    }
    return (uint8_t)UART_DATA;
}

/* Read a whole line before answering, so the reply does not show which byte is wrong. */
static int password_is_correct(void)
{
    uint32_t difference = 0;
    uint32_t length = 0;
    uint8_t character = receive();

    while (character != '\r') {
        if (length < PASSWORD_LENGTH) {
            uint8_t expected = (uint8_t)(encoded[length] - 3u * length);

            difference |= (uint32_t)(character ^ 0x5au) ^ expected;
        }
        length++;
        character = receive();
    }
    return difference == 0 && length == PASSWORD_LENGTH;
}

/* The program starts here.  There is no operating system to return to. */
_Noreturn void firmware_entry(void)
{
    for (;;) {
        print("Password: ");
        if (password_is_correct()) {
            print("Access granted\r\n");
        } else {
            print("Access denied\r\n");
        }
    }
}
