/*
 * A small lock for the Raspberry Pi 3. It reads one line from the PL011 UART
 * and compares it with an 8-character code that is stored XOR-encoded.
 */
#include <stddef.h>
#include <stdint.h>

#define UART_BASE 0x3F201000UL
#define UART_DR 0x00UL
#define UART_FR 0x18UL
#define UART_CR 0x30UL
#define FR_RXFE (1U << 4)
#define FR_TXFF (1U << 5)
#define CR_ENABLE 0x301U

#define CODE_LENGTH 8
#define LINE_SIZE 16
#define KEY 0x5A

/* The code is "blue-owl", with every byte XORed with KEY. */
static const uint8_t encoded[CODE_LENGTH] = {
    'b' ^ KEY,
    'l' ^ KEY,
    'u' ^ KEY,
    'e' ^ KEY,
    '-' ^ KEY,
    'o' ^ KEY,
    'w' ^ KEY,
    'l' ^ KEY,
};

static volatile uint32_t *uart_register(uintptr_t offset)
{
    return (volatile uint32_t *)(UART_BASE + offset);
}

static void uart_putc(char c)
{
    while ((*uart_register(UART_FR) & FR_TXFF) != 0) {
    }

    *uart_register(UART_DR) = (uint32_t)c;
}

static void uart_puts(const char *text)
{
    while (*text != '\0') {
        uart_putc(*text);
        text++;
    }
}

static char uart_getc(void)
{
    while ((*uart_register(UART_FR) & FR_RXFE) != 0) {
    }

    return (char)*uart_register(UART_DR);
}

/* Echoes and stores one line. Characters past the buffer are dropped. */
static size_t read_line(char *line, size_t size)
{
    size_t length = 0;

    for (;;) {
        char c = uart_getc();

        if (c == '\r' || c == '\n') {
            break;
        }

        if (length < size) {
            line[length] = c;
            length++;
            uart_putc(c);
        }
    }

    uart_puts("\r\n");
    return length;
}

static int code_matches(const char *line, size_t length)
{
    uint8_t difference = 0;

    if (length != CODE_LENGTH) {
        return 0;
    }

    for (size_t i = 0; i < CODE_LENGTH; i++) {
        difference |= (uint8_t)(line[i] ^ KEY ^ encoded[i]);
    }

    return difference == 0;
}

void lock_main(void)
{
    char line[LINE_SIZE];

    *uart_register(UART_CR) = CR_ENABLE;
    uart_puts("Lockbox\r\nCode: ");

    size_t length = read_line(line, sizeof(line));

    if (code_matches(line, length)) {
        uart_puts("Open\r\n");
    } else {
        uart_puts("Denied\r\n");
    }
}
