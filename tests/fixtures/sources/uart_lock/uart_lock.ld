/* A flat image for the Raspberry Pi 3, which loads it at 0x80000. */
ENTRY(_start)

SECTIONS
{
    . = 0x80000;

    .text : {
        KEEP(*(.text.boot))
        *(.text*)
    }

    .rodata : {
        *(.rodata*)
    }

    /DISCARD/ : {
        *(.note*)
        *(.comment)
    }
}
