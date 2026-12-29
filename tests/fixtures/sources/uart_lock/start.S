/* Reset entry for a Raspberry Pi 3. The image is loaded at 0x80000. */
.section .text.boot, "ax"
.global _start

_start:
    /* Only core 0 runs the program. The other cores wait. */
    mrs     x0, mpidr_el1
    and     x0, x0, #3
    cbnz    x0, park

    /* The stack grows down from the load address. */
    mov     x0, #0x80000
    mov     sp, x0
    bl      lock_main

park:
    wfe
    b       park
