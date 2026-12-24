#define IEEE_8087
#define Arith_Kind_ASL 1
#define Double_Align
#define X64_bit_pointers
/* toolchain port 2026-10-13: arithchk on 64-bit Linux adds these (long is 64 bits there) */
#if defined(__LP64__) || defined(_LP64)
#define Long int
#define Intcast (int)(long)
#endif
