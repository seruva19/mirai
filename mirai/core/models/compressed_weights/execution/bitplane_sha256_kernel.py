"""Triton SHA-256 compression as specified by NIST FIPS 180-4."""

import triton
import triton.language as tl


@triton.jit
def padded_byte(DATA, OFFSET, LENGTH, PADDED):
    value = tl.load(DATA + OFFSET, mask=OFFSET < LENGTH, other=0).to(tl.uint32)
    bit_length = LENGTH.to(tl.uint64) << 3
    shift = ((7 - (OFFSET % 8)) * 8).to(tl.uint64)
    length_byte = ((bit_length >> shift) & 0xFF).to(tl.uint32)
    return tl.where(
        OFFSET < LENGTH, value,
        tl.where(OFFSET == LENGTH, 0x80, tl.where(OFFSET >= PADDED - 8, length_byte, 0)),
    ).to(tl.uint32)

@triton.jit
def store_word(OUT, OFFSET: tl.constexpr, value):
    tl.store(OUT + OFFSET, (value >> 24).to(tl.uint8))
    tl.store(OUT + OFFSET + 1, (value >> 16).to(tl.uint8))
    tl.store(OUT + OFFSET + 2, (value >> 8).to(tl.uint8))
    tl.store(OUT + OFFSET + 3, value.to(tl.uint8))

@triton.jit
def compress(DATA, STATE, CONSTANTS, OUT, LENGTH, PADDED, START, BLOCKS):
    if START == 0:
        h0 = tl.full((), 0x6A09E667, tl.uint32)
        h1 = tl.full((), 0xBB67AE85, tl.uint32)
        h2 = tl.full((), 0x3C6EF372, tl.uint32)
        h3 = tl.full((), 0xA54FF53A, tl.uint32)
        h4 = tl.full((), 0x510E527F, tl.uint32)
        h5 = tl.full((), 0x9B05688C, tl.uint32)
        h6 = tl.full((), 0x1F83D9AB, tl.uint32)
        h7 = tl.full((), 0x5BE0CD19, tl.uint32)
    else:
        h0 = tl.load(STATE)
        h1 = tl.load(STATE + 1)
        h2 = tl.load(STATE + 2)
        h3 = tl.load(STATE + 3)
        h4 = tl.load(STATE + 4)
        h5 = tl.load(STATE + 5)
        h6 = tl.load(STATE + 6)
        h7 = tl.load(STATE + 7)

    for block in range(0, BLOCKS):
        a, b, c, d, e, f, g, h = h0, h1, h2, h3, h4, h5, h6, h7
        zero = tl.full((), 0, tl.uint32)
        w0, w1, w2, w3 = zero, zero, zero, zero
        w4, w5, w6, w7 = zero, zero, zero, zero
        w8, w9, w10, w11 = zero, zero, zero, zero
        w12, w13, w14, w15 = zero, zero, zero, zero
        for t in range(0, 64):
            if t < 16:
                offset = (START.to(tl.int64) + block.to(tl.int64)) * 64 + t.to(tl.int64) * 4
                word = ((padded_byte(DATA, offset, LENGTH, PADDED) << 24)
                        | (padded_byte(DATA, offset + 1, LENGTH, PADDED) << 16)
                        | (padded_byte(DATA, offset + 2, LENGTH, PADDED) << 8)
                        | padded_byte(DATA, offset + 3, LENGTH, PADDED)).to(tl.uint32)
            else:
                s0 = ((w1 >> 7) | (w1 << 25)) ^ ((w1 >> 18) | (w1 << 14)) ^ (w1 >> 3)
                s1 = ((w14 >> 17) | (w14 << 15)) ^ ((w14 >> 19) | (w14 << 13)) ^ (w14 >> 10)
                word = (w0 + s0 + w9 + s1).to(tl.uint32)
            w0, w1, w2, w3 = w1, w2, w3, w4
            w4, w5, w6, w7 = w5, w6, w7, w8
            w8, w9, w10, w11 = w9, w10, w11, w12
            w12, w13, w14, w15 = w13, w14, w15, word
            sum1 = ((e >> 6) | (e << 26)) ^ ((e >> 11) | (e << 21)) ^ ((e >> 25) | (e << 7))
            choose = (e & f) ^ ((~e) & g)
            temp1 = (h + sum1 + choose + tl.load(CONSTANTS + t) + word).to(tl.uint32)
            sum0 = ((a >> 2) | (a << 30)) ^ ((a >> 13) | (a << 19)) ^ ((a >> 22) | (a << 10))
            majority = (a & b) ^ (a & c) ^ (b & c)
            temp2 = (sum0 + majority).to(tl.uint32)
            h, g, f, e = g, f, e, (d + temp1).to(tl.uint32)
            d, c, b, a = c, b, a, (temp1 + temp2).to(tl.uint32)
        h0, h1, h2, h3 = (h0 + a).to(tl.uint32), (h1 + b).to(tl.uint32), (h2 + c).to(tl.uint32), (h3 + d).to(tl.uint32)
        h4, h5, h6, h7 = (h4 + e).to(tl.uint32), (h5 + f).to(tl.uint32), (h6 + g).to(tl.uint32), (h7 + h).to(tl.uint32)

    tl.store(STATE, h0)
    tl.store(STATE + 1, h1)
    tl.store(STATE + 2, h2)
    tl.store(STATE + 3, h3)
    tl.store(STATE + 4, h4)
    tl.store(STATE + 5, h5)
    tl.store(STATE + 6, h6)
    tl.store(STATE + 7, h7)
    store_word(OUT, 0, h0)
    store_word(OUT, 4, h1)
    store_word(OUT, 8, h2)
    store_word(OUT, 12, h3)
    store_word(OUT, 16, h4)
    store_word(OUT, 20, h5)
    store_word(OUT, 24, h6)
    store_word(OUT, 28, h7)
