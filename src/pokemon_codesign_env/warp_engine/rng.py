"""Showdown's Gen5RNG (sim/prng.ts), draw for draw, so a battle can be compared with the real simulator.

A seed is four 16-bit limbs, most significant first. Showdown sums the partial products in a double but carries with
``carry >>>= 16``, which first truncates the sum to 32 bits. The dropped bits make its sequence differ from the true
64-bit generator, so this uses wrapping uint32 limbs, which drop the same bits, and not a uint64 multiply.
"""

import warp as wp

Seed = wp.types.vector(length=4, dtype=wp.uint32)


@wp.func
def next_seed(s: Seed) -> Seed:
    a0, a1, a2, a3 = wp.uint32(0x5D58), wp.uint32(0x8B65), wp.uint32(0x6C07), wp.uint32(0x8965)
    mask, shift = wp.uint32(0xFFFF), wp.uint32(16)
    carry3 = s[3] * a3 + wp.uint32(0x9EC3)
    carry2 = (carry3 >> shift) + s[3] * a2 + s[2] * a3 + wp.uint32(0x26)
    carry1 = (carry2 >> shift) + s[3] * a1 + s[2] * a2 + s[1] * a3
    carry0 = (carry1 >> shift) + s[3] * a0 + s[2] * a1 + s[1] * a2 + s[0] * a3
    return Seed(carry0 & mask, carry1 & mask, carry2 & mask, carry3 & mask)


@wp.func
def draw(s: Seed) -> wp.uint32:
    """The 32-bit number Showdown reads from an advanced seed."""
    return (s[0] << wp.uint32(16)) + s[1]


@wp.func
def below(value: wp.uint32, n: int) -> int:
    """``random(n)``: an integer in [0, n) from a drawn number."""
    return int((wp.uint64(value) * wp.uint64(n)) >> wp.uint64(32))
