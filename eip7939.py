"""EIP-7939 CLZ (count leading zeros) opcode simulator in pure Python.

EIP-7939 (Fusaka/Osaka) adds a single new EVM opcode:

    CLZ = 0x1e, gas cost 5

It pops one 256-bit word ``x`` and pushes the number of leading zero
bits in ``x``.  The all-zero word is the special case: it pushes 256,
not 255, because a 256-bit zero has 256 leading zero bits.

Before CLZ, the fastest known Solidity implementation used a chain of
comparisons and dynamic shifts and cost about 184 gas (and 110-160
bytes of bytecode) per call.  The native opcode does the same job in
one byte for 5 gas -- the same tier as MUL, raised from 3 to avoid
under-pricing DoS risk.

CLZ is also the more fundamental primitive: count-trailing-zeros can
be built from it by isolating the lowest set bit (``x & -x``), while
CLZ cannot reliably be built from CTZ.  This module shows that, plus
the usual derived helpers (floor log2, next power of two, highest set
bit in a bitmap) and a tiny stack machine that executes CLZ with gas
accounting.

Run the doctests with:  python3 -m doctest eip7939.py -v
Run the demo with:      python3 eip7939.py
"""

__all__ = [
    "CLZ_OPCODE",
    "CLZ_GAS",
    "SOLIDITY_CLZ_GAS",
    "WORD_BITS",
    "clz",
    "clz_binary_search",
    "ctz",
    "bit_length",
    "floor_log2",
    "most_significant_bit",
    "leading_zero_bytes",
    "next_power_of_two",
    "highest_set_bit",
    "gas_saved",
    "StackMachine",
]

CLZ_OPCODE = 0x1E
CLZ_GAS = 5
# Approximate cost of the fastest pre-CLZ Solidity implementation,
# as quoted in EIP-7939 itself.
SOLIDITY_CLZ_GAS = 184
WORD_BITS = 256
_UINT256_MAX = (1 << WORD_BITS) - 1


def _check_word(x):
    if not isinstance(x, int) or isinstance(x, bool):
        raise TypeError("word must be an int")
    if not 0 <= x <= _UINT256_MAX:
        raise ValueError("word out of uint256 range")


def clz(x):
    """Count leading zero bits in a 256-bit word; CLZ(0) is 256.

    >>> clz(0)
    256
    >>> clz(1)
    255
    >>> clz(2)
    254
    >>> clz(0xFF)
    248
    >>> clz(1 << 255)
    0
    >>> clz((1 << 256) - 1)
    0
    >>> clz(1 << 128)
    127
    >>> clz(-1)
    Traceback (most recent call last):
    ...
    ValueError: word out of uint256 range
    >>> clz(1 << 256)
    Traceback (most recent call last):
    ...
    ValueError: word out of uint256 range
    """
    _check_word(x)
    if x == 0:
        return WORD_BITS
    return WORD_BITS - x.bit_length()


def clz_binary_search(x):
    """CLZ the way the EIP's reference code does it: binary search.

    Repeatedly asks "is the top half of what is left all zeros?" with
    halving window sizes 128, 64, 32, 16, 8, 4, 2, 1.  Must agree
    with :func:`clz` on every word.

    >>> all(clz_binary_search(v) == clz(v) for v in (0, 1, 3, 0xFF, 1 << 200, (1 << 256) - 1))
    True
    >>> clz_binary_search(0)
    256
    >>> clz_binary_search(1 << 255)
    0
    """
    _check_word(x)
    if x == 0:
        return WORD_BITS
    # Binary-search the position of the highest set bit (floor log2),
    # then convert: clz = 255 - floor_log2 for x > 0.
    highest = 0
    window = 128
    while window:
        if x >> window:
            x >>= window
            highest += window
        window //= 2
    return (WORD_BITS - 1) - highest


def ctz(x):
    """Count trailing zero bits, derived from CLZ via ``x & -x``.

    Isolating the lowest set bit leaves a power of two; its position
    is ``255 - clz(lowbit)``.  CTZ(0) is defined here as 256, mirroring
    the CLZ(0) convention.

    >>> ctz(0)
    256
    >>> ctz(1)
    0
    >>> ctz(8)
    3
    >>> ctz(0xF0)
    4
    >>> ctz(1 << 255)
    255
    >>> ctz(12)  # 0b1100
    2
    """
    _check_word(x)
    if x == 0:
        return WORD_BITS
    lowbit = x & -x
    return (WORD_BITS - 1) - clz(lowbit)


def bit_length(x):
    """Number of bits needed to represent ``x``: ``256 - clz(x)``.

    >>> bit_length(0)
    0
    >>> bit_length(1)
    1
    >>> bit_length(255)
    8
    >>> bit_length(256)
    9
    >>> bit_length(1 << 255)
    256
    """
    return WORD_BITS - clz(x)


def floor_log2(x):
    """``floor(log2(x))`` for ``x > 0``: ``255 - clz(x)``.

    This is the workhorse behind fixed-point log/exp and sqrt
    implementations -- exactly the code CLZ makes cheaper.

    >>> floor_log2(1)
    0
    >>> floor_log2(3)
    1
    >>> floor_log2(1024)
    10
    >>> floor_log2(1025)
    10
    >>> floor_log2(0)
    Traceback (most recent call last):
    ...
    ValueError: floor_log2 is undefined for 0
    """
    _check_word(x)
    if x == 0:
        raise ValueError("floor_log2 is undefined for 0")
    return (WORD_BITS - 1) - clz(x)


def most_significant_bit(x):
    """Index (0-based from the LSB) of the highest set bit, or None.

    >>> most_significant_bit(0) is None
    True
    >>> most_significant_bit(1)
    0
    >>> most_significant_bit(0b1010)
    3
    >>> most_significant_bit(1 << 255)
    255
    """
    _check_word(x)
    if x == 0:
        return None
    return (WORD_BITS - 1) - clz(x)


def leading_zero_bytes(x):
    """Whole zero bytes at the top of the 32-byte big-endian word.

    Useful for calldata compression / byte-string comparison, two of
    the use cases named in the EIP.

    >>> leading_zero_bytes(0)
    32
    >>> leading_zero_bytes(1)
    31
    >>> leading_zero_bytes(0xFF)
    31
    >>> leading_zero_bytes(0x0100)
    30
    >>> leading_zero_bytes(1 << 255)
    0
    """
    return clz(x) // 8


def next_power_of_two(x):
    """Smallest power of two >= ``x`` (for ``x >= 1``), via CLZ.

    Returns ``None`` when the answer would not fit in uint256
    (``x > 2**255``), where a real contract would overflow.

    >>> next_power_of_two(1)
    1
    >>> next_power_of_two(3)
    4
    >>> next_power_of_two(1024)
    1024
    >>> next_power_of_two(1025)
    2048
    >>> next_power_of_two(1 << 255)
    57896044618658097711785492504343953926634992332820282019728792003956564819968
    >>> next_power_of_two((1 << 255) + 1) is None
    True
    >>> next_power_of_two(0)
    Traceback (most recent call last):
    ...
    ValueError: next_power_of_two needs x >= 1
    """
    _check_word(x)
    if x == 0:
        raise ValueError("next_power_of_two needs x >= 1")
    if x & (x - 1) == 0:
        return x
    shift = WORD_BITS - clz(x)  # bit_length: position above the MSB
    if shift >= WORD_BITS:
        return None
    return 1 << shift


def highest_set_bit(bitmap):
    """Highest set bit index in a 256-bit bitmap, or None if empty.

    Bitmap scanning (e.g. finding the next active slot/validator) is
    another named CLZ use case: one opcode instead of a shift loop.

    >>> highest_set_bit(0) is None
    True
    >>> highest_set_bit(0b1000)
    3
    >>> highest_set_bit((1 << 200) | 0xFF)
    200
    """
    return most_significant_bit(bitmap)


def gas_saved(calls):
    """Gas saved by native CLZ vs the ~184-gas Solidity version.

    >>> gas_saved(0)
    0
    >>> gas_saved(1)
    179
    >>> gas_saved(100)
    17900
    >>> gas_saved(-1)
    Traceback (most recent call last):
    ...
    ValueError: calls must be >= 0
    """
    if calls < 0:
        raise ValueError("calls must be >= 0")
    return calls * (SOLIDITY_CLZ_GAS - CLZ_GAS)


class StackMachine:
    """A minimal EVM stack that knows PUSH (free here) and CLZ.

    Only CLZ is charged, at the EIP-7939 price of 5 gas, so the demo
    can show exactly what the opcode costs inside a program.

    >>> vm = StackMachine(gas=100)
    >>> vm.push(0xFF)
    >>> vm.clz_op()
    248
    >>> vm.stack
    [248]
    >>> vm.gas
    95
    >>> vm.clz_op()  # clz(248): 248 is 8 bits wide
    248
    >>> vm.gas
    90
    """

    def __init__(self, gas=0):
        if gas < 0:
            raise ValueError("gas must be >= 0")
        self.stack = []
        self.gas = gas

    def push(self, value):
        """Push a uint256 word onto the stack.

        >>> vm = StackMachine()
        >>> vm.push(7)
        >>> vm.stack
        [7]
        >>> vm.push(1 << 256)
        Traceback (most recent call last):
        ...
        ValueError: word out of uint256 range
        """
        _check_word(value)
        self.stack.append(value)

    def clz_op(self):
        """Execute opcode 0x1e: pop x, push clz(x), charge 5 gas.

        >>> vm = StackMachine(gas=4)
        >>> vm.push(1)
        >>> vm.clz_op()
        Traceback (most recent call last):
        ...
        RuntimeError: out of gas
        >>> vm.stack  # failed execution leaves the stack untouched
        [1]
        >>> StackMachine(gas=100).clz_op()
        Traceback (most recent call last):
        ...
        RuntimeError: stack underflow
        """
        if not self.stack:
            raise RuntimeError("stack underflow")
        if self.gas < CLZ_GAS:
            raise RuntimeError("out of gas")
        self.gas -= CLZ_GAS
        result = clz(self.stack.pop())
        self.stack.append(result)
        return result


def _demo():
    print(f"CLZ opcode: 0x{CLZ_OPCODE:02x}, gas: {CLZ_GAS} "
          f"(Solidity version: ~{SOLIDITY_CLZ_GAS})")
    for value in (0, 1, 0xFF, 1 << 128, 1 << 255):
        print(f"  clz({value:#x}) = {clz(value)}"
              f"  ctz = {ctz(value)}  leading zero bytes = {leading_zero_bytes(value)}")
    print(f"floor_log2(1_000_000) = {floor_log2(1_000_000)}")
    print(f"next_power_of_two(1000) = {next_power_of_two(1000)}")
    print(f"gas saved over 100 calls: {gas_saved(100)}")


if __name__ == "__main__":
    _demo()
