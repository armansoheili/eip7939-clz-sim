# eip7939-clz-sim

EIP-7939 CLZ (count leading zeros) opcode simulator in pure Python — no dependencies.

EIP-7939 (Fusaka/Osaka) adds one new EVM opcode:

- **CLZ = `0x1e`**, gas cost **5** (same tier as `MUL`)
- Pops one 256-bit word `x`, pushes the number of leading zero bits in `x`
- Special case: `CLZ(0)` pushes **256**, since a 256-bit zero has 256 leading zero bits

Before CLZ, the fastest known Solidity implementation used a chain of comparisons and dynamic shifts, costing about **184 gas** and 110–160 bytes of bytecode per call. The native opcode does the same job in one byte for 5 gas, and is cheaper to prove in ZK VMs. CLZ is also the more fundamental primitive: count-trailing-zeros can be derived from it by isolating the lowest set bit (`x & -x`), while CLZ cannot reliably be built from CTZ.

## What's inside

- `clz(x)` — the opcode semantics, with uint256 range validation
- `clz_binary_search(x)` — the halving-window (128/64/…/1) reference algorithm from the EIP
- `ctz(x)` — count trailing zeros derived from CLZ via `x & -x`
- Derived helpers that CLZ makes cheap: `bit_length`, `floor_log2`, `most_significant_bit`, `leading_zero_bytes`, `next_power_of_two`, `highest_set_bit` (bitmap scanning)
- `gas_saved(calls)` — native CLZ vs the ~184-gas Solidity version (179 gas saved per call)
- `StackMachine` — a minimal EVM stack executing opcode `0x1e` with gas accounting, stack-underflow and out-of-gas checks

## Run

```bash
python3 eip7939.py                 # demo
python3 -m doctest eip7939.py -v   # doctests
```
