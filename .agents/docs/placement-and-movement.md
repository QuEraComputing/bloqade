# Placement and movement

In `bloqade.gemini`, [logical kernels](gemini-logical.md) place encoded blocks
and [physical kernels](gemini-physical.md) place individual atoms.
Only `@physical.kernel` accepts `move_to` and `permute`.

## Choose the starting layout

- `logical.qalloc(n)` and `physical.qalloc(n)` let the compiler place all
  `n` qubits.
- In a logical kernel, `logical.qalloc_at(logical.ilist.IList([2, None]))`
  starts the first block in logical slot 2 and lets the compiler place the
  second. The compiler routes the blocks for subsequent gates.
- In either kernel, `gemini.new_at(zone_id, word_id, site_id)` allocates one
  qubit at a starting address in that kernel's architecture. For a block,
  choose a logical home site. Pins must be distinct and known at compile time.

## Arrange atoms in a physical kernel

- `gemini.move_to(qubits, locations)` moves each atom to the corresponding
  destination within the same zone. Destinations must be distinct and known
  at compile time. With the palindrome placement strategy, the atoms return
  to their previous sites after the next CZ. Include that CZ before readout.
- `gemini.arrange.permute(qubits, perm)` makes `qubits[i]` refer to the atom
  previously named by `qubits[perm[i]]`. The permutation must be known at
  compile time. By default the atoms stay in place. With a no-return
  placement strategy, pass `insert_moves=True` to move the atoms among the
  original sites as part of the permutation.

To specify a destination, use `loc(zone, row, col)` for a grid coordinate or
`cz_partner(address)` for the site paired with an address for a CZ gate.
Both helpers live in `bloqade.lanes.dialects.arch`. The movement instructions
live in `bloqade.lanes.dialects.arrange`.

For a custom layout, use `bloqade.gemini.arch.ArchBuilder` to build an
`ArchSpec` and `bloqade.gemini.visualize.arch.ArchVisualizer` to view it.
To step through a kernel's moves, see
[Simulate a kernel](simulation.md#simulate-a-kernel).
