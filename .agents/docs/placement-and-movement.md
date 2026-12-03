# Placement and movement

In `bloqade.gemini`, a logical location holds an encoded block and a physical
location holds one atom. Both kernel types let you choose starting locations.
Only `@physical.kernel` accepts `move_to` and `permute`.

## Choose the starting layout

- `logical.qalloc(n)` and `physical.qalloc(n)` let the compiler place all
  `n` qubits.
- In a logical kernel, `logical.qalloc_at(logical.ilist.IList([2, None]))`
  starts the first block in logical slot 2 and lets the compiler place the
  second. The compiler routes the blocks for subsequent gates.
- In either kernel, `gemini.new_at(zone_id, word_id, site_id)` allocates one
  qubit at an address in that kernel's architecture. It selects a logical home
  site for a block or a physical site for an atom. Explicit starting addresses
  must be distinct and known at compile time.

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
