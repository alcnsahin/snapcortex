# Pack format (`.scx`)

A pack holds one topic: the contents of its notes, their addresses and the links between them. It
can be read only with the brain and the alphabets it was written with. All numbers are little-endian;
bits are packed with the most significant bit first (`numpy.packbits`).

| Bytes | Content |
| --- | --- |
| 8 | `SNPCTX01` |
| 4 | length *n* of the header, unsigned |
| *n* | header, JSON in UTF-8 |
| rest | body |

## Header

| Field | Meaning |
| --- | --- |
| `name` | name of the topic |
| `counts` | notes per kind: `{"rule": 5, "function": 70, "project": 5}`; notes are stored in this order |
| `shape` | `[slots, d]`, the size of one note's content; `[4, 128]` for the published brain |
| `content` | storage level per kind of note, see below |
| `address` | `raw16`, `raw8`, `raw4`, `raw2`, `raw1`, or `code` |
| `links`, `weighted` | number of links, and whether they carry weights |
| `recall` | `hops`, `k` (notes to recall) and `direct` (weight of plain similarity) |
| `sha256` | digest of the body |
| `signs` | optional: `{"vectors": n, "outputs": [token ids], "d": 128}` |
| `world` | optional: how to rebuild the invented libraries for an exam. Not used to answer |
| `info` | optional, free |

A reader must refuse a file whose body does not match `sha256`. The digest protects against damage,
not against a forger, who can compute a new one.

## Body

The parts follow each other without gaps; each starts at a whole byte.

1. **Contents**, one part per kind of note, in the order rule, function, project. Kinds without
   notes are skipped.
   - `raw16`, `raw8`, `raw4`: rows of `d` numbers, `slots` rows per note, stored as described below.
   - `linear384`, `linear256`, ..., `short256`, ..., `short16`: *m* bits per note, written by the
     `linear` or the `short` alphabet. A set bit means +1, a clear bit -1. The decoder is also told
     which positions beyond *m* were not used.
2. **Addresses**, one row of 64 numbers per note. Absent if `address` is `code`; the alphabet then
   recovers them from the content.
3. **Links**: two note numbers per link, one byte each, or two bytes each if the pack has more than
   256 notes. Links go both ways and are stored once.
4. **Link weights**, 16-bit floats, if `weighted`. Otherwise every weight is 1.
5. **Signs**, if present: the meaning vectors and then the output rows, as `raw4` rows.

### Rows of numbers

- 16 bits: 16-bit floats.
- *b* = 2, 4 or 8 bits: first the largest absolute value *t* of every row as 16-bit floats, then all
  rows as unsigned *b*-bit numbers *u*. The value is
  (*u* - 2^(*b*-1) + 0.5) / (2^(*b*-1) - 0.5) × *t*.
- 1 bit: first the mean absolute value *t* of every row, then the signs. A set bit means +*t*.

## Plugging several packs

Nodes are placed side by side; there are no links between packs. Two problems found in the studies
have a fix in `packs.plug`:

- An address stored finely looks closer to every question than one stored in single bits.
  `coarsest=True` reduces all addresses to signs if the packs differ.
- Recall settings belong to a pack. A deep setting wanders into neighbouring packs.
  `shallowest=True` uses the fewest hops any pack asks for.

This reduces mixing between packs but does not end it.

## Changes

The eight-byte mark contains the version. Any change that an old reader would misread needs a new
one. The packs in this repository were converted from an internal format with the same body; only
the header changed, which made the files 200 to 240 bytes larger than the sizes given in Study I.
