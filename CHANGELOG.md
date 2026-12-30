# changelog

## v1.6.0

v1.6.0 reads your old archives. to share a file with someone on v1.5.0, use
`trit --baseline -c input.bin shared.trit`.

### using trit

- run `trit -t file.trit` to check an archive without extracting it.
  `trit -l file.trit` also shows sizes and how many chunks used each codec.
- pick a level from `-1` to `-9` or let `--auto` choose from a sample.
  `-5` is the default. `-6` tries two ways to encode each chunk.
- use `--progress` to see how much trit has read and `--memory-limit`
  to limit the number of workers.
- run `trit --benchmark file` to try fast, baseline and best on your own
  data. add `--json` for one result per line.

### files and speed

- fast mode now writes format 1.7 with a blake3 trailer. `--compat` writes
  format 1.6 with sha-256. neither opens in trit v1.5.0.
- fast mode overlaps reads and compression. it reuses buffers and skips two
  copies when storing a chunk with no matches.
- the encoder samples each chunk to pick a match search. `--compat` keeps the
  old search.
- trit packs extra bits four bytes at a time and copies short matches
  in larger blocks when there's room.
- fast mode unpacks each rans frequency once per table. on arm64 it
  reads extra bits in place and copies up to 16 literals at once.
- spare workers can help with checksums and independent streams in a chunk.
  arm64 also gets faster checksums and model prediction.
- baseline uses smaller tables. archival mode checks three parts of a chunk
  before deciding whether to skip the ternary model.

[benchmark results and commands](benchmarks/README.md)
