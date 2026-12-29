# changelog

## v1.6.0

**if you're sharing files with someone on v1.5.0**, use
`trit --baseline -c input.bin shared.trit`. v1.6.0 reads your old archives.
the other way around depends on how you compressed the file.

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
- fast mode reads the next chunk while workers compress earlier ones.
  it reuses buffers and skips two copies when it stores a chunk with no matches.
- the encoder checks a few samples before picking a match search. this
  helps on some repetitive files. the compatibility writer keeps the old search.
- trit packs extra bits four bytes at a time and copies short matches
  in larger blocks when there's room.
- spare workers can help with checksums and independent streams in a chunk.
  arm64 also gets faster checksums and model prediction.
- baseline uses smaller tables. archival mode checks three parts of a chunk
  before deciding whether to skip the ternary model.

[benchmark results and commands](benchmarks/README.md)
