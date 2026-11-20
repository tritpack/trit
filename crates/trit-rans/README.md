# trit-rans

Binary byte-wise rANS with a 32-bit state and 12-bit integer probabilities.
The zero range precedes the one range. Probabilities are clamped to 1..=4095.
Encode last bit first with `RansEncoder`, then call `finish`; decode first bit
first with `RansDecoder`, supplying the same probabilities. The caller supplies
the symbol count and calls decoder `finish` to check the terminal state and
absence of trailing bytes. Use a container checksum for arbitrary corruption.

State arithmetic and byte renormalization are separate free functions so future
interleaved states can share a byte buffer without changing the arithmetic.

## Verification

`tests/oracle` is an unpublished dev dependency. Its `compile-oracle` feature is
enabled only on the dev-dependency edge: test and benchmark builds compile its C
wrapper via `cc`, while normal builds (including `--workspace`) do not require a
C compiler. The feature also gates the FFI API; unsafe code is confined to this
checked wrapper. This extra gate handles Cargo's automatic workspace membership
for nested path dependencies without requiring workspace configuration changes.
`rans_byte.h` is the unmodified original public-domain header from
<https://github.com/rygorous/ryg_rans/blob/master/rans_byte.h> (Fabian Giesen,
2014), retaining its license notice. Production Rust uses no unsafe code.

Run `cargo bench -p trit-rans --bench throughput -- --quick` for a short encode
and decode measurement. Rates use uncompressed input bits / 8, decimal MB/s.
The standalone harness avoids adding a benchmark framework or CI runtime.
