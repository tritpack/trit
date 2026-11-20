# .trit format, version 1.1

All framing integers are unsigned and big-endian. Writers emit 1.1; readers
also accept 1.0 stored archives.

## Header (46 bytes)

| Field | Bytes | Value |
| --- | ---: | --- |
| Magic | 4 | ASCII `TRIT` |
| Major, minor | 2 | One byte each: 1, 1 |
| Flags | 2 | Zero; reserved |
| Chunk log2 | 1 | Maximum chunk size is `2^chunk_log2` bytes (0–22, default 22) |
| Model ID | 1 | Zero |
| Weights hash | 32 | All zero |
| Header CRC32C | 4 | CRC32C (Castagnoli) of the preceding 42 bytes |

## Chunk (repeated)

| Field | Bytes | Value |
| --- | ---: | --- |
| Raw length | 4 | 1 to the maximum chunk size, inclusive |
| Mode | 1 | Zero for stored; 1 for modeled |
| Payload length | 4 | Equal to raw length for stored; nonzero and less than raw length for modeled |
| Raw CRC32C | 4 | CRC32C of the uncompressed chunk |
| Payload | Payload length | Unmodified bytes for stored; rANS stream for modeled |

The encoder fills each chunk to its maximum size except for the last.
Decoders reject unsupported header fields and chunk modes, zero or oversized
lengths, unequal stored lengths, and checksum mismatches.

Modeled chunks reset all models and mixer weights. Bits are MSB first. Mixer
inputs, in order, are Order0, Order2 with its default table bits, ByteToBit<Order1>,
and HashMatchModel with its default configuration. The byte predictor runs once
per byte through the adapter. The four-input mixer uses the default learning
rate and selects weights with `mixer_context(bits_seen, match_len())` before
each prediction. There is no bias input. All arithmetic is integer-only.
Each predicted probability is recorded before updating all models with the bit;
rANS encodes these decisions in reverse order. The payload is the single-state
trit-rans stream (little-endian initial state followed by renormalization bytes).
Decoding runs forward for exactly raw length times eight bits and requires valid
rANS termination with no unused bytes. Stored is chosen whenever modeled bytes
would not be smaller. The model ID remains baseline zero with a zero weights hash.

## Trailer (41 bytes)

| Field | Bytes | Value |
| --- | ---: | --- |
| End tag | 1 | `0xFF` |
| Total length | 8 | Sum of the raw chunk lengths |
| SHA-256 | 32 | Digest of all raw bytes in order |

At a frame boundary, `0xFF` cannot be the first byte of a valid big-endian raw
length, so it unambiguously starts the trailer. Decoders require the trailer,
verify both its length and digest, and reject any bytes after it. An empty
stream contains only the header and trailer (87 bytes). These checks detect
corruption, not adversarial modification.
