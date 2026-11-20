# Stored .trit format, version 1.0

All multibyte integers are unsigned and big-endian.

## Header (46 bytes)

| Field | Bytes | Value |
| --- | ---: | --- |
| Magic | 4 | ASCII `TRIT` |
| Major, minor | 2 | One byte each: 1, 0 |
| Flags | 2 | Zero; reserved |
| Chunk log2 | 1 | Maximum chunk size is `2^chunk_log2` bytes (0–22, default 22) |
| Model ID | 1 | Zero |
| Weights hash | 32 | All zero |
| Header CRC32C | 4 | CRC32C (Castagnoli) of the preceding 42 bytes |

## Stored chunk (repeated)

| Field | Bytes | Value |
| --- | ---: | --- |
| Raw length | 4 | 1 to the maximum chunk size, inclusive |
| Mode | 1 | Zero for stored; mode 1 is reserved for modeled chunks |
| Payload length | 4 | Equal to raw length in stored mode |
| Raw CRC32C | 4 | CRC32C of the uncompressed chunk |
| Payload | Raw length | Unmodified input bytes |

The encoder fills each chunk to its maximum size except for the last.
Decoders reject unsupported header fields and chunk modes, zero or oversized
lengths, unequal stored lengths, and checksum mismatches.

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
