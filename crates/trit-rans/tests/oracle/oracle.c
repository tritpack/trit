// Public domain / CC0. Wrapper for Fabian Giesen's public-domain ryg_rans.
#include <stddef.h>
#include "rans_byte.h"

size_t oracle_encode(const uint16_t *probs, const uint8_t *bits, size_t len,
                     uint8_t *output, size_t capacity) {
    uint8_t *end = output + capacity;
    uint8_t *ptr = end;
    RansState state;
    RansEncInit(&state);
    for (size_t i = len; i-- > 0;) {
        uint32_t p1 = probs[i];
        uint32_t p0 = 4096 - p1;
        RansEncPut(&state, &ptr, bits[i] ? p0 : 0,
                   bits[i] ? p1 : p0, 12);
    }
    RansEncFlush(&state, &ptr);
    return (size_t)(end - ptr);
}
