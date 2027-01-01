#pragma once
#include "cpu58_abi.h"

// Input and output must be disjoint. A zero capability mask forces scalar.
int byte_lut16(const uint8_t *table, const uint8_t *idx, uint8_t *out,
               size_t count, uint64_t usable = 0) noexcept;
int byte_lut64(const uint8_t *table, const uint8_t *idx, uint8_t *out,
               size_t count, uint64_t usable = 0) noexcept;
int packed_lut58(const uint8_t *table, unsigned entries, const uint8_t *packed,
                 unsigned bits, uint8_t *out, size_t count, uint64_t usable) noexcept;
