#pragma once
#include <CommonCrypto/CommonDigest.h>
#include <string>

namespace selkie_ane {
// Match MilArtifact.digest_sha256 before adding per-instance whitespace.
inline std::string logicalDigest(const char *mil, const char *blob, size_t size) {
    CC_SHA256_CTX context;
    CC_SHA256_Init(&context);
    CC_SHA256_Update(&context, mil, CC_LONG(strlen(mil)));
    while (size) {
        CC_LONG n = size > UINT32_MAX ? UINT32_MAX : CC_LONG(size);
        CC_SHA256_Update(&context, blob, n);
        blob += n;
        size -= n;
    }
    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256_Final(digest, &context);
    char hex[2 * CC_SHA256_DIGEST_LENGTH + 1];
    for (size_t i = 0; i < sizeof digest; ++i) snprintf(hex + i*2, 3, "%02x", digest[i]);
    return hex;
}

template<typename P>
PyObject *programInfo(const P &p) {
    return Py_BuildValue("{s:s,s:s,s:K,s:s,s:(iiii),s:(iiii),s:K,s:I,s:K,s:K}",
        "hexStringIdentifier", p.identifier.c_str(), "logical_digest", p.digest.c_str(),
        "instance_salt", (unsigned long long)p.salt, "weight_dtype", "fp16",
        "input_shape", 1, p.input.channels, 1, p.input.spatial,
        "output_shape", 1, p.output.channels, 1, p.output.spatial,
        "compile_ns", (unsigned long long)p.compileNs, "perf_stats_mask", unsigned(p.perf.mask),
        "st_dev", (unsigned long long)p.staged.st_dev, "st_ino", (unsigned long long)p.staged.st_ino);
}
} // namespace selkie_ane
