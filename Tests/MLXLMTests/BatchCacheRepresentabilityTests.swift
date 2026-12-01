// Copyright © 2026 Apple Inc.

import MLXLMCommon
import Testing

@Suite("Batch cache representability")
struct BatchCacheRepresentabilityTests {
    @Test("plain caches are batch representable")
    func plainCaches() {
        #expect(BatchCacheList.isBatchRepresentable([KVCacheSimple()]))
        #expect(BatchCacheList.isBatchRepresentable([MambaCache()]))
    }

    @Test("a rotating cache is not batch representable")
    func rotatingCache() {
        #expect(!BatchCacheList.isBatchRepresentable([RotatingKVCache(maxSize: 1024)]))
    }

    @Test("a composite holding a rotating cache is not batch representable")
    func compositeWithRotating() {
        let composite = CacheList(caches: [
            RotatingKVCache(maxSize: 1024),
            MambaCache(size: 5),
        ])
        #expect(!BatchCacheList.isBatchRepresentable([composite]))
    }

    @Test("a composite of non-rotating caches is batch representable")
    func compositeWithoutRotating() {
        let composite = CacheList(caches: [
            KVCacheSimple(),
            MambaCache(size: 5),
        ])
        #expect(BatchCacheList.isBatchRepresentable([composite]))
    }
}
