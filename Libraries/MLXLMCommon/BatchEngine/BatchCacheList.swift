import MLX

public final class BatchCacheList: CacheList {
    /// Whether the per-slot caches can be represented by the batch views.
    ///
    /// `RotatingKVCache` cannot: the batch wrapper keeps a plain batch KV
    /// and loses the ring, so once the layer's sliding window wraps, decode
    /// reads the wrong keys. Rotating caches therefore decode on their own
    /// slot caches, one slot at a time.
    public static func isBatchRepresentable(_ caches: [any KVCache]) -> Bool {
        caches.allSatisfy { isBatchRepresentable($0) }
    }

    public static func isBatchRepresentable(_ cache: any KVCache) -> Bool {
        if cache is RotatingKVCache { return false }
        if let list = cache as? any CacheList {
            return (0 ..< list.cacheCount).allSatisfy { isBatchRepresentable(list[$0]) }
        }
        return true
    }

    private let slotCacheLists: [CacheList]
    private let batchedSubCaches: [KVCache]

    public init(slotCacheLists: [CacheList]) {
        precondition(!slotCacheLists.isEmpty)
        self.slotCacheLists = slotCacheLists
        let count = slotCacheLists[0].cacheCount
        precondition(slotCacheLists.allSatisfy { $0.cacheCount == count })
        batchedSubCaches = (0 ..< count).map { index in
            let caches = slotCacheLists.map { $0[index] }
            if let arrays = caches[0] as? ArraysCache {
                return BatchArraysCache(
                    slotCaches: [arrays] + caches.dropFirst().map { $0 as! ArraysCache })
            }
            return BatchKVCache(slotCaches: caches)
        }
        super.init(caches: batchedSubCaches)
        offset = slotCacheLists.map(\.offset).max() ?? 0
    }

    public func splitBack() {
        for cache in batchedSubCaches {
            (cache as? BatchArraysCache)?.splitBack()
        }
    }
}
