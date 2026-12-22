import pytest

from prefix_caching.trie_cache import PrefixTrieCache


def test_byte_budget_preserves_parent_after_child_eviction():
    cache = PrefixTrieCache(8, max_memory_mb=10 / (1024**2))
    ids = [1, 2]
    cache.insert(ids, "parent", 3)
    ids[0] = 99
    cache.insert([1, 2, 3], "child", 6)
    assert cache.longest_prefix_match([1, 2, 4]).kv_cache == "parent"
    cache.insert([8], "other", 5)
    assert cache.longest_prefix_match([1, 2, 3]).kv_cache == "parent"
    assert cache.num_entries == 2
    assert cache.memory_used_mb * 1024**2 == 8


def test_rejected_replacement_preserves_entry_and_accounting():
    cache = PrefixTrieCache(2, max_memory_mb=8 / (1024**2))
    cache.insert([7], "valid", 8)
    assert cache.insert([7], "oversized", 9) is None
    with pytest.raises(ValueError):
        cache.insert([7], "invalid", -1)
    assert cache.longest_prefix_match([7]).kv_cache == "valid"
    assert cache.longest_prefix_match([8]) is None
    assert cache.hit_rate == 0.5
    cache.clear()
    assert cache.get_stats() == dict(
        entries=0, hits=0, misses=0, hit_rate=0, memory_mb=0
    )
    assert cache.longest_prefix_match([7]) is None
