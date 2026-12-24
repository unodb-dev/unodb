// Copyright 2025-2026 UnoDB contributors

/// \file
/// Tests for db<key_view, uint64_t> (value-in-slot / leaf elimination mode).
/// These exercise fundamentally different code paths from test_art_key_view.cpp
/// (which uses db<key_view, value_view>): insert uses build_chain + pack_value
/// instead of make_db_leaf_ptr, get uses is_value_in_slot + unpack_value,
/// remove checks value bitmasks, and iterators use the is_packed_value flag.
/// ~60 test names overlap to verify behavioral equivalence; 9 are unique
/// (stack structure, collapse guards, empty key rejection).

// Should be the first include
#include "global.hpp"  // IWYU pragma: keep

// IWYU pragma: no_include <__cstddef/byte.h>
// IWYU pragma: no_include <span>
// IWYU pragma: no_include <string>
// IWYU pragma: no_include <string_view>

#include <algorithm>
#include <array>
#include <cstddef>  // IWYU pragma: keep
#include <cstdint>
#include <optional>
#include <random>
#include <span>
#include <sstream>
#include <stdexcept>
#include <tuple>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include "art_common.hpp"
#include "art_test_data.hpp"
#include "db_test_utils.hpp"
#include "gtest_utils.hpp"
#include "node_type.hpp"
#include "test_tuple_heap.hpp"

// Each `copy_key(make_*(enc, ...), buf)` region below is wrapped in a 26815
// suppression.  MSVC's analyzer sees the `key_view` returned by the `make_*`
// builder die at the end of the full expression and concludes the result
// dangles; it does not model that `copy_key` copies those bytes into `buf` and
// returns a view over `buf`, severing the dependency on its `kv` argument -
// which is exactly why `kv` is left unannotated while `buf` carries
// UNODB_DETAIL_LIFETIMEBOUND.  The suppressions are per-region rather than
// file-scope so that a genuine dangling `key_view` elsewhere in this file -
// the one place where such views most often alias a reused encoder - is still
// diagnosed.

namespace {

template <class Db>
class ARTKeyViewFullChainTest : public ::testing::Test {
 public:
  using Test::Test;

  /// Leaf count adjustment: returns n when leaves are allocated (value_view
  /// values), 0 when leaves are eliminated (VIS / small value types).
  static constexpr std::uint64_t leaf_count(std::uint64_t n) {
    if constexpr (!std::is_same_v<typename Db::value_type, unodb::value_view>)
      return 0;
    else
      return n;
  }

 protected:
  /// Heap instance for heap-backed types (unused otherwise).
  unodb::test::TestHeap heap_{};

  /// Next tuple_id for heap mode (auto-incremented per insert).
  std::uint64_t next_tuple_id_{0};

  /// Insert helper: inserts \a k with stored_value(k, v).
  bool do_insert(Db& db, unodb::key_view k, typename Db::value_type v) {
    return db.insert(k, stored_value(k, v));
  }

  /// For heap types, assigns a unique tuple_id (ignoring \a v), registers
  /// \a k with the heap, and returns the tuple_id.  For non-heap types,
  /// returns \a v unchanged.
  typename Db::value_type stored_value(unodb::key_view k,
                                       typename Db::value_type v) {
    if constexpr (Db::has_heap) {
      const auto tid = next_tuple_id_++;
      heap_.add_tuple(tid, std::span<const std::byte>{k.data(), k.size()});
      return tid;
    } else {
      return v;
    }
  }

  /// In a new Db, insert 0x00 × 7, 0x01 and 0x00 × 7, 0x02, whose root inode4
  /// then has the prefix 0x00 × 7, and upsert \a new_key, which splits that
  /// prefix and adds \a new_inode4s inode4s.  Check that all three keys hold
  /// their values, and that remove() then removes \a new_key and keeps the
  /// other two.  Call it through UNODB_ASSERT_NO_FATAL_FAILURE.
  // Not noexcept: under --gtest_throw_on_failure a failed check throws.
  UNODB_DETAIL_DISABLE_MSVC_WARNING(26440)
  void assert_upsert_splits_prefix(unodb::key_view new_key,
                                   [[maybe_unused]] std::uint64_t new_inode4s) {
    std::optional<Db> db_opt;
    make_db(db_opt);
    UNODB_DETAIL_DISABLE_MSVC_WARNING(26830)
    auto& db = *db_opt;  // NOLINT(bugprone-unchecked-optional-access)
    UNODB_DETAIL_RESTORE_MSVC_WARNINGS()
    constexpr std::array key_a_bytes{std::byte{0}, std::byte{0}, std::byte{0},
                                     std::byte{0}, std::byte{0}, std::byte{0},
                                     std::byte{0}, std::byte{1}};
    constexpr std::array key_b_bytes{std::byte{0}, std::byte{0}, std::byte{0},
                                     std::byte{0}, std::byte{0}, std::byte{0},
                                     std::byte{0}, std::byte{2}};
    const unodb::key_view key_a{key_a_bytes};
    const unodb::key_view key_b{key_b_bytes};
    const auto val_a = stored_value(key_a, unodb::test::get_test_value<Db>(0));
    const auto val_b = stored_value(key_b, unodb::test::get_test_value<Db>(1));
    const auto val_new =
        stored_value(new_key, unodb::test::get_test_value<Db>(2));

    UNODB_ASSERT_TRUE(db.insert(key_a, val_a));
    UNODB_ASSERT_TRUE(db.insert(key_b, val_b));
#ifdef UNODB_DETAIL_WITH_STATS
    const auto splits_before = db.get_key_prefix_splits();
    const auto inode4s_before =
        db.get_node_counts()[unodb::as_i<unodb::node_type::I4>];
#endif  // UNODB_DETAIL_WITH_STATS
    UNODB_ASSERT_TRUE(db.upsert(
        new_key, val_new, [](auto&) { return unodb::upsert_action::keep; }));
#ifdef UNODB_DETAIL_WITH_STATS
    UNODB_ASSERT_EQ(db.get_key_prefix_splits(), splits_before + 1);
    UNODB_ASSERT_EQ(db.get_node_counts()[unodb::as_i<unodb::node_type::I4>],
                    inode4s_before + new_inode4s);
#endif  // UNODB_DETAIL_WITH_STATS
    ASSERT_VALUE_FOR_KEY(Db, db, key_a, val_a);
    ASSERT_VALUE_FOR_KEY(Db, db, key_b, val_b);
    ASSERT_VALUE_FOR_KEY(Db, db, new_key, val_new);

    UNODB_ASSERT_TRUE(db.remove(new_key));
    UNODB_ASSERT_FALSE(Db::key_found(db.get(new_key)));
    ASSERT_VALUE_FOR_KEY(Db, db, key_a, val_a);
    ASSERT_VALUE_FOR_KEY(Db, db, key_b, val_b);
  }
  UNODB_DETAIL_RESTORE_MSVC_WARNINGS()

  /// Create a Db instance, forwarding the heap for heap-backed types.
  /// Uses std::optional because Db is non-movable and requires
  /// conditional constructor arguments.
  void make_db(std::optional<Db>& db) {
    if constexpr (Db::has_heap) {
      db.emplace(heap_);
    } else {
      db.emplace();
    }
  }
};

using ARTTypes =
    ::testing::Types<unodb::test::key_view_u64val_db,
                     unodb::test::key_view_u64val_mutex_db,
                     unodb::test::key_view_u64val_olc_db, unodb::test::heap_db,
                     unodb::test::heap_mutex_db, unodb::test::heap_olc_db>;

UNODB_TYPED_TEST_SUITE(ARTKeyViewFullChainTest, ARTTypes)

/// Unit test of correct rejection of a key which is too large to be
/// stored in the tree.
UNODB_TYPED_TEST(ARTKeyViewFullChainTest, TooLongKey) {
  unodb::test::tree_verifier<TypeParam> verifier;

  UNODB_ASSERT_THROW(std::ignore = verifier.get_db().insert(
                         unodb::test_data::too_long_key_view(), {}),
                     std::length_error);

  verifier.assert_empty();

#ifdef UNODB_DETAIL_WITH_STATS
  verifier.assert_growing_inodes({0, 0, 0, 0});
#endif  // UNODB_DETAIL_WITH_STATS
}

/// Minimal reproducer: two text keys into a keyless-leaf tree.
UNODB_TYPED_TEST(ARTKeyViewFullChainTest, TwoKeyMinimalRepro) {
  std::optional<TypeParam> db_opt;
  this->make_db(db_opt);
  UNODB_DETAIL_DISABLE_MSVC_WARNING(26830)
  auto& db = *db_opt;  // NOLINT(bugprone-unchecked-optional-access)
  UNODB_DETAIL_RESTORE_MSVC_WARNINGS()
  unodb::key_encoder enc;

  const auto k1 = enc.reset().encode_text("").get_key_view();
  UNODB_ASSERT_TRUE(this->do_insert(db, k1, 100));

  const auto k2 = enc.reset().encode_text("a").get_key_view();
  UNODB_ASSERT_TRUE(this->do_insert(db, k2, 200));
}

/// Unit test inserts several string keys with proper encoding and
/// validates the tree.
UNODB_TYPED_TEST(ARTKeyViewFullChainTest, EncodedTextKeys) {
  unodb::test::tree_verifier<TypeParam> verifier;
  unodb::key_encoder enc;
  constexpr auto val = unodb::test::get_test_value<TypeParam>(0);
  for (const auto word : unodb::test_data::encoded_text_keys)
    verifier.insert(enc.reset().encode_text(word).get_key_view(), val);
  verifier.check_present_values();
}

// ===================================================================
// key_view tests for the dispatch byte collision bug.
//
// key_prefix_capacity is 7 bytes.  When two key_view keys share more
// than 7 bytes of common prefix, the leaf-to-inode4 split must create
// a chain of internal nodes rather than a single inode4, because the
// dispatch byte (the byte immediately after the stored prefix) is the
// same for both keys.
//
// Keys are 9 bytes: (uint8_t tag, uint64_t value).  Same tag + small
// values → 8 shared bytes, triggering the bug.  10-byte keys
// (uint8_t tag, uint64_t value, uint8_t suffix) are used for
// mixed-length tests.  Both lengths exceed key_prefix_capacity + 1.
//
// Test plan groups:
//   0. Bug reproduction — minimal cases
//   1. Prefix boundary cases — validate various shared-prefix lengths
//   2. Node growth — inode4 -> inode16 -> inode48 -> inode256
//   3. Removal & shrinkage — chained inodes collapse correctly
//   4. Mixed key lengths — different-length keys with long shared prefix
//   5. Duplicate & edge cases — duplicate insert, get-missing
//   6. Stats verification — node counts at intermediate states
//     6a. Insert stats — verify chain structure after insert
//     6b. Partial remove — bottom inode shrinks, chain preserved
//         I16→I4, I48→I16, I256→I48
//     6c. Full remove — remove all keys through each bottom inode size
//         I4, I16, I48, I256
//     6d. Cascade — chain under parent at min_size, removing chain
//         triggers parent shrinkage: I4→leaf, I16→I4, I48→I16, I256→I48
//     6e. Multi-level chain — 17-byte keys, 2 chain levels
// ===================================================================

// Key construction helpers shared with the other test executables; see
// art_test_data.hpp for the encoded key shapes.
using unodb::test_data::copy_key;
using unodb::test_data::make_key;
using unodb::test_data::make_key_11;
using unodb::test_data::make_key_17;
using unodb::test_data::make_key_17_byte10;
using unodb::test_data::make_key_26;
using unodb::test_data::make_key_34;
using unodb::test_data::make_long_key;
using unodb::test_data::make_short_key;

// -------------------------------------------------------------------
// Group 0: Original bug reproduction tests
// -------------------------------------------------------------------

/// Two 9-byte keys sharing 8 bytes — dispatch byte collision.
UNODB_TYPED_TEST(ARTKeyViewFullChainTest, CompoundKeysLongSharedPrefix) {
  unodb::test::tree_verifier<TypeParam> verifier;
  unodb::key_encoder enc;
  constexpr auto val = unodb::test::get_test_value<TypeParam>(0);

  verifier.insert(make_key(enc, 0x42, 1), val);
  verifier.insert(make_key(enc, 0x42, 2), val);
  verifier.check_present_values();
#ifdef UNODB_DETAIL_WITH_STATS
  // chain I4 (prefix=7, 1 child) + bottom I4 (2 children) + 2 leaves
  verifier.assert_node_counts({TestFixture::leaf_count(2), 2, 0, 0, 0});
#endif  // UNODB_DETAIL_WITH_STATS
}

/// Three keys with the same tag byte and small uint64 values.
UNODB_TYPED_TEST(ARTKeyViewFullChainTest, ThreeCompoundKeysLongSharedPrefix) {
  unodb::test::tree_verifier<TypeParam> verifier;
  unodb::key_encoder enc;
  constexpr auto val = unodb::test::get_test_value<TypeParam>(0);

  verifier.insert(make_key(enc, 0x42, 1), val);
  verifier.insert(make_key(enc, 0x42, 2), val);
  verifier.insert(make_key(enc, 0x42, 3), val);
  verifier.check_present_values();
#ifdef UNODB_DETAIL_WITH_STATS
  // chain I4 + bottom I4 (3 children) + 3 leaves
  verifier.assert_node_counts({TestFixture::leaf_count(3), 2, 0, 0, 0});
#endif  // UNODB_DETAIL_WITH_STATS
}

/// 9-byte keys sharing 8 bytes — minimal collision case.
UNODB_TYPED_TEST(ARTKeyViewFullChainTest, NineByteCompoundKeysLongPrefix) {
  unodb::test::tree_verifier<TypeParam> verifier;
  unodb::key_encoder enc;
  constexpr auto val = unodb::test::get_test_value<TypeParam>(0);

  verifier.insert(make_key(enc, 0x42, 1), val);
  verifier.insert(make_key(enc, 0x42, 2), val);
  verifier.check_present_values();
#ifdef UNODB_DETAIL_WITH_STATS
  verifier.assert_node_counts({TestFixture::leaf_count(2), 2, 0, 0, 0});
#endif  // UNODB_DETAIL_WITH_STATS
}

// -------------------------------------------------------------------
// Group 1: Prefix boundary cases
// -------------------------------------------------------------------

/// Keys identical except last byte — maximum chaining depth for 9-byte keys.
/// 9-byte keys sharing 8 bytes, differing only at byte 8.
UNODB_TYPED_TEST(ARTKeyViewFullChainTest, CompoundKeysIdenticalExceptLastByte) {
  unodb::test::tree_verifier<TypeParam> verifier;
  unodb::key_encoder enc;
  constexpr auto val = unodb::test::get_test_value<TypeParam>(0);

  verifier.insert(make_key(enc, 0x42, 1), val);
  verifier.insert(make_key(enc, 0x42, 2), val);
  verifier.insert(make_key(enc, 0x42, 3), val);
  verifier.insert(make_key(enc, 0x42, 4), val);
  verifier.check_present_values();
#ifdef UNODB_DETAIL_WITH_STATS
  // chain I4 + bottom I4 (4 children, at capacity) + 4 leaves
  verifier.assert_node_counts({TestFixture::leaf_count(4), 2, 0, 0, 0});
#endif  // UNODB_DETAIL_WITH_STATS
}

/// Two 17-byte keys sharing 16 bytes — forces two consecutive chain
/// nodes (depth 0→8 and depth 8→16) before the normal 2-child split.
UNODB_TYPED_TEST(ARTKeyViewFullChainTest, MultiLevelChain) {
  unodb::test::tree_verifier<TypeParam> verifier;
  unodb::key_encoder enc;
  constexpr auto val = unodb::test::get_test_value<TypeParam>(0);

  // 17 bytes: 0xAA × 16, then 0x01 vs 0x02.
  verifier.insert(make_key_17(enc, 0x01), val);
  verifier.insert(make_key_17(enc, 0x02), val);
  verifier.check_present_values();
#ifdef UNODB_DETAIL_WITH_STATS
  // 2 chain I4s (depth 0→8, 8→16) + bottom I4 (2 children) + 2 leaves
  verifier.assert_node_counts({TestFixture::leaf_count(2), 3, 0, 0, 0});
#endif  // UNODB_DETAIL_WITH_STATS
}

/// Three 17-byte keys: A and B share 16 bytes, C diverges at byte 10.
/// After inserting A and B (two chain levels), inserting C splits the
/// second chain node mid-prefix.
UNODB_TYPED_TEST(ARTKeyViewFullChainTest,
                 InsertDivergingAtIntermediateChainDepth) {
  unodb::test::tree_verifier<TypeParam> verifier;
  unodb::key_encoder enc;
  constexpr auto val = unodb::test::get_test_value<TypeParam>(0);

  // A and B share 16 bytes (byte10=0xAA), differ at byte 16.
  verifier.insert(make_key_17_byte10(enc, 0xAA, 0x01), val);
  verifier.insert(make_key_17_byte10(enc, 0xAA, 0x02), val);
  // C diverges at byte 10 — splits the second chain node.
  verifier.insert(make_key_17_byte10(enc, 0xBB, 0x03), val);
  verifier.check_present_values();
#ifdef UNODB_DETAIL_WITH_STATS
  // chain I4 (bytes 0-7) + split I4 (at byte 10) + chain I4 (bytes 11-15)
  // + bottom I4 (A,B) + chain I4 for C's suffix + 3 leaves
  verifier.assert_node_counts({TestFixture::leaf_count(3), 5, 0, 0, 0});
#endif  // UNODB_DETAIL_WITH_STATS
}

// -------------------------------------------------------------------
// Group 2: Node growth (inode4 -> inode16 -> inode48 -> inode256)
// -------------------------------------------------------------------

/// 5 keys with same 8-byte prefix — forces inode4 -> inode16 growth.
UNODB_TYPED_TEST(ARTKeyViewFullChainTest, CompoundKeysFiveChildren) {
  unodb::test::tree_verifier<TypeParam> verifier;
  unodb::key_encoder enc;
  constexpr auto val = unodb::test::get_test_value<TypeParam>(0);

  for (std::uint64_t i = 1; i <= 5; ++i) {
    verifier.insert(make_key(enc, 0x42, i), val);
  }
  verifier.check_present_values();
#ifdef UNODB_DETAIL_WITH_STATS
  // chain I4 + I16 (5 children) + 5 leaves
  verifier.assert_node_counts({TestFixture::leaf_count(5), 1, 1, 0, 0});
#endif  // UNODB_DETAIL_WITH_STATS
}

/// 5 keys inserted in reverse order — exercises value bitmask shifting
/// during inode4 -> inode16 growth when insert_pos_index < existing entries.
UNODB_TYPED_TEST(ARTKeyViewFullChainTest, CompoundKeysFiveChildrenReverse) {
  unodb::test::tree_verifier<TypeParam> verifier;
  unodb::key_encoder enc;
  constexpr auto val = unodb::test::get_test_value<TypeParam>(0);

  // Insert in reverse so the 5th key sorts before existing entries,
  // exercising the value-bit-shift loop in inode16::init_grow.
  for (std::uint64_t i = 5; i >= 1; --i) {
    verifier.insert(make_key(enc, 0x42, i), val);
  }
  verifier.check_present_values();
}

/// 17 keys — forces inode16 -> inode48 growth.
UNODB_TYPED_TEST(ARTKeyViewFullChainTest, CompoundKeysSeventeenChildren) {
  unodb::test::tree_verifier<TypeParam> verifier;
  unodb::key_encoder enc;
  constexpr auto val = unodb::test::get_test_value<TypeParam>(0);

  for (std::uint64_t i = 1; i <= 17; ++i) {
    verifier.insert(make_key(enc, 0x42, i), val);
  }
  verifier.check_present_values();
#ifdef UNODB_DETAIL_WITH_STATS
  // chain I4 + I48 (17 children) + 17 leaves
  verifier.assert_node_counts({TestFixture::leaf_count(17), 1, 0, 1, 0});
#endif  // UNODB_DETAIL_WITH_STATS
}

/// 50 keys — forces inode48 -> inode256 growth.
UNODB_TYPED_TEST(ARTKeyViewFullChainTest, CompoundKeysFiftyChildren) {
  unodb::test::tree_verifier<TypeParam> verifier;
  unodb::key_encoder enc;
  constexpr auto val = unodb::test::get_test_value<TypeParam>(0);

  for (std::uint64_t i = 1; i <= 50; ++i) {
    verifier.insert(make_key(enc, 0x42, i), val);
  }
  verifier.check_present_values();
#ifdef UNODB_DETAIL_WITH_STATS
  // chain I4 + I256 (50 children) + 50 leaves
  verifier.assert_node_counts({TestFixture::leaf_count(50), 1, 0, 0, 1});
#endif  // UNODB_DETAIL_WITH_STATS
}

// -------------------------------------------------------------------
// Group 3: Removal & shrinkage
// -------------------------------------------------------------------

// Group 3a: Chain collapse scenarios

/// Insert 2 colliding keys, remove one, verify the other is still found.
/// The chain of inode_4s should collapse to a single leaf.
UNODB_TYPED_TEST(ARTKeyViewFullChainTest, CompoundKeysInsertThenRemove) {
  unodb::test::tree_verifier<TypeParam> verifier;
  unodb::key_encoder enc;
  constexpr auto val = unodb::test::get_test_value<TypeParam>(0);

  verifier.insert(make_key(enc, 0x42, 1), val);
  verifier.insert(make_key(enc, 0x42, 2), val);
  verifier.remove(make_key(enc, 0x42, 1));
  verifier.check_present_values();
#ifdef UNODB_DETAIL_WITH_STATS
  // For keyless leaves, the chain I4 above the leaf is NOT collapsed
  // (collapsing would lose key bytes from the inode path).
  verifier.assert_node_counts({TestFixture::leaf_count(1), 2, 0, 0, 0});
#endif  // UNODB_DETAIL_WITH_STATS
}

/// Insert 3 keys: two sharing 8 bytes, one diverging earlier.
/// Remove one of the 8-byte-shared pair.  The surviving structure
/// should be an inode with 2 children (the remaining keys).
UNODB_TYPED_TEST(ARTKeyViewFullChainTest, RemoveFromChainLeavesInode) {
  unodb::test::tree_verifier<TypeParam> verifier;
  unodb::key_encoder enc;
  constexpr auto val = unodb::test::get_test_value<TypeParam>(0);

  // Keys 1 and 2 share 8 bytes; key 3 diverges at byte 5.
  // key3 uint64 = 0x0000000100000000 differs at byte 5 (overall).
  verifier.insert(make_key(enc, 0x42, 1), val);
  verifier.insert(make_key(enc, 0x42, 2), val);
  verifier.insert(make_key(enc, 0x42, 0x0000000100000000ULL), val);
  verifier.remove(make_key(enc, 0x42, 1));
  verifier.check_present_values();
#ifdef UNODB_DETAIL_WITH_STATS
  // Root I4 (2 children: key3 chain + key2 chain) + chain I4s for
  // each key's suffix + 2 leaves.  Extra I4 because keyless leaf
  // prevents collapse of the chain node above key2's leaf.
  verifier.assert_node_counts({TestFixture::leaf_count(2), 4, 0, 0, 0});
#endif  // UNODB_DETAIL_WITH_STATS
}

/// Insert 3 colliding keys, remove in reverse order, assert empty.
UNODB_TYPED_TEST(ARTKeyViewFullChainTest, RemoveAllFromChainReverseOrder) {
  unodb::test::tree_verifier<TypeParam> verifier;
  unodb::key_encoder enc;
  constexpr auto val = unodb::test::get_test_value<TypeParam>(0);

  verifier.insert(make_key(enc, 0x42, 1), val);
  verifier.insert(make_key(enc, 0x42, 2), val);
  verifier.insert(make_key(enc, 0x42, 3), val);
  verifier.remove(make_key(enc, 0x42, 3));
  verifier.remove(make_key(enc, 0x42, 2));
  verifier.remove(make_key(enc, 0x42, 1));
  verifier.assert_empty();
}

/// Insert 3 colliding keys, remove in forward order, assert empty.
UNODB_TYPED_TEST(ARTKeyViewFullChainTest, RemoveAllFromChainForwardOrder) {
  unodb::test::tree_verifier<TypeParam> verifier;
  unodb::key_encoder enc;
  constexpr auto val = unodb::test::get_test_value<TypeParam>(0);

  verifier.insert(make_key(enc, 0x42, 1), val);
  verifier.insert(make_key(enc, 0x42, 2), val);
  verifier.insert(make_key(enc, 0x42, 3), val);
  verifier.remove(make_key(enc, 0x42, 1));
  verifier.remove(make_key(enc, 0x42, 2));
  verifier.remove(make_key(enc, 0x42, 3));
  verifier.assert_empty();
}

// Group 3b: Shrinkage at chain terminal

/// Insert 5 keys (-> inode16 at chain terminal), remove 3 (-> inode4).
UNODB_TYPED_TEST(ARTKeyViewFullChainTest, ShrinkInode16InChain) {
  unodb::test::tree_verifier<TypeParam> verifier;
  unodb::key_encoder enc;
  constexpr auto val = unodb::test::get_test_value<TypeParam>(0);

  for (std::uint64_t i = 1; i <= 5; ++i) {
    verifier.insert(make_key(enc, 0x42, i), val);
  }
  verifier.remove(make_key(enc, 0x42, 1));
  verifier.remove(make_key(enc, 0x42, 2));
  verifier.remove(make_key(enc, 0x42, 3));
  verifier.check_present_values();
#ifdef UNODB_DETAIL_WITH_STATS
  // I16(5) shrinks to I4(4) on first remove, then 2 more removes → I4(2).
  verifier.assert_node_counts({TestFixture::leaf_count(2), 2, 0, 0, 0});
#endif  // UNODB_DETAIL_WITH_STATS
}

/// Insert 17 keys (-> inode48), remove 13 (-> shrink to inode4).
UNODB_TYPED_TEST(ARTKeyViewFullChainTest, ShrinkInode48InChain) {
  unodb::test::tree_verifier<TypeParam> verifier;
  unodb::key_encoder enc;
  constexpr auto val = unodb::test::get_test_value<TypeParam>(0);

  for (std::uint64_t i = 1; i <= 17; ++i) {
    verifier.insert(make_key(enc, 0x42, i), val);
  }
  for (std::uint64_t i = 1; i <= 13; ++i) {
    verifier.remove(make_key(enc, 0x42, i));
  }
  verifier.check_present_values();
#ifdef UNODB_DETAIL_WITH_STATS
  // I48(17) shrinks to I16(16) on first remove, then I16(5) shrinks
  // to I4(4) on 13th remove.
  verifier.assert_node_counts({TestFixture::leaf_count(4), 2, 0, 0, 0});
#endif  // UNODB_DETAIL_WITH_STATS
}

/// Insert 5 keys (-> inode16), remove all 5, assert empty.
UNODB_TYPED_TEST(ARTKeyViewFullChainTest, ShrinkToEmptyFromInode16InChain) {
  unodb::test::tree_verifier<TypeParam> verifier;
  unodb::key_encoder enc;
  constexpr auto val = unodb::test::get_test_value<TypeParam>(0);

  for (std::uint64_t i = 1; i <= 5; ++i) {
    verifier.insert(make_key(enc, 0x42, i), val);
  }
  for (std::uint64_t i = 1; i <= 5; ++i) {
    verifier.remove(make_key(enc, 0x42, i));
  }
  verifier.assert_empty();
}

// Group 3c: Mixed-depth removal

/// Insert a 10-byte and 9-byte key sharing 8 bytes (same tag, different
/// uint64 values).  Remove the 10-byte key, verify 9-byte key.  Then
/// remove it too, assert empty.
///
/// Note: the two keys must NOT be in a prefix relationship — ART does
/// not support one key being a prefix of another.  Using different
/// uint64 values ensures they diverge within the shared bytes.
UNODB_TYPED_TEST(ARTKeyViewFullChainTest, RemoveMixedLengthFromChain) {
  unodb::test::tree_verifier<TypeParam> verifier;
  unodb::key_encoder enc;
  constexpr auto val = unodb::test::get_test_value<TypeParam>(0);

  verifier.insert(make_long_key(enc, 0x42, 1, 0xFF), val);
  verifier.insert(make_key(enc, 0x42, 2), val);
  verifier.remove(make_long_key(enc, 0x42, 1, 0xFF));
  verifier.check_present_values();
#ifdef UNODB_DETAIL_WITH_STATS
  // Chain I4 + 1 surviving leaf.  Extra I4 for keyless leaf no-collapse.
  verifier.assert_node_counts({TestFixture::leaf_count(1), 2, 0, 0, 0});
#endif  // UNODB_DETAIL_WITH_STATS
  verifier.remove(make_key(enc, 0x42, 2));
  verifier.assert_empty();
}

// Group 3d: Stress removal

/// Insert 24 keys (divergence at positions 7..18), remove every other
/// key, verify remaining.  Then remove all, assert empty.
UNODB_TYPED_TEST(ARTKeyViewFullChainTest, StressInsertRemoveAtEveryPosition) {
  unodb::test::tree_verifier<TypeParam> verifier;
  unodb::key_encoder enc;
  constexpr auto val = unodb::test::get_test_value<TypeParam>(0);

  constexpr unsigned key_len = 20;
  constexpr unsigned prefix_cap = 7;

  // Insert all 24 keys: for each divergence position d (7..18), two
  for (unsigned d = prefix_cap; d < key_len - 1; ++d) {
    for (unsigned variant = 1; variant <= 2; ++variant) {
      enc.reset();
      enc.encode(static_cast<std::uint8_t>(d));
      for (unsigned i = 1; i < key_len; ++i) {
        if (i < prefix_cap) {
          enc.encode(std::uint8_t{0xAA});
        } else if (i == d) {
          enc.encode(static_cast<std::uint8_t>(variant));
        } else {
          enc.encode(std::uint8_t{0x00});
        }
      }
      verifier.insert(enc.get_key_view(), val);
    }
  }
  verifier.check_present_values();

  // Remove variant=1 keys (one from each pair).
  for (unsigned d = prefix_cap; d < key_len - 1; ++d) {
    enc.reset();
    enc.encode(static_cast<std::uint8_t>(d));
    for (unsigned i = 1; i < key_len; ++i) {
      if (i < prefix_cap) {
        enc.encode(std::uint8_t{0xAA});
      } else if (i == d) {
        enc.encode(std::uint8_t{1});
      } else {
        enc.encode(std::uint8_t{0x00});
      }
    }
    verifier.remove(enc.get_key_view());
  }
  verifier.check_present_values();

  // Remove remaining variant=2 keys.
  for (unsigned d = prefix_cap; d < key_len - 1; ++d) {
    enc.reset();
    enc.encode(static_cast<std::uint8_t>(d));
    for (unsigned i = 1; i < key_len; ++i) {
      if (i < prefix_cap) {
        enc.encode(std::uint8_t{0xAA});
      } else if (i == d) {
        enc.encode(std::uint8_t{2});
      } else {
        enc.encode(std::uint8_t{0x00});
      }
    }
    verifier.remove(enc.get_key_view());
  }
  verifier.assert_empty();
}

// -------------------------------------------------------------------
// Group 4: Mixed key lengths
// -------------------------------------------------------------------

/// A 10-byte key and a 9-byte key sharing 8 bytes (same tag, different
/// uint64 values).  The keys must not be in a prefix relationship.
UNODB_TYPED_TEST(ARTKeyViewFullChainTest, MixedLengthKeysLongPrefix) {
  unodb::test::tree_verifier<TypeParam> verifier;
  unodb::key_encoder enc;
  constexpr auto val = unodb::test::get_test_value<TypeParam>(0);

  verifier.insert(make_long_key(enc, 0x42, 1, 0xFF), val);
  verifier.insert(make_key(enc, 0x42, 2), val);
  verifier.check_present_values();
#ifdef UNODB_DETAIL_WITH_STATS
  // chain I4 + divergence I4 + chain I4 for shorter key's suffix + 2 leaves
  verifier.assert_node_counts({TestFixture::leaf_count(2), 3, 0, 0, 0});
#endif  // UNODB_DETAIL_WITH_STATS
}

// -------------------------------------------------------------------
// Group 5: Duplicate & edge cases
// -------------------------------------------------------------------

/// Inserting the same 9-byte key twice returns false on the second insert.
UNODB_TYPED_TEST(ARTKeyViewFullChainTest, CompoundKeyDuplicateInsert) {
  unodb::test::tree_verifier<TypeParam> verifier;
  unodb::key_encoder enc;
  constexpr auto val = unodb::test::get_test_value<TypeParam>(0);

  verifier.insert(make_key(enc, 0x42, 1), val);
  // Second insert of same key should fail.
  UNODB_ASSERT_FALSE(verifier.get_db().insert(make_key(enc, 0x42, 1), val));
  verifier.check_present_values();
}

/// Get with a key sharing 8 bytes but differing at the last byte
/// should return empty when only one key is present.
UNODB_TYPED_TEST(ARTKeyViewFullChainTest, CompoundKeyGetMissing) {
  unodb::test::tree_verifier<TypeParam> verifier;
  unodb::key_encoder enc;
  constexpr auto val = unodb::test::get_test_value<TypeParam>(0);

  verifier.insert(make_key(enc, 0x42, 1), val);
  const auto result = verifier.get_db().get(make_key(enc, 0x42, 2));
  UNODB_ASSERT_FALSE(TypeParam::key_found(result));
  verifier.check_present_values();
}

#ifdef UNODB_DETAIL_WITH_STATS

// Key helper used only by the stats tests below.
using unodb::test_data::make_key_18;

// ===================================================================
// Group 6: Stats verification — node counts at intermediate states
//
// These tests verify that the tree's internal bookkeeping (node counts,
// memory use) is correct after insert and remove operations involving
// single-child chain I4 nodes.
//
// Inode size thresholds:
//   I4:   min=2, capacity=4   (shrinks via leave_last_child)
//   I16:  min=5, capacity=16  (shrinks to I4)
//   I48:  min=17, capacity=48 (shrinks to I16)
//   I256: min=49, capacity=256 (shrinks to I48)
//
// For keys make_key(enc, 0x42, v) with small v:
//   9 bytes: [0x42, 0,0,0,0,0,0, 0, v]
//   All share 8 bytes, differ only at byte 8.
//   Tree: chain I4 (prefix=7, dispatch=0x00) → bottom inode (children
//   keyed by v).
// ===================================================================

// -------------------------------------------------------------------
// Group 6b: Partial remove — bottom inode shrinks, chain preserved
// -------------------------------------------------------------------

/// Insert 3 keys, remove 1.  Chain I4 + bottom I4 (2 children).
UNODB_TYPED_TEST(ARTKeyViewFullChainTest, ChainPartialRemoveI4) {
  unodb::test::tree_verifier<TypeParam> verifier;
  unodb::key_encoder enc;
  constexpr auto val = unodb::test::get_test_value<TypeParam>(0);

  for (std::uint64_t i = 1; i <= 3; ++i)
    verifier.insert(make_key(enc, 0x42, i), val);
  verifier.assert_node_counts({TestFixture::leaf_count(3), 2, 0, 0, 0});

  verifier.remove(make_key(enc, 0x42, 1));
  verifier.check_present_values();
  // I4(3) → remove → I4(2).  Chain I4 unchanged.
  verifier.assert_node_counts({TestFixture::leaf_count(2), 2, 0, 0, 0});
}

/// Insert 5 keys (→I16), remove 1 (I16 at min_size → shrink to I4).
UNODB_TYPED_TEST(ARTKeyViewFullChainTest, ChainShrinkI16ToI4) {
  unodb::test::tree_verifier<TypeParam> verifier;
  unodb::key_encoder enc;
  constexpr auto val = unodb::test::get_test_value<TypeParam>(0);

  for (std::uint64_t i = 1; i <= 5; ++i)
    verifier.insert(make_key(enc, 0x42, i), val);
  verifier.assert_node_counts({TestFixture::leaf_count(5), 1, 1, 0, 0});

  verifier.remove(make_key(enc, 0x42, 1));
  verifier.check_present_values();
  // I16(5) at min_size → shrink to I4(4).  Chain I4 + bottom I4.
  verifier.assert_node_counts({TestFixture::leaf_count(4), 2, 0, 0, 0});
  verifier.assert_shrinking_inodes({0, 1, 0, 0});
}

/// Insert 17 keys (→I48), remove 1 (I48 at min_size → shrink to I16).
UNODB_TYPED_TEST(ARTKeyViewFullChainTest, ChainShrinkI48ToI16) {
  unodb::test::tree_verifier<TypeParam> verifier;
  unodb::key_encoder enc;
  constexpr auto val = unodb::test::get_test_value<TypeParam>(0);

  for (std::uint64_t i = 1; i <= 17; ++i)
    verifier.insert(make_key(enc, 0x42, i), val);
  verifier.assert_node_counts({TestFixture::leaf_count(17), 1, 0, 1, 0});

  verifier.remove(make_key(enc, 0x42, 1));
  verifier.check_present_values();
  // I48(17) at min_size → shrink to I16(16).  Chain I4 + I16.
  verifier.assert_node_counts({TestFixture::leaf_count(16), 1, 1, 0, 0});
  verifier.assert_shrinking_inodes({0, 0, 1, 0});
}

/// Insert 49 keys (→I256), remove 1 (I256 at min_size → shrink to I48).
UNODB_TYPED_TEST(ARTKeyViewFullChainTest, ChainShrinkI256ToI48) {
  unodb::test::tree_verifier<TypeParam> verifier;
  unodb::key_encoder enc;
  constexpr auto val = unodb::test::get_test_value<TypeParam>(0);

  for (std::uint64_t i = 1; i <= 49; ++i)
    verifier.insert(make_key(enc, 0x42, i), val);
  verifier.assert_node_counts({TestFixture::leaf_count(49), 1, 0, 0, 1});

  verifier.remove(make_key(enc, 0x42, 1));
  verifier.check_present_values();
  // I256(49) at min_size → shrink to I48(48).  Chain I4 + I48.
  verifier.assert_node_counts({TestFixture::leaf_count(48), 1, 0, 1, 0});
  verifier.assert_shrinking_inodes({0, 0, 0, 1});
}

#endif  // UNODB_DETAIL_WITH_STATS

// -------------------------------------------------------------------
// Group 6c: Full remove — all keys removed through each bottom inode
// -------------------------------------------------------------------

/// Insert 17 keys into chain (bottom I48), remove all.
UNODB_TYPED_TEST(ARTKeyViewFullChainTest, ChainRemoveAllFromI48) {
  unodb::test::tree_verifier<TypeParam> verifier;
  unodb::key_encoder enc;
  constexpr auto val = unodb::test::get_test_value<TypeParam>(0);

  for (std::uint64_t i = 1; i <= 17; ++i)
    verifier.insert(make_key(enc, 0x42, i), val);
  for (std::uint64_t i = 1; i <= 17; ++i)
    verifier.remove(make_key(enc, 0x42, i));
  verifier.assert_empty();
}

/// Insert 49 keys into chain (bottom I256), remove all.
UNODB_TYPED_TEST(ARTKeyViewFullChainTest, ChainRemoveAllFromI256) {
  unodb::test::tree_verifier<TypeParam> verifier;
  unodb::key_encoder enc;
  constexpr auto val = unodb::test::get_test_value<TypeParam>(0);

  for (std::uint64_t i = 1; i <= 49; ++i)
    verifier.insert(make_key(enc, 0x42, i), val);
  for (std::uint64_t i = 1; i <= 49; ++i)
    verifier.remove(make_key(enc, 0x42, i));
  verifier.assert_empty();
}

#ifdef UNODB_DETAIL_WITH_STATS

// -------------------------------------------------------------------
// Group 6d: Cascade — chain under parent at min_size, removing chain
// triggers parent shrinkage
//
// Each test creates a parent inode at its min_size, where one child
// slot points to a chain (2 keys with tag=0x42 sharing 8 bytes) and
// the remaining slots are direct leaves (distinct tag bytes).
// Removing both chain keys should: reclaim the chain, then shrink
// the parent through the normal shrinkage path.
// -------------------------------------------------------------------

/// Chain under I4(2 children).  Remove chain → I4 collapses via
/// leave_last_child → root becomes the surviving leaf.
UNODB_TYPED_TEST(ARTKeyViewFullChainTest, CascadeChainUnderI4) {
  unodb::test::tree_verifier<TypeParam> verifier;
  unodb::key_encoder enc;
  constexpr auto val = unodb::test::get_test_value<TypeParam>(0);

  // Insert chain keys first so the chain forms at root level, then
  // insert a short key that splits the root prefix → parent I4.
  verifier.insert(make_key(enc, 0x42, 1), val);
  verifier.insert(make_key(enc, 0x42, 2), val);
  verifier.insert(make_short_key(enc, 0x01), val);
  // root I4(2: 0x42→chain, 0x01→bare leaf) + chain I4 + bottom I4 + 3 leaves
  // Short key (1 byte) has no suffix → no chain wrapper.
  verifier.assert_node_counts({TestFixture::leaf_count(3), 2, 0, 0, 0});

  verifier.remove(make_key(enc, 0x42, 1));
  // Keyless leaf prevents collapse.  Chain I4 above surviving leaf stays.
  verifier.assert_node_counts({TestFixture::leaf_count(2), 2, 0, 0, 0});

  verifier.remove(make_key(enc, 0x42, 2));
  verifier.check_present_values();
  // Short key's leaf is under its own chain I4 (keyless, no collapse).
  verifier.assert_node_counts({TestFixture::leaf_count(1), 1, 0, 0, 0});
}

/// Chain under I16(5 children).  Remove chain → I16 shrinks to I4.
UNODB_TYPED_TEST(ARTKeyViewFullChainTest, CascadeChainUnderI16) {
  unodb::test::tree_verifier<TypeParam> verifier;
  unodb::key_encoder enc;
  constexpr auto val = unodb::test::get_test_value<TypeParam>(0);

  // Chain keys first, then 4 short keys → root I16(5 children).
  verifier.insert(make_key(enc, 0x42, 1), val);
  verifier.insert(make_key(enc, 0x42, 2), val);
  for (std::uint8_t t = 0x01; t <= 0x04; ++t)
    verifier.insert(make_short_key(enc, t), val);
  // root I16(5) + chain I4 + bottom I4 + 6 leaves
  // Short keys (1 byte) have no suffix → no chain wrappers → I4=1 not 2.
  verifier.assert_node_counts({TestFixture::leaf_count(6), 1, 1, 0, 0});

  verifier.remove(make_key(enc, 0x42, 1));
  verifier.remove(make_key(enc, 0x42, 2));
  verifier.check_present_values();
  // Chain reclaimed.  I16(5) → remove chain slot → is_min_size →
  // shrink to I4(4).
  verifier.assert_node_counts({TestFixture::leaf_count(4), 1, 0, 0, 0});
}

/// Chain under I48(17 children).  Remove chain → I48 shrinks to I16.
UNODB_TYPED_TEST(ARTKeyViewFullChainTest, CascadeChainUnderI48) {
  unodb::test::tree_verifier<TypeParam> verifier;
  unodb::key_encoder enc;
  constexpr auto val = unodb::test::get_test_value<TypeParam>(0);

  // Chain keys first, then 16 short keys → root I48(17 children).
  verifier.insert(make_key(enc, 0x42, 1), val);
  verifier.insert(make_key(enc, 0x42, 2), val);
  for (std::uint8_t t = 0x01; t <= 0x10; ++t)
    verifier.insert(make_short_key(enc, t), val);
  // root I48(17) + chain I4 + bottom I4 + 18 leaves
  verifier.assert_node_counts({TestFixture::leaf_count(18), 1, 0, 1, 0});

  verifier.remove(make_key(enc, 0x42, 1));
  verifier.remove(make_key(enc, 0x42, 2));
  verifier.check_present_values();
  // Chain reclaimed.  I48(17) → remove chain slot → shrink to I16(16).
  verifier.assert_node_counts({TestFixture::leaf_count(16), 0, 1, 0, 0});
}

/// Chain under I256(49 children).  Remove chain → I256 shrinks to I48.
UNODB_TYPED_TEST(ARTKeyViewFullChainTest, CascadeChainUnderI256) {
  unodb::test::tree_verifier<TypeParam> verifier;
  unodb::key_encoder enc;
  constexpr auto val = unodb::test::get_test_value<TypeParam>(0);

  // Chain keys first, then 48 short keys → root I256(49 children).
  verifier.insert(make_key(enc, 0x42, 1), val);
  verifier.insert(make_key(enc, 0x42, 2), val);
  for (std::uint8_t t = 0x01; t <= 0x30; ++t)
    verifier.insert(make_short_key(enc, t), val);
  // root I256(49) + chain I4 + bottom I4 + 50 leaves
  verifier.assert_node_counts({TestFixture::leaf_count(50), 1, 0, 0, 1});

  verifier.remove(make_key(enc, 0x42, 1));
  verifier.remove(make_key(enc, 0x42, 2));
  verifier.check_present_values();
  // Chain reclaimed.  I256(49) → remove chain slot → shrink to I48(48).
  verifier.assert_node_counts({TestFixture::leaf_count(48), 0, 0, 1, 0});
}

#endif  // UNODB_DETAIL_WITH_STATS

// Chain under I48(18 children, above min_size).  Remove chain child
// via remove_child_entry (no shrink).
UNODB_TYPED_TEST(ARTKeyViewFullChainTest, ChainRemoveFromI48AboveMin) {
  unodb::test::tree_verifier<TypeParam> verifier;
  unodb::key_encoder enc;
  constexpr auto val = unodb::test::get_test_value<TypeParam>(0);

  verifier.insert(make_key(enc, 0x42, 1), val);
  verifier.insert(make_key(enc, 0x42, 2), val);
  for (std::uint8_t t = 0x01; t <= 0x11; ++t)  // 17 short keys → I48(18)
    verifier.insert(make_short_key(enc, t), val);

  verifier.remove(make_key(enc, 0x42, 1));
  verifier.remove(make_key(enc, 0x42, 2));
  verifier.check_present_values();
}

// Chain under I256(50 children, above min_size).  Remove chain child
// via remove_child_entry (no shrink).
UNODB_TYPED_TEST(ARTKeyViewFullChainTest, ChainRemoveFromI256AboveMin) {
  unodb::test::tree_verifier<TypeParam> verifier;
  unodb::key_encoder enc;
  constexpr auto val = unodb::test::get_test_value<TypeParam>(0);

  verifier.insert(make_key(enc, 0x42, 1), val);
  verifier.insert(make_key(enc, 0x42, 2), val);
  for (std::uint8_t t = 0x01; t <= 0x31; ++t)  // 49 short keys → I256(50)
    verifier.insert(make_short_key(enc, t), val);

  verifier.remove(make_key(enc, 0x42, 1));
  verifier.remove(make_key(enc, 0x42, 2));
  verifier.check_present_values();
}

#ifdef UNODB_DETAIL_WITH_STATS

// -------------------------------------------------------------------
// Group 6e: Multi-level chain removal
// -------------------------------------------------------------------

/// Two 17-byte keys (2 chain I4s + bottom I4), remove both.
UNODB_TYPED_TEST(ARTKeyViewFullChainTest, MultiLevelChainRemoveAll) {
  unodb::test::tree_verifier<TypeParam> verifier;
  unodb::key_encoder enc;
  constexpr auto val = unodb::test::get_test_value<TypeParam>(0);

  verifier.insert(make_key_17(enc, 0x01), val);
  verifier.insert(make_key_17(enc, 0x02), val);
  verifier.assert_node_counts({TestFixture::leaf_count(2), 3, 0, 0, 0});

  verifier.remove(make_key_17(enc, 0x01));
  // Keyless leaf prevents collapse.  Three chain I4s remain.
  verifier.assert_node_counts({TestFixture::leaf_count(1), 3, 0, 0, 0});

  verifier.remove(make_key_17(enc, 0x02));
  verifier.assert_empty();
}

// -------------------------------------------------------------------
// Group 7: Parent inode growth with chain children (GAP A)
//
// The root inode grows I4→I16→I48→I256 where one child is a chain
// subtree.  Existing cascade tests (6d) only cover parent shrinkage.
// -------------------------------------------------------------------

/// Parent I4→I16 growth with a chain child.
UNODB_TYPED_TEST(ARTKeyViewFullChainTest, ChainParentGrowthI4ToI16) {
  unodb::test::tree_verifier<TypeParam> verifier;
  unodb::key_encoder enc;
  constexpr auto val = unodb::test::get_test_value<TypeParam>(0);

  // Chain subtree under tag=0x42.
  verifier.insert(make_key(enc, 0x42, 1), val);
  verifier.insert(make_key(enc, 0x42, 2), val);
  // 4 short keys to grow parent past I4 capacity.
  for (std::uint8_t t = 0x01; t <= 0x04; ++t)
    verifier.insert(make_short_key(enc, t), val);
  verifier.check_present_values();
  // root I16(5: 0x42→chain, 0x01..0x04→bare leaves) + chain-I4 + bottom-I4
  // Short keys have no suffix → no chain wrappers → I4=1.
  verifier.assert_node_counts({TestFixture::leaf_count(6), 1, 1, 0, 0});
}

/// Parent I16→I48 growth with a chain child.
UNODB_TYPED_TEST(ARTKeyViewFullChainTest, ChainParentGrowthI16ToI48) {
  unodb::test::tree_verifier<TypeParam> verifier;
  unodb::key_encoder enc;
  constexpr auto val = unodb::test::get_test_value<TypeParam>(0);

  verifier.insert(make_key(enc, 0x42, 1), val);
  verifier.insert(make_key(enc, 0x42, 2), val);
  for (std::uint8_t t = 0x01; t <= 0x10; ++t)
    verifier.insert(make_short_key(enc, t), val);
  verifier.check_present_values();
  // root I48(17) + chain-I4 + bottom-I4
  verifier.assert_node_counts({TestFixture::leaf_count(18), 1, 0, 1, 0});
}

/// Parent I48→I256 growth with a chain child.
UNODB_TYPED_TEST(ARTKeyViewFullChainTest, ChainParentGrowthI48ToI256) {
  unodb::test::tree_verifier<TypeParam> verifier;
  unodb::key_encoder enc;
  constexpr auto val = unodb::test::get_test_value<TypeParam>(0);

  verifier.insert(make_key(enc, 0x42, 1), val);
  verifier.insert(make_key(enc, 0x42, 2), val);
  for (std::uint8_t t = 0x01; t <= 0x30; ++t)
    verifier.insert(make_short_key(enc, t), val);
  verifier.check_present_values();
  // root I256(49) + chain-I4 + bottom-I4
  verifier.assert_node_counts({TestFixture::leaf_count(50), 1, 0, 0, 1});
}

// -------------------------------------------------------------------
// Group 8: Bottom inode growth with cumulative stats (GAP C)
// -------------------------------------------------------------------

/// Verify growing_inodes through I4→I16→I48→I256 under a chain.
UNODB_TYPED_TEST(ARTKeyViewFullChainTest, ChainBottomGrowthStats) {
  unodb::test::tree_verifier<TypeParam> verifier;
  unodb::key_encoder enc;
  constexpr auto val = unodb::test::get_test_value<TypeParam>(0);

  // Insert 4 keys: chain-I4 + bottom-I4(4).
  for (std::uint64_t i = 1; i <= 4; ++i)
    verifier.insert(make_key(enc, 0x42, i), val);
  verifier.assert_node_counts({TestFixture::leaf_count(4), 2, 0, 0, 0});
  // chain-I4 creation + bottom-I4 creation = 2 I4 grows.
  verifier.assert_growing_inodes({2, 0, 0, 0});

  // 5th key: bottom I4→I16.
  verifier.insert(make_key(enc, 0x42, 5), val);
  verifier.assert_node_counts({TestFixture::leaf_count(5), 1, 1, 0, 0});
  verifier.assert_growing_inodes({2, 1, 0, 0});

  // 17th key: bottom I16→I48.
  for (std::uint64_t i = 6; i <= 17; ++i)
    verifier.insert(make_key(enc, 0x42, i), val);
  verifier.assert_node_counts({TestFixture::leaf_count(17), 1, 0, 1, 0});
  verifier.assert_growing_inodes({2, 1, 1, 0});

  // 49th key: bottom I48→I256.
  for (std::uint64_t i = 18; i <= 49; ++i)
    verifier.insert(make_key(enc, 0x42, i), val);
  verifier.assert_node_counts({TestFixture::leaf_count(49), 1, 0, 0, 1});
  verifier.assert_growing_inodes({2, 1, 1, 1});

  verifier.check_present_values();
}

// -------------------------------------------------------------------
// Group 9: Multi-level chain with fat bottom inode (GAP D)
// -------------------------------------------------------------------

/// Two chain levels + I16 at bottom (5 keys, 17 bytes each).
UNODB_TYPED_TEST(ARTKeyViewFullChainTest, MultiLevelChainFatBottom) {
  unodb::test::tree_verifier<TypeParam> verifier;
  unodb::key_encoder enc;
  constexpr auto val = unodb::test::get_test_value<TypeParam>(0);

  for (std::uint8_t i = 1; i <= 5; ++i)
    verifier.insert(make_key_17(enc, i), val);
  verifier.check_present_values();
  // 2 chain-I4s + bottom I16(5) + 5 leaves
  verifier.assert_node_counts({TestFixture::leaf_count(5), 2, 1, 0, 0});
  verifier.assert_growing_inodes({3, 1, 0, 0});

  // Remove 1 → I16 at min_size → shrink to I4.
  verifier.remove(make_key_17(enc, 1));
  verifier.assert_node_counts({TestFixture::leaf_count(4), 3, 0, 0, 0});
  verifier.assert_shrinking_inodes({0, 1, 0, 0});

  // Remove remaining → chains collapse.
  for (std::uint8_t i = 2; i <= 5; ++i) verifier.remove(make_key_17(enc, i));
  verifier.assert_empty();
}

// -------------------------------------------------------------------
// Group 10: Mid-level inode between chain levels (GAP B)
//
// 18-byte keys: encode(u64).encode(u8_mid).encode(u64).encode(u8)
// = 8+1+8+1 = 18 bytes.
// All keys share bytes[0..7] → chain at depth 0.
// byte[8] = mid → mid-level inode at depth 8.
// Within each mid group, bytes[9..16] shared → chain at depth 9.
// byte[17] = bottom → bottom inode at depth 17.
// Structure: chain(0) → mid-inode(8) → {chain(9) → bottom-inode(17)}*
// -------------------------------------------------------------------

/// Mid-level inode growth with chains above and below.
UNODB_TYPED_TEST(ARTKeyViewFullChainTest, MidLevelInodeGrowth) {
  unodb::test::tree_verifier<TypeParam> verifier;
  unodb::key_encoder enc;
  constexpr auto val = unodb::test::get_test_value<TypeParam>(0);

  // 5 mid groups × 2 bottom keys = 10 keys.
  // Mid-inode at depth 8 grows to I16(5).
  for (std::uint8_t m = 1; m <= 5; ++m)
    for (std::uint8_t b = 1; b <= 2; ++b)
      verifier.insert(make_key_18(enc, m, b), val);
  verifier.check_present_values();
  // chain(0) → mid-I16(5) → 5×(chain(9) → bottom-I4(2) → 2 leaves)
  // I4: 1 top-chain + 5 depth-9-chains + 5 bottoms = 11
  verifier.assert_node_counts({TestFixture::leaf_count(10), 11, 1, 0, 0});
}

/// Mid-level inode shrinkage with chains above and below.
UNODB_TYPED_TEST(ARTKeyViewFullChainTest, MidLevelInodeShrink) {
  unodb::test::tree_verifier<TypeParam> verifier;
  unodb::key_encoder enc;
  constexpr auto val = unodb::test::get_test_value<TypeParam>(0);

  // 5 mid groups × 2 bottom keys = 10 keys → mid I16(5).
  for (std::uint8_t m = 1; m <= 5; ++m)
    for (std::uint8_t b = 1; b <= 2; ++b)
      verifier.insert(make_key_18(enc, m, b), val);

  // Remove both keys for mid=1 → bottom-I4(2) collapses (I4 shrink),
  // chain(9) collapses (I4 shrink), mid-I16(5) at min_size → I4(4)
  // (I16 shrink).
  verifier.remove(make_key_18(enc, 1, 1));
  verifier.remove(make_key_18(enc, 1, 2));
  verifier.check_present_values();
  // chain(0) → mid-I4(4) → 4×(chain(9) → bottom-I4(2) → 2 leaves)
  // I4: 1 top-chain + 4 depth-9-chains + 4 bottoms + 1 mid = 10
  verifier.assert_node_counts({TestFixture::leaf_count(8), 10, 0, 0, 0});
  verifier.assert_shrinking_inodes({2, 1, 0, 0});
}

#endif  // UNODB_DETAIL_WITH_STATS

// -------------------------------------------------------------------
// Group 10a: Chain remove — key not found / mismatch coverage
// -------------------------------------------------------------------

// Remove non-existent key where chain I4's find_child returns nullptr.
// The chain has one child at dispatch byte 0x01; we try dispatch 0x03.
UNODB_TYPED_TEST(ARTKeyViewFullChainTest, ChainRemoveKeyNotFound) {
  unodb::test::tree_verifier<TypeParam> verifier;
  unodb::key_encoder enc;
  constexpr auto val = unodb::test::get_test_value<TypeParam>(0);

  verifier.insert(make_key(enc, 0x42, 1), val);
  verifier.insert(make_key(enc, 0x42, 2), val);
  verifier.remove(make_key(enc, 0x42, 2));
  // Chain I4 has 1 child at dispatch 0x01.  v=3 → dispatch 0x03.
  UNODB_ASSERT_FALSE(verifier.get_db().remove(make_key(enc, 0x42, 3)));
  verifier.check_present_values();
}

// Remove non-existent key when root is a single leaf.
UNODB_TYPED_TEST(ARTKeyViewFullChainTest, RemoveMissRootIsLeaf) {
  unodb::test::tree_verifier<TypeParam> verifier;
  unodb::key_encoder enc;
  constexpr auto val = unodb::test::get_test_value<TypeParam>(0);

  verifier.insert(make_key(enc, 0x42, 1), val);
  UNODB_ASSERT_FALSE(verifier.get_db().remove(make_key(enc, 0x42, 2)));
  verifier.check_present_values();
}

// Remove key where chain I4's child is a leaf that doesn't match.
// Use a 10-byte key that shares the chain prefix and dispatch byte
// but differs at the leaf level.
UNODB_TYPED_TEST(ARTKeyViewFullChainTest, ChainRemoveLeafMismatch) {
  unodb::test::tree_verifier<TypeParam> verifier;
  unodb::key_encoder enc;
  constexpr auto val = unodb::test::get_test_value<TypeParam>(0);

  verifier.insert(make_key(enc, 0x42, 1), val);
  verifier.insert(make_key(enc, 0x42, 2), val);
  verifier.remove(make_key(enc, 0x42, 2));
  // Chain I4 child is leaf with key [0x42, 0,...,0x01] (9 bytes).
  // Try removing a 10-byte key with same first 9 bytes + suffix.
  // This matches prefix and dispatch but leaf->matches() fails.
  UNODB_ASSERT_FALSE(
      verifier.get_db().remove(make_long_key(enc, 0x42, 1, 0xFF)));
  verifier.check_present_values();
}

#ifdef UNODB_DETAIL_WITH_STATS

// -------------------------------------------------------------------
// Group 10b: Atomic chain cut — structural gap tests
// -------------------------------------------------------------------

// T5: I4(2) collapse with CD=1 chain, remaining child is leaf.
// Tree: root-I4(2: chain→chain→leaf(A), leaf(C))
// Remove A → chain cut, I4 collapses, root becomes leaf(C).
UNODB_TYPED_TEST(ARTKeyViewFullChainTest, ChainCutCD1CollapseToLeaf) {
  unodb::test::tree_verifier<TypeParam> verifier;
  unodb::key_encoder enc;
  constexpr auto val = unodb::test::get_test_value<TypeParam>(0);

  // A and B share tag + 8 bytes → chain at depth 0, chain at depth 8.
  // C has different tag → sibling at root.
  verifier.insert(make_key_11(enc, 0x01, 0x01), val);  // A
  verifier.insert(make_key_11(enc, 0x01, 0x02), val);  // B
  verifier.insert(make_key_11(enc, 0x02, 0x01), val);  // C
  verifier.check_present_values();

  // Remove B: bottom I4(2→1), chain extends.
  verifier.remove(make_key_11(enc, 0x01, 0x02));
  verifier.check_present_values();

  // Remove A: chain cut (CD=1). Root I4(2→1).
  // Surviving child is chain-I4 with 7-byte prefix.  Merge would be
  // 0 + 1 + 7 = 8 > 7 → prefix overflow, no collapse.
  // Tree: root-I4(1) → chain-I4 → leaf(C).
  verifier.remove(make_key_11(enc, 0x01, 0x01));
  verifier.check_present_values();
  verifier.assert_node_counts({TestFixture::leaf_count(1), 2, 0, 0, 0});

  // Remove C: tree empty.
  verifier.remove(make_key_11(enc, 0x02, 0x01));
  verifier.assert_empty();
}

#endif  // UNODB_DETAIL_WITH_STATS

// T7: I4(2) collapse with CD=0 chain, remaining child is inode.
// Remove A → chain cut, I4 collapses, remaining child promoted.
// Use 1-byte keys for B,C so remaining child has short prefix.
UNODB_TYPED_TEST(ARTKeyViewFullChainTest, ChainCutCD0CollapseToInode) {
  unodb::test::tree_verifier<TypeParam> verifier;
  unodb::key_encoder enc;
  constexpr auto val = unodb::test::get_test_value<TypeParam>(0);

  // A: 9-byte key with tag=0x10 → chain at depth 0.
  // B,C: 1-byte keys with tag=0x20, 0x30 → I4(2) at root, no prefix.
  // Root: I4(3: 0x10→chain→leaf(A), 0x20→leaf(B), 0x30→leaf(C))
  // Wait — that's I4(3), not I4(2). For I4(2) collapse we need
  // exactly 2 children. Use B as a subtree:
  // B1,B2: 1-byte keys → but 1-byte keys can't form a subtree.
  //
  // Simpler: use 2-byte keys for B,C sharing first byte.
  // B: [0x20, 0x01], C: [0x20, 0x02] → I4(2: leaf(B), leaf(C))
  // under dispatch 0x20. Root: I4(2: 0x10→chain, 0x20→I4(2: B, C))
  // Root prefix is empty. Remaining child I4(B,C) has empty prefix.
  // Merge: 0 + 1 + 0 = 1 byte → fits.
  verifier.insert(make_key(enc, 0x10, 1), val);  // A (9 bytes)
  verifier.insert(enc.reset()
                      .encode(std::uint8_t{0x20})
                      .encode(std::uint8_t{0x01})
                      .get_key_view(),
                  val);  // B (2 bytes)
  verifier.insert(enc.reset()
                      .encode(std::uint8_t{0x20})
                      .encode(std::uint8_t{0x02})
                      .get_key_view(),
                  val);  // C (2 bytes)
  verifier.check_present_values();

  // Remove A: chain cut (CD=0). Root I4(2→1) collapses.
  verifier.remove(make_key(enc, 0x10, 1));
  verifier.check_present_values();
}

// T8: I4(2) collapse with CD=1 chain, remaining child is inode.
UNODB_TYPED_TEST(ARTKeyViewFullChainTest, ChainCutCD1CollapseToInode) {
  unodb::test::tree_verifier<TypeParam> verifier;
  unodb::key_encoder enc;
  constexpr auto val = unodb::test::get_test_value<TypeParam>(0);

  // A,B share tag=0x01 + 8 bytes → depth-1 chain → I4(2: A, B).
  // D,E have tag=0x02 → I4(2: D, E) subtree.
  // Root: I4(2: 0x01→chain→chain→I4(A,B), 0x02→chain→I4(D,E))
  verifier.insert(make_key_11(enc, 0x01, 0x01), val);  // A
  verifier.insert(make_key_11(enc, 0x01, 0x02), val);  // B
  verifier.insert(make_key_11(enc, 0x02, 0x01), val);  // D
  verifier.insert(make_key_11(enc, 0x02, 0x02), val);  // E
  verifier.check_present_values();

  // Remove B: bottom I4(2→1) under tag=0x01, chain extends.
  verifier.remove(make_key_11(enc, 0x01, 0x02));
  verifier.check_present_values();

  // Remove A: chain cut (CD=1). Root I4(2→1) collapses.
  // Remaining child is the tag=0x02 subtree — prefix merge needed.
  verifier.remove(make_key_11(enc, 0x01, 0x01));
  verifier.check_present_values();
}

// T12: I4(3) with CD=1 chain, just remove entry.
UNODB_TYPED_TEST(ARTKeyViewFullChainTest, ChainCutCD1RemoveFromI4) {
  unodb::test::tree_verifier<TypeParam> verifier;
  unodb::key_encoder enc;
  constexpr auto val = unodb::test::get_test_value<TypeParam>(0);

  // 3 tag groups: 0x01 (chain target), 0x02, 0x03.
  // Root: I4(3: chain→...A, leaf(D), leaf(E))
  verifier.insert(make_key_11(enc, 0x01, 0x01), val);  // A
  verifier.insert(make_key_11(enc, 0x01, 0x02), val);  // B
  verifier.insert(make_key_11(enc, 0x02, 0x01), val);  // D
  verifier.insert(make_key_11(enc, 0x03, 0x01), val);  // E
  verifier.check_present_values();

  // Remove B, then A: chain cut from I4(3→2).
  verifier.remove(make_key_11(enc, 0x01, 0x02));
  verifier.remove(make_key_11(enc, 0x01, 0x01));
  verifier.check_present_values();
}

// T8b: I4(2) collapse with CD=1 chain, remaining child is inode,
// prefix merge fits.  Uses 2-byte sibling keys so the remaining
// child has empty prefix → merge = 0 + 1 + 0 = 1 ≤ 7.
UNODB_TYPED_TEST(ARTKeyViewFullChainTest,
                 ChainCutCD1CollapseToInodeShortPrefix) {
  unodb::test::tree_verifier<TypeParam> verifier;
  unodb::key_encoder enc;
  constexpr auto val = unodb::test::get_test_value<TypeParam>(0);

  // A,B: tag=0x01, 11-byte keys → depth-1 chain → I4(2: A, B).
  verifier.insert(make_key_11(enc, 0x01, 0x01), val);  // A
  verifier.insert(make_key_11(enc, 0x01, 0x02), val);  // B
  // C,D: tag=0x02, 2-byte keys → I4(2: C, D) with empty prefix.
  verifier.insert(enc.reset()
                      .encode(std::uint8_t{0x02})
                      .encode(std::uint8_t{0x01})
                      .get_key_view(),
                  val);  // C
  verifier.insert(enc.reset()
                      .encode(std::uint8_t{0x02})
                      .encode(std::uint8_t{0x02})
                      .get_key_view(),
                  val);  // D
  verifier.check_present_values();

  // Remove B: bottom I4(2→1) under tag=0x01, chain extends.
  verifier.remove(make_key_11(enc, 0x01, 0x02));
  verifier.check_present_values();

  // Remove A: chain cut (CD=1). Root I4(2→1) collapses.
  // Remaining child is I4(C,D) with empty prefix.
  // Merge: root prefix(0) + dispatch(0x02) + child prefix(0) = 1 ≤ 7.
  verifier.remove(make_key_11(enc, 0x01, 0x01));
  verifier.check_present_values();
}

// T6: I4(2) collapse with CD=2 chain, remaining child is leaf.
UNODB_TYPED_TEST(ARTKeyViewFullChainTest, ChainCutCD2CollapseToLeaf) {
  unodb::test::tree_verifier<TypeParam> verifier;
  unodb::key_encoder enc;
  constexpr auto val = unodb::test::get_test_value<TypeParam>(0);

  // 26-byte keys: tag + uint64 + uint64 + uint64 + uint8.
  // Two keys sharing 25 bytes → 3 chain levels (depth 0,8,16).
  verifier.insert(make_key_26(enc, 0x01, 0x01), val);  // A
  verifier.insert(make_key_26(enc, 0x01, 0x02), val);  // B
  verifier.insert(make_key_26(enc, 0x02, 0x01), val);  // sibling
  verifier.check_present_values();

  // Remove B → chain extends. Remove A → CD=2 chain cut.
  verifier.remove(make_key_26(enc, 0x01, 0x02));
  verifier.check_present_values();
  verifier.remove(make_key_26(enc, 0x01, 0x01));
  verifier.check_present_values();

  // Sibling subtree remains: chain(depth 0)→chain(depth 8)→chain(depth 16)
  //   →I4(2: leaf(sib_01), leaf(sib_02))... but we only inserted one sibling.
  // Actually just: root single-child I4 → chain → chain → leaf(sib).
  // Prefix overflow prevents collapse at each level.

  // Remove sibling → empty.
  verifier.remove(make_key_26(enc, 0x02, 0x01));
  verifier.assert_empty();
}

// T9: I4(2) collapse with CD=0, prefix merge overflows.
// The I4 should NOT collapse — remains as single-child I4.
UNODB_TYPED_TEST(ARTKeyViewFullChainTest, ChainCutCD0PrefixOverflow) {
  unodb::test::tree_verifier<TypeParam> verifier;
  unodb::key_encoder enc;
  constexpr auto val = unodb::test::get_test_value<TypeParam>(0);

  // Both children are 9-byte keys with different tags.
  // Root I4 has empty prefix. Each child chain has 7-byte prefix.
  // Collapse would need 0 + 1 + 7 = 8 bytes → overflow.
  verifier.insert(make_key(enc, 0x10, 1), val);  // A (chain→leaf)
  verifier.insert(make_key(enc, 0x10, 2), val);  // B (chain→I4(A,B))
  verifier.insert(make_key(enc, 0x20, 1), val);  // C (chain→leaf)
  verifier.insert(make_key(enc, 0x20, 2), val);  // D (chain→I4(C,D))
  verifier.check_present_values();

  // Remove B → chain under 0x10 extends to leaf(A).
  verifier.remove(make_key(enc, 0x10, 2));
  verifier.check_present_values();

  // Remove A → chain cut. Root I4(2→1). Remaining child is 0x20 chain
  // with 7-byte prefix. Prefix merge overflows → no collapse.
  verifier.remove(make_key(enc, 0x10, 1));
  verifier.check_present_values();

  // C and D still accessible.
  verifier.remove(make_key(enc, 0x20, 1));
  verifier.remove(make_key(enc, 0x20, 2));
  verifier.assert_empty();
}

// T10: I4(2) collapse with CD=1, prefix merge overflows.
UNODB_TYPED_TEST(ARTKeyViewFullChainTest, ChainCutCD1PrefixOverflow) {
  unodb::test::tree_verifier<TypeParam> verifier;
  unodb::key_encoder enc;
  constexpr auto val = unodb::test::get_test_value<TypeParam>(0);

  // tag=0x01: 2 keys sharing 10 bytes → CD=1 chain.
  // tag=0x02: 2 keys → chain with 7-byte prefix.
  // Root I4 has empty prefix. 0x02 child has 7-byte prefix.
  // Collapse: 0 + 1 + 7 = 8 → overflow.
  verifier.insert(make_key_11(enc, 0x01, 0x01), val);
  verifier.insert(make_key_11(enc, 0x01, 0x02), val);
  verifier.insert(make_key_11(enc, 0x02, 0x01), val);
  verifier.insert(make_key_11(enc, 0x02, 0x02), val);
  verifier.check_present_values();

  // Remove both under tag=0x01 → CD=1 chain cut.
  verifier.remove(make_key_11(enc, 0x01, 0x02));
  verifier.remove(make_key_11(enc, 0x01, 0x01));
  verifier.check_present_values();

  // tag=0x02 keys still accessible.
  verifier.remove(make_key_11(enc, 0x02, 0x01));
  verifier.remove(make_key_11(enc, 0x02, 0x02));
  verifier.assert_empty();
}

#ifdef UNODB_DETAIL_WITH_STATS

// T14: I16(min) shrink with CD=1 chain.
UNODB_TYPED_TEST(ARTKeyViewFullChainTest, ChainCutCD1ShrinkI16) {
  unodb::test::tree_verifier<TypeParam> verifier;
  unodb::key_encoder enc;
  constexpr auto val = unodb::test::get_test_value<TypeParam>(0);

  // 5 tag groups → I16(5) at root level (after chain at depth 0).
  // Under tag=0x01: 2 keys → CD=1 chain.
  for (std::uint8_t t = 1; t <= 5; ++t)
    for (std::uint8_t b = 1; b <= 2; ++b)
      verifier.insert(make_key_11(enc, t, b), val);
  verifier.check_present_values();

  // Remove both under tag=0x01 → CD=1 chain cut from I16(5→4) → I4.
  verifier.remove(make_key_11(enc, 0x01, 0x02));
  verifier.remove(make_key_11(enc, 0x01, 0x01));
  verifier.check_present_values();
  // 8 leaves, 4 tag groups each with chain(depth 0)→chain(depth 8)→I4(2).
  // Top-level I4(4) + 4×(chain + bottom-I4) = 1 + 8 = 9 I4s.
  verifier.assert_node_counts({TestFixture::leaf_count(8), 9, 0, 0, 0});
  verifier.assert_shrinking_inodes({2, 1, 0, 0});
}

// T16: I48(min) shrink with CD=1 chain.
UNODB_TYPED_TEST(ARTKeyViewFullChainTest, ChainCutCD1ShrinkI48) {
  unodb::test::tree_verifier<TypeParam> verifier;
  unodb::key_encoder enc;
  constexpr auto val = unodb::test::get_test_value<TypeParam>(0);

  // 17 tag groups → I48(17).
  for (std::uint8_t t = 1; t <= 17; ++t)
    for (std::uint8_t b = 1; b <= 2; ++b)
      verifier.insert(make_key_11(enc, t, b), val);
  verifier.check_present_values();

  // Remove both under tag=0x01 → CD=1 chain cut from I48(17→16) → I16.
  verifier.remove(make_key_11(enc, 0x01, 0x02));
  verifier.remove(make_key_11(enc, 0x01, 0x01));
  verifier.check_present_values();
  // 32 leaves, 16 tag groups each with chain→chain→I4(2).
  // Top-level I16(16) + 16×(chain + bottom-I4) = 0 + 32 = 32 I4s.
  verifier.assert_node_counts({TestFixture::leaf_count(32), 32, 1, 0, 0});
  verifier.assert_shrinking_inodes({2, 0, 1, 0});
}

// T18: I256(min) shrink with CD=1 chain.
UNODB_TYPED_TEST(ARTKeyViewFullChainTest, ChainCutCD1ShrinkI256) {
  unodb::test::tree_verifier<TypeParam> verifier;
  unodb::key_encoder enc;
  constexpr auto val = unodb::test::get_test_value<TypeParam>(0);

  // 49 tag groups → I256(49).
  for (std::uint8_t t = 1; t <= 49; ++t)
    for (std::uint8_t b = 1; b <= 2; ++b)
      verifier.insert(make_key_11(enc, t, b), val);
  verifier.check_present_values();

  // Remove both under tag=0x01 → CD=1 chain cut from I256(49→48) → I48.
  verifier.remove(make_key_11(enc, 0x01, 0x02));
  verifier.remove(make_key_11(enc, 0x01, 0x01));
  verifier.check_present_values();
  // 96 leaves, 48 tag groups each with chain→chain→I4(2).
  // Top-level I48(48) + 48×(chain + bottom-I4) = 0 + 96 = 96 I4s.
  verifier.assert_node_counts({TestFixture::leaf_count(96), 96, 0, 1, 0});
  verifier.assert_shrinking_inodes({2, 0, 0, 1});
}

// T14: Keyless leaf no-collapse guard.
// I4(2) where surviving child is a keyless leaf → collapse blocked.
// Tree: root-I4(2: 0x01→chain→leaf(A), 0x02→chain→leaf(B))
// Remove A → root-I4(2→1).  Surviving child is chain-I4 (inode),
// but that chain's only child is a keyless leaf(B).  The chain-I4
// itself is an inode, so can_collapse checks prefix overflow, not
// the keyless guard.  However, the chain-I4 above leaf(B) is also
// I4(1), and if IT were collapsed, the leaf would become root —
// losing key bytes.  The no-collapse guard fires at the chain-I4
// level, not at root.
//
// To test the guard directly: need I4(2) where one child is removed
// and the other is directly a keyless leaf.  This requires a 1-byte
// key (dispatch byte only, no chain above the leaf).
UNODB_TYPED_TEST(ARTKeyViewFullChainTest, KeylessLeafNoCollapseGuard) {
  unodb::test::tree_verifier<TypeParam> verifier;
  unodb::key_encoder enc;
  constexpr auto val = unodb::test::get_test_value<TypeParam>(0);

  // Two 1-byte keys with different dispatch bytes.
  std::array<std::byte, 1> buf_a{};
  std::array<std::byte, 1> buf_b{};
  UNODB_DETAIL_DISABLE_MSVC_WARNING(26815)
  const auto key_a = copy_key(make_short_key(enc, 0x01), buf_a);
  const auto key_b = copy_key(make_short_key(enc, 0x02), buf_b);
  UNODB_DETAIL_RESTORE_MSVC_WARNINGS()

  verifier.insert(key_a, val);
  verifier.insert(key_b, val);
  verifier.check_present_values();

  // 2 leaves + root-I4.  1-byte keys have no prefix bytes, so no
  // chain I4s are created — leaves go directly into root.
  verifier.assert_node_counts({TestFixture::leaf_count(2), 1, 0, 0, 0});

  // Remove A.  Root-I4(2→1).  Surviving child is leaf(B) (keyless).
  // can_collapse returns false (keyless leaf guard).  Root-I4(1) stays.
  verifier.remove(key_a);
  verifier.check_present_values();

  // Root-I4(1) + 1 leaf.  No collapse.
  verifier.assert_node_counts({TestFixture::leaf_count(1), 1, 0, 0, 0});

  verifier.remove(key_b);
  verifier.assert_empty();
}

// T15: Merge allowed when surviving child is an inode (not keyless leaf).
// I4(2) where one child is a chain subtree, the other is an inode subtree.
// Remove the chain → I4(2→1), surviving child is inode → collapse allowed.
UNODB_TYPED_TEST(ARTKeyViewFullChainTest, CollapseToInodeAllowed) {
  unodb::test::tree_verifier<TypeParam> verifier;
  unodb::key_encoder enc;
  constexpr auto val = unodb::test::get_test_value<TypeParam>(0);

  // A: 9-byte key tag=0x01.
  // B,C: 9-byte keys tag=0x02, different suffixes → I4(2) under 0x02.
  std::array<std::byte, 9> buf_a{};
  std::array<std::byte, 9> buf_b{};
  std::array<std::byte, 9> buf_c{};
  UNODB_DETAIL_DISABLE_MSVC_WARNING(26815)
  const auto key_a = copy_key(make_key(enc, 0x01, 0), buf_a);
  const auto key_b = copy_key(make_key(enc, 0x02, 0), buf_b);
  const auto key_c = copy_key(make_key(enc, 0x02, 1), buf_c);
  UNODB_DETAIL_RESTORE_MSVC_WARNINGS()

  verifier.insert(key_a, val);
  verifier.insert(key_b, val);
  verifier.insert(key_c, val);
  verifier.check_present_values();

  // Remove A.  Root-I4(2→1).  Surviving child under 0x02 is an I4(2)
  // (inode, not leaf).  Prefix merge fits → collapse allowed.
  verifier.remove(key_a);
  verifier.check_present_values();

  // After collapse: root-I4 merged into chain-I4 (prefix overflow
  // prevents further collapse into bottom-I4).
  // Root-chain-I4(1 child) + bottom-I4(2 children) + 2 leaves.
  verifier.assert_node_counts({TestFixture::leaf_count(2), 2, 0, 0, 0});

  verifier.remove(key_b);
  verifier.remove(key_c);
  verifier.assert_empty();
}

#endif  // UNODB_DETAIL_WITH_STATS

// -------------------------------------------------------------------
// Verify tree structures used by concurrent chain cut tests (CT1-CT4).
// These confirm the chain depth and that insert/remove work correctly
// on these key patterns before we add concurrency.

// CT1/CT3 chain: 26-byte keys, 3 chain levels on A's path.  CT3 also
// inserts and removes B first, which leaves A's chain as CT1 builds it.
UNODB_TYPED_TEST(ARTKeyViewFullChainTest, ConcurrentTestTree26Byte) {
  unodb::test::tree_verifier<TypeParam> verifier;
  unodb::key_encoder enc;
  constexpr auto val = unodb::test::get_test_value<TypeParam>(0);

  verifier.insert(make_key_26(enc, 0x10, 0x01), val);  // A
  verifier.insert(make_key_26(enc, 0x10, 0x02), val);  // B
  verifier.insert(make_key_26(enc, 0x20, 0x01), val);  // sib
  verifier.check_present_values();

  verifier.remove(make_key_26(enc, 0x10, 0x02));  // remove B
  verifier.check_present_values();

  verifier.remove(make_key_26(enc, 0x10, 0x01));  // remove A (chain cut)
  verifier.check_present_values();

  // Insert a new key at root level (what CT1's T2 does).
  verifier.insert(make_key_26(enc, 0x30, 0x01), val);
  verifier.check_present_values();
}

// CT2/CT4 chain: 34-byte keys, 4 chain levels on A's path.  CT4 also
// inserts and removes B first, which leaves A's chain as CT2 builds it.
// Also verify that inserting a key diverging at chain[0] works.
UNODB_TYPED_TEST(ARTKeyViewFullChainTest, ConcurrentTestTree34Byte) {
  unodb::test::tree_verifier<TypeParam> verifier;
  unodb::key_encoder enc;
  constexpr auto val = unodb::test::get_test_value<TypeParam>(0);

  constexpr auto X = unodb::test_data::chain_key_filler;
  constexpr auto Z = unodb::test_data::chain_key_filler_alt;

  verifier.insert(make_key_34(enc, 0x10, X, 0x01), val);  // A
  verifier.insert(make_key_34(enc, 0x10, X, 0x02), val);  // B
  verifier.insert(make_key_34(enc, 0x20, X, 0x01), val);  // sib
  verifier.check_present_values();

  verifier.remove(make_key_34(enc, 0x10, X, 0x02));  // remove B
  verifier.check_present_values();

  // Insert T2's key (diverges at chain[0] level, different v1).
  verifier.insert(make_key_34(enc, 0x10, Z, 0x01), val);
  verifier.check_present_values();

  // Remove A (chain cut with T2's key already in tree).
  verifier.remove(make_key_34(enc, 0x10, X, 0x01));
  verifier.check_present_values();
}

#ifdef UNODB_DETAIL_WITH_STATS

// Group 11: Scan through chain with mixed-length keys (GAP E)
// -------------------------------------------------------------------

/// Iterator walks through chain subtree with 9-byte and 10-byte keys.
UNODB_TYPED_TEST(ARTKeyViewFullChainTest, ScanChainMixedLengths) {
  unodb::test::tree_verifier<TypeParam> verifier;
  unodb::key_encoder enc;
  constexpr auto val = unodb::test::get_test_value<TypeParam>(0);

  // 9-byte and 10-byte keys in the same chain subtree.
  // make_key(0x42, v) = 9 bytes.  make_long_key(0x42, v, s) = 10 bytes.
  // Keys must not be in a prefix relationship — use different v values.
  verifier.insert(make_key(enc, 0x42, 1), val);
  verifier.insert(make_key(enc, 0x42, 2), val);
  verifier.insert(make_long_key(enc, 0x42, 3, 0x01), val);
  verifier.insert(make_long_key(enc, 0x42, 4, 0x01), val);
  // check_present_values does a full scan + per-key probe.
  verifier.check_present_values();
  // Chain I4 (prefix) + divergence I4 + chain I4s for each key's suffix
  verifier.assert_node_counts({TestFixture::leaf_count(4), 4, 0, 0, 0});

  // Remove a 10-byte key, verify scan still works.
  verifier.remove(make_long_key(enc, 0x42, 3, 0x01));
  verifier.check_present_values();

  // Remove a 9-byte key.
  verifier.remove(make_key(enc, 0x42, 1));
  verifier.check_present_values();
}

#endif  // UNODB_DETAIL_WITH_STATS

// ===================================================================
// Stack structure validation tests (D5).
//
// Verify that the iterator stack encodes the full key in the inode
// path for can_eliminate_leaf trees (Mode 3).  At each leaf position,
// the concatenation of (prefix + dispatch_byte) across inode entries
// must equal the full encoded key.
// ===================================================================

/// Verify the iterator stack at \a it's current position against the caller's
/// \a expected_key.
///
/// \a expected_key must be the key the test encoded and inserted, not
/// it.get_key(): the iterator's key buffer is written by the same push() that
/// fills the stack, so comparing the two against each other only detects a
/// pop() truncation desync, never a wrong prefix or dispatch byte pushed
/// during descent.
template <class Db>
void verify_stack(const typename Db::iterator& it,
                  unodb::key_view expected_key) {
  UNODB_ASSERT_TRUE(it.valid());
  auto stk = it.test_only_stack();
  UNODB_ASSERT_FALSE(stk.empty());

  // The top entry is a leaf position. child_index is 0xFF there only as a
  // placeholder, and 0xFF is a valid child index in basic_inode_48 and
  // basic_inode_256, so the flag is the discriminator and it is not.
  UNODB_EXPECT_TRUE(stk.back().is_packed_value);

  const auto inode_end = stk.size() - 1;
  for (std::size_t i = 0; i < inode_end; ++i) {
    UNODB_EXPECT_NE(stk[i].node.type(), unodb::node_type::LEAF);
  }

  // Reconstruct key from inode prefix+dispatch bytes.
  std::vector<std::byte> reconstructed;
  for (std::size_t i = 0; i < inode_end; ++i) {
    const auto prefix = stk[i].prefix.get_key_view();
    for (std::size_t j = 0; j < prefix.size(); ++j)
      reconstructed.push_back(prefix[j]);
    reconstructed.push_back(stk[i].key_byte);
  }
  UNODB_ASSERT_THAT(reconstructed, ::testing::ElementsAreArray(expected_key));

  // Independently, the key the iterator reports must be the inserted one too.
  UNODB_ASSERT_THAT(it.get_key().view(),
                    ::testing::ElementsAreArray(expected_key));
}

/// Direction argument for verify_scan().
enum class scan_direction : std::uint8_t { forward, reverse };

/// Scan \a db in \a direction, verifying the stack at every position against
/// the correspondingly ordered element of \a expected.
///
/// Asserts the number of positions visited, so a scan that stops early or
/// never starts fails rather than silently verifying nothing.
template <class Db>
void verify_scan(Db& db, std::span<const unodb::key_view> expected,
                 scan_direction direction) {
  auto it = db.test_only_iterator();
  std::size_t count = 0;
  if (direction == scan_direction::forward) {
    for (it.first(); it.valid(); it.next()) {
      UNODB_ASSERT_LT(count, expected.size());
      verify_stack<Db>(it, expected[count]);
      ++count;
    }
  } else {
    for (it.last(); it.valid(); it.prior()) {
      UNODB_ASSERT_LT(count, expected.size());
      verify_stack<Db>(it, expected[expected.size() - 1 - count]);
      ++count;
    }
  }
  UNODB_EXPECT_EQ(count, expected.size());
}

/// Two keys sharing a long prefix (chain structure).
UNODB_TYPED_TEST(ARTKeyViewFullChainTest, StackStructureTwoChainKeys) {
  if constexpr (!TypeParam::has_heap) {
    std::optional<TypeParam> db_opt;
    this->make_db(db_opt);
    UNODB_DETAIL_DISABLE_MSVC_WARNING(26830)
    auto& db = *db_opt;  // NOLINT(bugprone-unchecked-optional-access)
    UNODB_DETAIL_RESTORE_MSVC_WARNINGS()
    unodb::key_encoder enc;
    constexpr auto val = unodb::test::get_test_value<TypeParam>(0);

    std::array<std::byte, 9> buf_a{};
    std::array<std::byte, 9> buf_b{};
    UNODB_DETAIL_DISABLE_MSVC_WARNING(26815)
    const auto key_a = copy_key(make_key(enc, 0x01, 100), buf_a);
    const auto key_b = copy_key(make_key(enc, 0x01, 200), buf_b);
    UNODB_DETAIL_RESTORE_MSVC_WARNINGS()

    UNODB_ASSERT_TRUE(this->do_insert(db, key_a, val));
    UNODB_ASSERT_TRUE(this->do_insert(db, key_b, val));

    const std::array<unodb::key_view, 2> expected{key_a, key_b};
    verify_scan<TypeParam>(db, expected, scan_direction::forward);
  }
}

/// Three keys with different first bytes (wide I4, no chain).
UNODB_TYPED_TEST(ARTKeyViewFullChainTest, StackStructureWideNode) {
  if constexpr (!TypeParam::has_heap) {
    std::optional<TypeParam> db_opt;
    this->make_db(db_opt);
    UNODB_DETAIL_DISABLE_MSVC_WARNING(26830)
    auto& db = *db_opt;  // NOLINT(bugprone-unchecked-optional-access)
    UNODB_DETAIL_RESTORE_MSVC_WARNINGS()
    unodb::key_encoder enc;
    constexpr auto val = unodb::test::get_test_value<TypeParam>(0);

    std::array<std::byte, 1> ba{};
    std::array<std::byte, 1> bb{};
    std::array<std::byte, 1> bc{};
    UNODB_DETAIL_DISABLE_MSVC_WARNING(26815)
    const auto ka = copy_key(make_short_key(enc, 0x10), ba);
    const auto kb = copy_key(make_short_key(enc, 0x20), bb);
    const auto kc = copy_key(make_short_key(enc, 0x30), bc);
    UNODB_DETAIL_RESTORE_MSVC_WARNINGS()

    UNODB_ASSERT_TRUE(this->do_insert(db, ka, val));
    UNODB_ASSERT_TRUE(this->do_insert(db, kb, val));
    UNODB_ASSERT_TRUE(this->do_insert(db, kc, val));

    const std::array<unodb::key_view, 3> expected{ka, kb, kc};
    verify_scan<TypeParam>(db, expected, scan_direction::forward);
  }
}

/// Second insert with different tag must also create a full chain.
UNODB_TYPED_TEST(ARTKeyViewFullChainTest, StackStructureSecondInsertChain) {
  if constexpr (!TypeParam::has_heap) {
    std::optional<TypeParam> db_opt;
    this->make_db(db_opt);
    UNODB_DETAIL_DISABLE_MSVC_WARNING(26830)
    auto& db = *db_opt;  // NOLINT(bugprone-unchecked-optional-access)
    UNODB_DETAIL_RESTORE_MSVC_WARNINGS()
    unodb::key_encoder enc;
    constexpr auto val = unodb::test::get_test_value<TypeParam>(0);

    std::array<std::byte, 9> buf_a{};
    std::array<std::byte, 9> buf_b{};
    UNODB_DETAIL_DISABLE_MSVC_WARNING(26815)
    const auto ka = copy_key(make_key(enc, 0x01, 0), buf_a);
    const auto kb = copy_key(make_key(enc, 0x02, 0), buf_b);
    UNODB_DETAIL_RESTORE_MSVC_WARNINGS()

    UNODB_ASSERT_TRUE(this->do_insert(db, ka, val));
    UNODB_ASSERT_TRUE(this->do_insert(db, kb, val));

    const std::array<unodb::key_view, 2> expected{ka, kb};
    verify_scan<TypeParam>(db, expected, scan_direction::forward);
  }
}

/// Forward and reverse scan, verify stack at every position.
UNODB_TYPED_TEST(ARTKeyViewFullChainTest, StackStructureFullScan) {
  if constexpr (!TypeParam::has_heap) {
    std::optional<TypeParam> db_opt;
    this->make_db(db_opt);
    UNODB_DETAIL_DISABLE_MSVC_WARNING(26830)
    auto& db = *db_opt;  // NOLINT(bugprone-unchecked-optional-access)
    UNODB_DETAIL_RESTORE_MSVC_WARNINGS()
    unodb::key_encoder enc;
    constexpr auto val = unodb::test::get_test_value<TypeParam>(0);

    struct kh {
      std::array<std::byte, 18> buf{};
      std::size_t len{};
      [[nodiscard]] unodb::key_view kv() const noexcept {
        return {buf.data(), len};
      }
    };
    auto make = [&](std::uint8_t tag, std::uint64_t v) {
      kh h;
      const auto k = make_key(enc, tag, v);
      std::ignore = std::ranges::copy(k, h.buf.begin());
      h.len = k.size();
      UNODB_DETAIL_DISABLE_CLANG_21_WARNING("-Wnrvo")
      return h;
      UNODB_DETAIL_RESTORE_CLANG_21_WARNINGS()
    };

    const auto k1 = make(0x01, 100);
    const auto k2 = make(0x01, 200);
    const auto k3 = make(0x02, 300);
    const auto k4 = make(0x03, 0);

    UNODB_ASSERT_TRUE(this->do_insert(db, k1.kv(), val));
    UNODB_ASSERT_TRUE(this->do_insert(db, k2.kv(), val));
    UNODB_ASSERT_TRUE(this->do_insert(db, k3.kv(), val));
    UNODB_ASSERT_TRUE(this->do_insert(db, k4.kv(), val));

    const std::array<unodb::key_view, 4> expected{k1.kv(), k2.kv(), k3.kv(),
                                                  k4.kv()};
    verify_scan<TypeParam>(db, expected, scan_direction::forward);
    verify_scan<TypeParam>(db, expected, scan_direction::reverse);
  }
}

/// Dumping an iterator at a leaf position prints the packed value instead of
/// dereferencing it as a node.
UNODB_TYPED_TEST(ARTKeyViewFullChainTest, IteratorDumpPrintsPackedValue) {
  if constexpr (!TypeParam::has_heap) {
    std::optional<TypeParam> db_opt;
    this->make_db(db_opt);
    UNODB_DETAIL_DISABLE_MSVC_WARNING(26830)
    auto& db = *db_opt;  // NOLINT(bugprone-unchecked-optional-access)
    UNODB_DETAIL_RESTORE_MSVC_WARNINGS()
    unodb::key_encoder enc;
    // The low bits of 1 read as an I4 tag, so dumping it as a node would
    // dereference null.
    constexpr typename TypeParam::value_type val{1};
    UNODB_ASSERT_TRUE(this->do_insert(db, make_short_key(enc, 0x01), val));

    auto it = db.test_only_iterator();
    it.first();
    UNODB_ASSERT_TRUE(it.valid());
    std::ostringstream dump;
    it.dump(dump);
    UNODB_ASSERT_THAT(dump.str(), ::testing::HasSubstr("packed value = 1\n"));
  }
}

// Empty key_view must be rejected (not UB).
UNODB_DETAIL_DISABLE_MSVC_WARNING(26440)
UNODB_TYPED_TEST(ARTKeyViewFullChainTest, EmptyKeyRejected) {
  std::optional<TypeParam> db_opt;
  this->make_db(db_opt);
  UNODB_DETAIL_DISABLE_MSVC_WARNING(26830)
  auto& db = *db_opt;  // NOLINT(bugprone-unchecked-optional-access)
  UNODB_DETAIL_RESTORE_MSVC_WARNINGS()
  const std::byte empty_buf{};
  const unodb::key_view empty_key{&empty_buf, 0};
  UNODB_ASSERT_THROW(
      std::ignore = this->do_insert(db, empty_key,
                                    unodb::test::get_test_value<TypeParam>(0)),
      std::length_error);
  UNODB_ASSERT_TRUE(db.empty());

  // get and remove return sentinel values for empty key (get is noexcept).
  UNODB_ASSERT_FALSE(TypeParam::key_found(db.get(empty_key)));
  UNODB_ASSERT_FALSE(db.remove(empty_key));

  // scan_from with empty key on non-empty tree: visits all entries (fwd).
  unodb::key_encoder enc;
  UNODB_ASSERT_TRUE(this->do_insert(db, make_short_key(enc, 0x01),
                                    unodb::test::get_test_value<TypeParam>(1)));
  UNODB_ASSERT_TRUE(this->do_insert(db, make_short_key(enc, 0x02),
                                    unodb::test::get_test_value<TypeParam>(2)));
  std::size_t count{0};
  db.scan_from(empty_key, [&count](const auto& /*v*/) {
    ++count;
    return false;
  });
  UNODB_ASSERT_EQ(count, 2);
}
UNODB_DETAIL_RESTORE_MSVC_WARNINGS()

// Regression test: scan_range with 1000 compound float keys must return
// results in encoded key order.  A bug in keybuf_.pop() treated child_index
// 0xFF as a VIS sentinel even when can_eliminate_leaf was false, corrupting
// the reconstructed key during iterator ascent.
UNODB_DETAIL_DISABLE_MSVC_WARNING(26426)
UNODB_DETAIL_DISABLE_MSVC_WARNING(26409)
UNODB_DETAIL_DISABLE_MSVC_WARNING(26818)
UNODB_DETAIL_DISABLE_MSVC_WARNING(6326)
UNODB_DETAIL_DISABLE_MSVC_WARNING(26455)
// size_t == uint64_t on Linux but not macOS; casts are needed for portability.
UNODB_DETAIL_DISABLE_GCC_WARNING("-Wuseless-cast")
TEST(ARTKeyViewValueViewTest, ScanRangeFloatCompoundKeyOrder) {
  unodb::db<unodb::key_view, unodb::value_view> db;
  unodb::key_encoder enc;
  constexpr std::uint8_t flag = 0x76;
  constexpr float step = 100.0F / 1000.0F;
  constexpr std::uint64_t dummy_val = 42;
  UNODB_DETAIL_DISABLE_MSVC_WARNING(26490)
  const unodb::value_view val{reinterpret_cast<const std::byte*>(&dummy_val),
                              sizeof(dummy_val)};
  UNODB_DETAIL_RESTORE_MSVC_WARNINGS()

  for (int i = 0; i < 1000; i++) {
    enc.reset();
    enc.encode(step * static_cast<float>(i));
    enc.encode(flag);
    enc.encode(static_cast<std::uint64_t>(i));
    ASSERT_TRUE(db.insert(enc.get_key_view(), val));
  }

  unodb::key_encoder e1;
  unodb::key_encoder e2;
  e1.reset();
  e1.encode(0.0F);
  e1.encode(std::uint8_t{0});
  e1.encode(std::uint64_t{0});
  e2.reset();
  e2.encode(100.0F);
  e2.encode(std::uint8_t{0xFF});
  e2.encode(~std::uint64_t{0});

  float prev = -1.0F;
  int count = 0;
  db.scan_range(e1.get_key_view(), e2.get_key_view(), [&](auto& v) {
    unodb::key_decoder dec(v.get_key());
    float decoded{};
    dec.decode(decoded);
    EXPECT_GE(decoded, prev);
    prev = decoded;
    count++;
    return false;
  });
  EXPECT_EQ(count, 1000);
}

// Regression test: compound key insert must not crash under GCC -O2 strict
// aliasing.  After add_to_nonfull inserts a leaf, the full_key_in_inode_path
// code calls find_child to locate the slot for chain wrapping.  GCC 12+ at -O2
// can optimize away the re-read of inode data (strict aliasing / #700),
// causing find_child to return nullptr and crash.  This test exercises the
// exact pattern: 6 compound keys (float + uint8 + uint64) that diverge at
// different prefix depths, forcing inode splits.
UNODB_DETAIL_DISABLE_MSVC_WARNING(26455)
TEST(KeyViewFullChainRegression, CompoundKeyInsertStrictAliasing) {
  unodb::db<unodb::key_view, unodb::value_view> db;
  unodb::key_encoder enc;
  const std::array<float, 6> values = {-100.0F, -1.0F,  0.0F,
                                       1.0F,    100.0F, 1000.0F};
  constexpr std::uint8_t flag = 0x76;

  for (std::size_t i = 0; i < values.size(); ++i) {
    enc.reset();
    enc.encode(values[i]);
    enc.encode(flag);
    enc.encode(static_cast<std::uint64_t>(i));
    const auto key = enc.get_key_view();
    UNODB_DETAIL_DISABLE_MSVC_WARNING(26490)
    const auto val =
        unodb::value_view(reinterpret_cast<const std::byte*>(&i), sizeof(i));
    UNODB_DETAIL_RESTORE_MSVC_WARNINGS()
    ASSERT_TRUE(db.insert(key, val)) << "insert failed at i=" << i;
  }

  for (std::size_t i = 0; i < values.size(); ++i) {
    enc.reset();
    enc.encode(values[i]);
    enc.encode(flag);
    enc.encode(static_cast<std::uint64_t>(i));
    ASSERT_TRUE(db.get(enc.get_key_view()).has_value())
        << "get failed at i=" << i;
  }
}
UNODB_DETAIL_RESTORE_MSVC_WARNINGS()

// Regression: scan key reconstruction with 0xFF child index in VIS trees.
// The iterator used child_index==0xFF as a sentinel for value-in-slot entries,
// but 0xFF is a valid child index.  With enough compound keys the c1 subtree
// inode fills all 256 child slots including 0xFF, causing pop() to skip keybuf
// truncation and corrupt every subsequent reconstructed key.
UNODB_TYPED_TEST(ARTKeyViewFullChainTest, ScanKeyReconstructionFF) {
  std::optional<TypeParam> db_opt;
  this->make_db(db_opt);
  UNODB_DETAIL_DISABLE_MSVC_WARNING(26830)
  auto& db = *db_opt;  // NOLINT(bugprone-unchecked-optional-access)
  UNODB_DETAIL_RESTORE_MSVC_WARNINGS()
  constexpr int N = 321;  // enough to span the c1->c2 encoded-float boundary
  constexpr float step = 100.0F / 1000.0F;

  for (int i = 0; i < N; ++i) {
    unodb::key_encoder enc;
    enc.encode(step * static_cast<float>(i));
    enc.encode(static_cast<std::uint8_t>(0x76));
    enc.encode(static_cast<std::uint64_t>(i));
    ASSERT_TRUE(
        this->do_insert(db, enc.get_key_view(), static_cast<std::uint64_t>(i)));
  }

  int count = 0;
  float prev = -1.0F;
  UNODB_DETAIL_DISABLE_MSVC_WARNING(26440)
  db.scan([&](auto& v) {
    const auto tkv = v.get_key();
    EXPECT_EQ(tkv.size(), 13U) << "wrong key size at index " << count;
    unodb::key_decoder dec(unodb::key_view(tkv.data(), tkv.size()));
    float val{};
    dec.decode(val);
    EXPECT_GE(val, prev) << "order violation at index " << count;
    prev = val;
    ++count;
    return false;
  });
  UNODB_DETAIL_RESTORE_MSVC_WARNINGS()
  EXPECT_EQ(count, N);
}

// Regression: C6 — VIS value bitmask not shifted on sorted-array insert.
//
// When inserting into inode_4 or inode_16 (sorted key arrays), children at
// positions >= insert_pos are shifted right. The value bitmask must be shifted
// to match. Without the fix, a packed value at position N keeps its bit at N
// even though the value moved to N+1, causing is_value_in_slot to misidentify
// entries.
//
// Trigger: keys that share a 7-byte prefix and differ only in the last byte.
// In VIS mode with full_key_in_inode_path, these land as packed values in the
// same bottom-level I4. Insert in descending last-byte order so each insert
// shifts prior entries right.
UNODB_TYPED_TEST(ARTKeyViewFullChainTest,
                 BitmaskShiftOnInsertBeforePackedValue) {
  unodb::test::tree_verifier<TypeParam> verifier;
  unodb::key_encoder enc;

  // Keys share first 7 bytes (0x80,0,0,0,0,0,0), differ at byte 7.
  // Insert higher byte first, then lower — forces shift in the leaf I4.
  verifier.insert(enc.reset().encode(std::uint64_t{2}).get_key_view(), 200);
  verifier.check_present_values();

  verifier.insert(enc.reset().encode(std::uint64_t{1}).get_key_view(), 100);
  verifier.check_present_values();
}

// Same scenario but with 4 packed values (fills an I4) plus removal.
UNODB_TYPED_TEST(ARTKeyViewFullChainTest, BitmaskShiftMultiplePackedValues) {
  unodb::test::tree_verifier<TypeParam> verifier;
  unodb::key_encoder enc;

  // Insert in descending order so each insert shifts all prior entries.
  verifier.insert(enc.reset().encode(std::uint64_t{4}).get_key_view(), 40);
  verifier.insert(enc.reset().encode(std::uint64_t{3}).get_key_view(), 30);
  verifier.insert(enc.reset().encode(std::uint64_t{2}).get_key_view(), 20);
  verifier.insert(enc.reset().encode(std::uint64_t{1}).get_key_view(), 10);
  verifier.check_present_values();

  // Verify removal works (remove also shifts bitmask via remove_at).
  verifier.remove(enc.reset().encode(std::uint64_t{2}).get_key_view());
  verifier.check_present_values();
}

// Regression test for the P8 crash: 200 random 4-byte float keys exercise
// deep I4/I16/I48 trees with mixed packed-value and chain children.  The
// short keys (4 bytes) mean the full key fits in the inode path, so every
// child is either a packed value or a chain — stressing the bitmask logic
// across add_to_nonfull, grow, and remove.
UNODB_TYPED_TEST(ARTKeyViewFullChainTest, RandomShortFloatKeys) {
  unodb::test::tree_verifier<TypeParam> verifier;
  unodb::key_encoder enc;
  std::mt19937_64 rng(42);  // NOLINT(cert-msc32-c,cert-msc51-cpp)
  std::uniform_real_distribution<float> fdist(0.0F, 1e6F);
  for (int i = 0; i < 200; ++i) {
    const float v = fdist(rng);
    verifier.insert(enc.reset().encode(v).get_key_view(),
                    static_cast<std::uint64_t>(i));
  }
  verifier.check_present_values();

  // Remove every other key and re-verify.
  rng.seed(42);  // NOLINT(cert-msc32-c,cert-msc51-cpp)
  for (int i = 0; i < 200; ++i) {
    const float v = fdist(rng);
    if (i % 2 == 0) {
      verifier.remove(enc.reset().encode(v).get_key_view());
    }
  }
  verifier.check_present_values();
}
UNODB_DETAIL_RESTORE_MSVC_WARNINGS()
UNODB_DETAIL_RESTORE_MSVC_WARNINGS()
UNODB_DETAIL_RESTORE_MSVC_WARNINGS()
UNODB_DETAIL_RESTORE_MSVC_WARNINGS()
UNODB_DETAIL_RESTORE_MSVC_WARNINGS()
UNODB_DETAIL_RESTORE_GCC_WARNINGS()

// -------------------------------------------------------------------
// Coverage gap tests: VIS paths not exercised by existing tests.
// -------------------------------------------------------------------

// Exercise clear_value_bit for I16: insert >4 VIS children, remove one.
UNODB_TYPED_TEST(ARTKeyViewFullChainTest, ClearValueBitI16) {
  unodb::test::tree_verifier<TypeParam> verifier;
  unodb::key_encoder enc;
  constexpr auto val = unodb::test::get_test_value<TypeParam>(0);

  // 5 keys with different first bytes → root grows to I16.
  for (std::uint8_t i = 1; i <= 5; ++i)
    verifier.insert(make_key(enc, i, 1), val);
  verifier.check_present_values();

  // Remove one VIS child from the I16.
  verifier.remove(make_key(enc, 3, 1));
  verifier.check_present_values();
}

// Exercise clear_value_bit for I48: insert >16 VIS children, remove one.
UNODB_TYPED_TEST(ARTKeyViewFullChainTest, ClearValueBitI48) {
  unodb::test::tree_verifier<TypeParam> verifier;
  unodb::key_encoder enc;
  constexpr auto val = unodb::test::get_test_value<TypeParam>(0);

  for (std::uint8_t i = 1; i <= 17; ++i)
    verifier.insert(make_key(enc, i, 1), val);
  verifier.check_present_values();

  verifier.remove(make_key(enc, 10, 1));
  verifier.check_present_values();
}

// Exercise clear_value_bit for I256: insert >48 VIS children, remove one.
UNODB_TYPED_TEST(ARTKeyViewFullChainTest, ClearValueBitI256) {
  unodb::test::tree_verifier<TypeParam> verifier;
  unodb::key_encoder enc;
  constexpr auto val = unodb::test::get_test_value<TypeParam>(0);

  for (std::uint8_t i = 1; i <= 49; ++i)
    verifier.insert(make_key(enc, i, 1), val);
  verifier.check_present_values();

  verifier.remove(make_key(enc, 25, 1));
  verifier.check_present_values();
}

// Exercise can_collapse with VIS remaining child: I4 with 2 children,
// remove the non-VIS child (an inode subtree), leaving 1 VIS child.
// The I4 should NOT collapse because the remaining child is a packed value.
UNODB_TYPED_TEST(ARTKeyViewFullChainTest, CollapseBlockedByVISChild) {
  unodb::test::tree_verifier<TypeParam> verifier;
  unodb::key_encoder enc;
  constexpr auto val = unodb::test::get_test_value<TypeParam>(0);

  // Key A: short (1 byte) → becomes VIS child of root I4.
  verifier.insert(make_short_key(enc, 0x10), val);
  // Keys B,C: share prefix → create an inode subtree under root I4.
  verifier.insert(make_key(enc, 0x20, 1), val);
  verifier.insert(make_key(enc, 0x20, 2), val);
  verifier.check_present_values();

  // Remove both B,C → root I4 has 1 remaining child (VIS key A).
  verifier.remove(make_key(enc, 0x20, 1));
  verifier.remove(make_key(enc, 0x20, 2));
  verifier.check_present_values();
}

// Exercise scan_from with non-matching key to trigger gte/lte backtracking.
// This covers art.hpp descend_left/descend_right in scan_from.
UNODB_TYPED_TEST(ARTKeyViewFullChainTest, ScanFromBacktracking) {
  std::optional<TypeParam> db_opt;
  this->make_db(db_opt);
  UNODB_DETAIL_DISABLE_MSVC_WARNING(26830)
  auto& db = *db_opt;  // NOLINT(bugprone-unchecked-optional-access)
  UNODB_DETAIL_RESTORE_MSVC_WARNINGS()
  unodb::key_encoder enc;
  constexpr auto val = unodb::test::get_test_value<TypeParam>(0);

  // Insert keys at 0x10 and 0x30 — gap at 0x20.
  std::ignore = this->do_insert(db, make_key(enc, 0x10, 1), val);
  std::ignore = this->do_insert(db, make_key(enc, 0x30, 1), val);

  // Forward scan_from 0x20: no exact match, must backtrack and find 0x30.
  {
    int count = 0;
    db.scan_from(
        make_key(enc, 0x20, 1),
        [&count](const auto& /*v*/) {
          ++count;
          return false;
        },
        /*fwd=*/true);
    UNODB_EXPECT_EQ(count, 1);  // should find 0x30
  }

  // Reverse scan_from 0x20: no exact match, must backtrack and find 0x10.
  {
    int count = 0;
    db.scan_from(
        make_key(enc, 0x20, 1),
        [&count](const auto& /*v*/) {
          ++count;
          return false;
        },
        /*fwd=*/false);
    UNODB_EXPECT_EQ(count, 1);  // should find 0x10
  }
}

// Exercise prefix split without chain (short key diverges from inode prefix).
// Covers art.hpp pack_value in the "no chain needed" path.
UNODB_TYPED_TEST(ARTKeyViewFullChainTest, PrefixSplitNoChain) {
  unodb::test::tree_verifier<TypeParam> verifier;
  unodb::key_encoder enc;
  constexpr auto val = unodb::test::get_test_value<TypeParam>(0);

  // Insert two 9-byte keys sharing a 7-byte prefix → creates chain inode.
  // make_key(0x42, 1) = [0x42, 0,0,0,0,0,0,0, 0x01]
  // make_key(0x42, 2) = [0x42, 0,0,0,0,0,0,0, 0x02]
  verifier.insert(make_key(enc, 0x42, 1), val);
  verifier.insert(make_key(enc, 0x42, 2), val);

  // Insert a 2-byte key [0x42, 0xFF] that shares byte 0 with the inode prefix
  // but diverges at byte 1 (0xFF vs 0x00). chain_start = 0+1+1 = 2 >= 2,
  // so the "no chain needed" prefix-split path is taken.
  verifier.insert(enc.reset()
                      .encode(static_cast<std::uint8_t>(0x42))
                      .encode(static_cast<std::uint8_t>(0xFF))
                      .get_key_view(),
                  val);

  verifier.check_present_values();
}

// Exercise VIS push_leaf in iterator next()/prior() and
// left/right_most_traversal. Uses short keys (1-byte) that become VIS children
// directly in the root inode, mixed with a long key (9-byte) that creates a
// chain subtree.  Scanning across the boundary between chain subtree and VIS
// sibling exercises descend_left/right.
UNODB_TYPED_TEST(ARTKeyViewFullChainTest, ScanMixedVISAndChainChildren) {
  std::optional<TypeParam> db_opt;
  this->make_db(db_opt);
  UNODB_DETAIL_DISABLE_MSVC_WARNING(26830)
  auto& db = *db_opt;  // NOLINT(bugprone-unchecked-optional-access)
  UNODB_DETAIL_RESTORE_MSVC_WARNINGS()
  unodb::key_encoder enc;
  constexpr auto val = unodb::test::get_test_value<TypeParam>(0);

  // Short VIS keys at 0x10 and 0x30 (1 byte each).
  std::ignore = this->do_insert(db, make_short_key(enc, 0x10), val);
  std::ignore = this->do_insert(db, make_short_key(enc, 0x30), val);
  // Long chain key at 0x20 (9 bytes) — between the two VIS keys.
  std::ignore = this->do_insert(db, make_key(enc, 0x20, 1), val);

  // Forward scan: first() lands on 0x10 (VIS), next() goes to 0x20 (chain),
  // next() goes to 0x30 (VIS sibling — hits push_leaf in next()).
  {
    auto it = db.test_only_iterator();
    int count = 0;
    for (it.first(); it.valid(); it.next()) ++count;
    UNODB_EXPECT_EQ(count, 3);
  }

  // Reverse scan: last() lands on 0x30 (VIS), prior() goes to 0x20 (chain),
  // prior() goes to 0x10 (VIS sibling — hits push_leaf in prior()).
  {
    auto it = db.test_only_iterator();
    int count = 0;
    for (it.last(); it.valid(); it.prior()) ++count;
    UNODB_EXPECT_EQ(count, 3);
  }

  // scan_from with non-existent key 0x25 (between 0x20 chain and 0x30 VIS).
  // Forward: gte backtrack finds 0x30 (VIS) — hits descend_left VIS path.
  {
    int count = 0;
    db.scan_from(
        make_short_key(enc, 0x25),
        [&count](const auto& /*v*/) {
          ++count;
          return false;
        },
        /*fwd=*/true);
    UNODB_EXPECT_EQ(count, 1);  // finds 0x30
  }

  // Reverse scan_from 0x25: lte backtrack finds 0x20 (chain) — then prior()
  // reaches 0x10 (VIS).
  {
    int count = 0;
    db.scan_from(
        make_short_key(enc, 0x25),
        [&count](const auto& /*v*/) {
          ++count;
          return false;
        },
        /*fwd=*/false);
    UNODB_EXPECT_EQ(count, 2);  // finds 0x20 and 0x10
  }
}

// Exercise get_val() on VIS children — unpack_value path.
UNODB_TYPED_TEST(ARTKeyViewFullChainTest, GetValOnVISChild) {
  std::optional<TypeParam> db_opt;
  this->make_db(db_opt);
  UNODB_DETAIL_DISABLE_MSVC_WARNING(26830)
  auto& db = *db_opt;  // NOLINT(bugprone-unchecked-optional-access)
  UNODB_DETAIL_RESTORE_MSVC_WARNINGS()
  unodb::key_encoder enc;
  constexpr auto val = unodb::test::get_test_value<TypeParam>(0);

  std::ignore = this->do_insert(db, make_short_key(enc, 0x10), val);
  std::ignore = this->do_insert(db, make_short_key(enc, 0x20), val);

  // Scan and read values — exercises unpack_value in get_val().
  int count = 0;
  db.scan([&](const auto& visitor) {
    if constexpr (!TypeParam::has_heap) {
      UNODB_EXPECT_EQ(visitor.get_value(), val);
    } else {
      std::ignore = visitor.get_value();  // Just verify it doesn't crash.
    }
    ++count;
    return false;
  });
  UNODB_EXPECT_EQ(count, 2);
}

// Exercise OLC dispatch-byte collision: two keys sharing >7 prefix bytes
// with the same dispatch byte, forcing chain creation and restart.
UNODB_TYPED_TEST(ARTKeyViewFullChainTest, DispatchByteCollision) {
  unodb::test::tree_verifier<TypeParam> verifier;
  unodb::key_encoder enc;
  constexpr auto val = unodb::test::get_test_value<TypeParam>(0);

  // make_key(0x42, 1) = [0x42, 0,0,0,0,0,0,0, 0x01] (9 bytes)
  // make_key(0x42, 2) = [0x42, 0,0,0,0,0,0,0, 0x02] (9 bytes)
  // These share 8 bytes (> key_prefix_capacity=7) and byte[7]=0x00 is the
  // same dispatch byte.  This triggers the dispatch-byte collision path.
  verifier.insert(make_key(enc, 0x42, 1), val);
  verifier.insert(make_key(enc, 0x42, 2), val);
  verifier.check_present_values();

  // Add a third key with same collision pattern.
  verifier.insert(make_key(enc, 0x42, 3), val);
  verifier.check_present_values();

  // Remove and verify.
  verifier.remove(make_key(enc, 0x42, 2));
  verifier.check_present_values();
}

// scan_from backtracking to a VIS child — exercises descend_left and
// descend_right with is_value_in_slot true.
UNODB_TYPED_TEST(ARTKeyViewFullChainTest, ScanFromBacktrackToVIS) {
  std::optional<TypeParam> db_opt;
  this->make_db(db_opt);
  UNODB_DETAIL_DISABLE_MSVC_WARNING(26830)
  auto& db = *db_opt;  // NOLINT(bugprone-unchecked-optional-access)
  UNODB_DETAIL_RESTORE_MSVC_WARNINGS()
  unodb::key_encoder enc;
  constexpr auto val = unodb::test::get_test_value<TypeParam>(0);

  // VIS at 0x10, chain at 0x20, VIS at 0x30.
  std::ignore = this->do_insert(db, make_short_key(enc, 0x10), val);
  std::ignore = this->do_insert(db, make_key(enc, 0x20, 1), val);
  std::ignore = this->do_insert(db, make_short_key(enc, 0x30), val);

  // Forward scan_from 0x25: nxt(0x25) → 0x30 (VIS) → descend_left hits VIS.
  {
    int count = 0;
    db.scan_from(
        make_short_key(enc, 0x25),
        [&count](const auto& /*v*/) {
          ++count;
          return false;
        },
        /*fwd=*/true);
    UNODB_EXPECT_EQ(count, 1);  // 0x30
  }

  // Reverse scan_from 0x15: prior(0x15) → 0x10 (VIS) → descend_right hits VIS.
  {
    int count = 0;
    db.scan_from(
        make_short_key(enc, 0x15),
        [&count](const auto& /*v*/) {
          ++count;
          return false;
        },
        /*fwd=*/false);
    UNODB_EXPECT_EQ(count, 1);  // 0x10
  }

  // Exact scan_from on VIS child 0x30: exercises is_value_in_slot in seek.
  {
    int count = 0;
    db.scan_from(
        make_short_key(enc, 0x30),
        [&count](const auto& /*v*/) {
          ++count;
          return false;
        },
        /*fwd=*/true);
    UNODB_EXPECT_EQ(count, 1);  // 0x30 exact match
  }

  // Reverse exact scan_from on VIS child 0x10.
  {
    int count = 0;
    db.scan_from(
        make_short_key(enc, 0x10),
        [&count](const auto& /*v*/) {
          ++count;
          return false;
        },
        /*fwd=*/false);
    UNODB_EXPECT_EQ(count, 1);  // 0x10 exact match
  }

  // Forward scan_from with key longer than VIS child (match=false path).
  // Search key [0x30, 0x01] is longer than VIS key [0x30].  VIS < search,
  // so fwd (GTE) skips VIS via next() — no keys >= [0x30, 0x01] exist.
  {
    int count = 0;
    db.scan_from(
        make_key(enc, 0x30, 1),
        [&count](const auto& /*v*/) {
          ++count;       // LCOV_EXCL_LINE
          return false;  // LCOV_EXCL_LINE
        },
        /*fwd=*/true);
    UNODB_EXPECT_EQ(count, 0);  // nothing >= [0x30, 0x01]
  }

  // Reverse scan_from with key longer than VIS child (match=false path).
  // Search key [0x30, 0x01] > VIS key [0x30].  Seek lands on 0x30, then
  // reverse iteration visits all preceding entries.
  {
    int count = 0;
    db.scan_from(
        make_key(enc, 0x30, 1),
        [&count](const auto& /*v*/) {
          ++count;
          return false;
        },
        /*fwd=*/false);
    UNODB_EXPECT_EQ(count, 3);  // 0x30, 0x20+0x01, 0x10
  }
}

/// Seek climbing the stack to a VIS sibling.  The seek key descends into
/// the 0x20 chain but is outside its key-byte range, so gte/lte_key_byte
/// fails there and seek pops back to the root, where the adjacent child in
/// the seek direction is a value in a slot: the climb must take the
/// push_leaf() path instead of descending under an inode sibling.
UNODB_TYPED_TEST(ARTKeyViewFullChainTest, SeekClimbToVISSibling) {
  if constexpr (TypeParam::has_heap) {
    GTEST_SKIP() << "Direct-insert test; heap needs tuple registration";
  } else {
    TypeParam db;
    unodb::key_encoder enc;
    constexpr auto val = unodb::test::get_test_value<TypeParam>(0);

    // VIS at 0x10, chain at 0x20 (last key bytes 1 and 2), VIS at 0x30.
    UNODB_ASSERT_TRUE(db.insert(make_short_key(enc, 0x10), val));
    UNODB_ASSERT_TRUE(db.insert(make_key(enc, 0x20, 1), val));
    UNODB_ASSERT_TRUE(db.insert(make_key(enc, 0x20, 2), val));
    UNODB_ASSERT_TRUE(db.insert(make_short_key(enc, 0x30), val));

    // Forward: [0x20, 200] is above the chain's key-byte range; the climb
    // lands on the VIS child 0x30.
    {
      int count = 0;
      db.scan_from(
          make_key(enc, 0x20, 200),
          [&count](const auto& /*v*/) {
            ++count;
            return false;
          },
          /*fwd=*/true);
      UNODB_EXPECT_EQ(count, 1);  // 0x30
    }

    // Reverse: [0x20, 0] is below the chain's key-byte range; the climb
    // lands on the VIS child 0x10.
    {
      int count = 0;
      db.scan_from(
          make_key(enc, 0x20, 0),
          [&count](const auto& /*v*/) {
            ++count;
            return false;
          },
          /*fwd=*/false);
      UNODB_EXPECT_EQ(count, 1);  // 0x10
    }
  }  // !has_heap
}

/// Seek climbing the stack to an inode sibling.  As SeekClimbToVISSibling,
/// but the adjacent root children are chains, so the climb pushes the
/// sibling and continues with a left-most (forward) or right-most (reverse)
/// descent under it.
UNODB_TYPED_TEST(ARTKeyViewFullChainTest, SeekClimbToChainSibling) {
  if constexpr (TypeParam::has_heap) {
    GTEST_SKIP() << "Direct-insert test; heap needs tuple registration";
  } else {
    TypeParam db;
    unodb::key_encoder enc;
    constexpr auto val = unodb::test::get_test_value<TypeParam>(0);

    // Chains at 0x10 and 0x20, two keys each.
    UNODB_ASSERT_TRUE(db.insert(make_key(enc, 0x10, 1), val));
    UNODB_ASSERT_TRUE(db.insert(make_key(enc, 0x10, 2), val));
    UNODB_ASSERT_TRUE(db.insert(make_key(enc, 0x20, 1), val));
    UNODB_ASSERT_TRUE(db.insert(make_key(enc, 0x20, 2), val));

    // Reverse: [0x20, 0] fails in the 0x20 chain; the climb does a
    // right-most descent under 0x10, landing on [0x10, 2].
    {
      int count = 0;
      db.scan_from(
          make_key(enc, 0x20, 0),
          [&count](const auto& /*v*/) {
            ++count;
            return false;
          },
          /*fwd=*/false);
      UNODB_EXPECT_EQ(count, 2);  // [0x10, 2], [0x10, 1]
    }

    // Forward: [0x10, 200] fails in the 0x10 chain; the climb does a
    // left-most descent under 0x20, landing on [0x20, 1].
    {
      int count = 0;
      db.scan_from(
          make_key(enc, 0x10, 200),
          [&count](const auto& /*v*/) {
            ++count;
            return false;
          },
          /*fwd=*/true);
      UNODB_EXPECT_EQ(count, 2);  // [0x20, 1], [0x20, 2]
    }
  }  // !has_heap
}

// scan_from where the search key is a proper prefix of all stored keys.
// Exercises the remaining_key exhaustion guard after prefix matching.
UNODB_TYPED_TEST(ARTKeyViewFullChainTest, ScanFromKeyIsPrefixOfStored) {
  std::optional<TypeParam> db_opt;
  this->make_db(db_opt);
  UNODB_DETAIL_DISABLE_MSVC_WARNING(26830)
  auto& db = *db_opt;  // NOLINT(bugprone-unchecked-optional-access)
  UNODB_DETAIL_RESTORE_MSVC_WARNINGS()
  unodb::key_encoder enc;
  constexpr auto val = unodb::test::get_test_value<TypeParam>(0);

  // Two 3-byte keys sharing a 2-byte prefix.
  // Tree: I4 with prefix [0x41, 0x42], VIS children at 0x00 and 0x01.
  std::ignore = this->do_insert(db,
                                enc.reset()
                                    .encode(std::uint8_t{0x41})
                                    .encode(std::uint8_t{0x42})
                                    .encode(std::uint8_t{0x00})
                                    .get_key_view(),
                                val);
  std::ignore = this->do_insert(db,
                                enc.reset()
                                    .encode(std::uint8_t{0x41})
                                    .encode(std::uint8_t{0x42})
                                    .encode(std::uint8_t{0x01})
                                    .get_key_view(),
                                val);

  // Forward scan_from [0x41, 0x42]: key consumed by prefix, remaining empty.
  // GTE lands on leftmost child [0x41, 0x42, 0x00].
  {
    int count = 0;
    db.scan_from(
        enc.reset()
            .encode(std::uint8_t{0x41})
            .encode(std::uint8_t{0x42})
            .get_key_view(),
        [&count](const auto& /*v*/) {
          ++count;
          return false;
        },
        /*fwd=*/true);
    UNODB_EXPECT_EQ(count, 2);  // both children
  }

  // Reverse scan_from [0x41, 0x42]: key consumed by prefix, remaining empty.
  // Search key < all stored keys, so LTE has no result.
  {
    int count = 0;
    db.scan_from(
        enc.reset()
            .encode(std::uint8_t{0x41})
            .encode(std::uint8_t{0x42})
            .get_key_view(),
        [&count](const auto& /*v*/) {
          ++count;       // LCOV_EXCL_LINE
          return false;  // LCOV_EXCL_LINE
        },
        /*fwd=*/false);
    UNODB_EXPECT_EQ(count, 0);  // nothing <= [0x41, 0x42]
  }
}

// Prefix overflow prevents I4 collapse on remove.
// Tree shape: I4 at depth 4 (prefix=4) with child chain (prefix=3).
// Removing the other child leaves parent+child+1 = 8 > 7 = capacity.
UNODB_TYPED_TEST(ARTKeyViewFullChainTest, PrefixOverflowBlocksCollapse) {
  unodb::test::tree_verifier<TypeParam> verifier;
  unodb::key_encoder enc;
  constexpr auto val = unodb::test::get_test_value<TypeParam>(0);

  // A = [0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09] (9 bytes)
  const auto ka = enc.reset()
                      .encode(std::uint8_t{0x01})
                      .encode(std::uint8_t{0x02})
                      .encode(std::uint8_t{0x03})
                      .encode(std::uint8_t{0x04})
                      .encode(std::uint8_t{0x05})
                      .encode(std::uint8_t{0x06})
                      .encode(std::uint8_t{0x07})
                      .encode(std::uint8_t{0x08})
                      .encode(std::uint8_t{0x09})
                      .get_key_view();
  verifier.insert(ka, val);

  // B = same first 8 bytes, differs at byte 8 → I4 at depth 8
  const auto kb = enc.reset()
                      .encode(std::uint8_t{0x01})
                      .encode(std::uint8_t{0x02})
                      .encode(std::uint8_t{0x03})
                      .encode(std::uint8_t{0x04})
                      .encode(std::uint8_t{0x05})
                      .encode(std::uint8_t{0x06})
                      .encode(std::uint8_t{0x07})
                      .encode(std::uint8_t{0x08})
                      .encode(std::uint8_t{0x0A})
                      .get_key_view();
  verifier.insert(kb, val);

  // C = diverges at byte 4 → I4 at depth 4 with prefix [01,02,03,04]
  const auto kc = enc.reset()
                      .encode(std::uint8_t{0x01})
                      .encode(std::uint8_t{0x02})
                      .encode(std::uint8_t{0x03})
                      .encode(std::uint8_t{0x04})
                      .encode(std::uint8_t{0xFF})
                      .get_key_view();
  verifier.insert(kc, val);
  verifier.check_present_values();

  // Remove C: I4 at depth 4 has 1 remaining child (chain to A/B I4).
  // parent_prefix(4) + child_prefix(3) + 1 = 8 > 7 → can't collapse.
  verifier.remove(kc);
  verifier.check_present_values();
}

// -------------------------------------------------------------------
// Group 14: Deep scan_from ascent (covers iterator pop-up loops)
// -------------------------------------------------------------------

/// Forward scan_from with a key that misses deep in the tree, forcing
/// the iterator to ascend past multiple parents before finding a sibling.
/// Covers art.hpp forward ascent loop (lines ~2330-2340).
UNODB_TYPED_TEST(ARTKeyViewFullChainTest, ScanFromDeepAscent) {
  std::optional<TypeParam> db_opt;
  this->make_db(db_opt);
  UNODB_DETAIL_DISABLE_MSVC_WARNING(26830)
  auto& db = *db_opt;  // NOLINT(bugprone-unchecked-optional-access)
  UNODB_DETAIL_RESTORE_MSVC_WARNINGS()
  unodb::key_encoder enc;
  constexpr auto val = unodb::test::get_test_value<TypeParam>(0);

  // Build a tree with two subtrees under different first bytes.
  // Subtree under 0x10: key at (0x10, 1).
  std::ignore = this->do_insert(db, make_key(enc, 0x10, 1), val);
  // Subtree under 0x30: key at (0x30, 1).
  std::ignore = this->do_insert(db, make_key(enc, 0x30, 1), val);

  // Forward: scan_from a key under 0x20 (between the two subtrees).
  // No 0x20 subtree exists, so the iterator must find the next sibling
  // at the root level (0x30).
  {
    int count = 0;
    db.scan_from(
        make_key(enc, 0x20, 1),
        [&count](const auto& /*v*/) {
          ++count;
          return false;
        },
        /*fwd=*/true);
    UNODB_EXPECT_EQ(count, 1);  // should find 0x30/1
  }

  // Reverse: scan_from a key under 0x20 (between the two subtrees).
  // No 0x20 subtree exists, so the iterator must find the previous sibling
  // at the root level (0x10).
  {
    int count = 0;
    db.scan_from(
        make_key(enc, 0x20, 1),
        [&count](const auto& /*v*/) {
          ++count;
          return false;
        },
        /*fwd=*/false);
    UNODB_EXPECT_EQ(count, 1);  // should find 0x10/1
  }
}

// -------------------------------------------------------------------
// Group 15: OLC VIS scan_from with empty key (reverse)
// -------------------------------------------------------------------

/// Reverse scan_from with empty key_view on OLC tree.
/// Covers olc_art.hpp empty-key reverse path (line ~3264).
UNODB_TYPED_TEST(ARTKeyViewFullChainTest, ScanFromEmptyKeyReverse) {
  std::optional<TypeParam> db_opt;
  this->make_db(db_opt);
  UNODB_DETAIL_DISABLE_MSVC_WARNING(26830)
  auto& db = *db_opt;  // NOLINT(bugprone-unchecked-optional-access)
  UNODB_DETAIL_RESTORE_MSVC_WARNINGS()
  unodb::key_encoder enc;
  constexpr auto val = unodb::test::get_test_value<TypeParam>(0);

  std::ignore = this->do_insert(db, make_key(enc, 0x10, 1), val);
  std::ignore = this->do_insert(db, make_key(enc, 0x20, 1), val);

  // Reverse scan_from empty key: should visit nothing (empty key sorts
  // before all keys, so reverse from there has no predecessors).
  const auto empty_key = enc.reset().get_key_view();
  int count = 0;
  db.scan_from(
      empty_key,
      [&count](const auto& /*v*/) {
        ++count;       // LCOV_EXCL_LINE
        return false;  // LCOV_EXCL_LINE
      },
      /*fwd=*/false);
  UNODB_EXPECT_EQ(count, 0);
}

// -------------------------------------------------------------------
// Group 16: VIS get and remove must reject strict-superset keys
// -------------------------------------------------------------------

/// Insert a short (1-byte) key packed as VIS, then query with a longer key
/// that shares the same dispatch byte.  get() must return not-found.
UNODB_TYPED_TEST(ARTKeyViewFullChainTest, GetRejectsStrictSupersetOfVISKey) {
  unodb::test::tree_verifier<TypeParam> verifier;
  unodb::key_encoder enc;

  // Insert two short keys so the root is an inode4 with VIS entries.
  verifier.insert(make_short_key(enc, 0x10),
                  unodb::test::get_test_value<TypeParam>(0));
  verifier.insert(make_short_key(enc, 0x20),
                  unodb::test::get_test_value<TypeParam>(1));
  // get with the exact short keys must return their values.
  verifier.check_present_values();

  auto& db = verifier.get_db();
  // get with a longer key sharing the same first byte must fail.
  UNODB_ASSERT_FALSE(TypeParam::key_found(db.get(make_key(enc, 0x10, 1))));
  UNODB_ASSERT_FALSE(TypeParam::key_found(db.get(make_key(enc, 0x10, 99))));

  // Also test with make_long_key (even longer extension).
  UNODB_ASSERT_FALSE(
      TypeParam::key_found(db.get(make_long_key(enc, 0x10, 1, 0xFF))));
}

/// Insert two short keys packed as VIS under the root inode4, then remove a
/// longer key that shares the first one's dispatch byte.  remove() must return
/// false, and both short keys must keep their values.
UNODB_TYPED_TEST(ARTKeyViewFullChainTest, RemoveRejectsStrictSupersetOfVISKey) {
  unodb::test::tree_verifier<TypeParam> verifier;
  unodb::key_encoder enc;

  verifier.insert(make_short_key(enc, 0x10),
                  unodb::test::get_test_value<TypeParam>(0));
  verifier.insert(make_short_key(enc, 0x20),
                  unodb::test::get_test_value<TypeParam>(1));

  UNODB_ASSERT_FALSE(verifier.get_db().remove(make_key(enc, 0x10, 1)));
  verifier.check_present_values();
}

// -------------------------------------------------------------------
// Group 17: upsert that splits a key prefix
// -------------------------------------------------------------------

/// assert_upsert_splits_prefix() with 0x00 × 6, 0x01, 0x00, which leaves a key
/// byte past the split's dispatch byte, so the upsert must build a one-inode4
/// chain below the new inode4.
UNODB_TYPED_TEST(ARTKeyViewFullChainTest, UpsertSplitsPrefixWithKeyBytesLeft) {
  constexpr std::array new_key{std::byte{0}, std::byte{0}, std::byte{0},
                               std::byte{0}, std::byte{0}, std::byte{0},
                               std::byte{1}, std::byte{0}};
  UNODB_ASSERT_NO_FATAL_FAILURE(
      this->assert_upsert_splits_prefix(unodb::key_view{new_key}, 2));
}

/// assert_upsert_splits_prefix() with 0x00 × 5, 0x01, which ends at the
/// split's dispatch byte, so the upsert stores its value in the new inode4's
/// slot with no chain below it.
UNODB_TYPED_TEST(ARTKeyViewFullChainTest, UpsertSplitsPrefixAtKeyEnd) {
  constexpr std::array new_key{std::byte{0}, std::byte{0}, std::byte{0},
                               std::byte{0}, std::byte{0}, std::byte{1}};
  UNODB_ASSERT_NO_FATAL_FAILURE(
      this->assert_upsert_splits_prefix(unodb::key_view{new_key}, 1));
}

}  // namespace
