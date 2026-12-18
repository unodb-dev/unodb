// Copyright 2019-2026 UnoDB contributors
#ifndef UNODB_DETAIL_OLC_ART_HPP
#define UNODB_DETAIL_OLC_ART_HPP

/// \file
/// Concurrent Adaptive Radix Tree based on Optimistic Lock Coupling

// Should be the first include
#include "global.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <optional>
#include <stack>
#include <tuple>
#include <type_traits>
#include <vector>

#include <boost/container/small_vector.hpp>

#include "art_allocator.hpp"
#include "art_common.hpp"
#include "art_internal.hpp"
#include "art_internal_impl.hpp"
#include "assert.hpp"
#include "node_type.hpp"
#include "optimistic_lock.hpp"
#include "portability_arch.hpp"
#include "qsbr.hpp"
#include "sync.hpp"

namespace unodb {

template <typename Key, typename Value, typename HeapTag>
class olc_db;

namespace detail {

/// OLC allocator with QSBR-based deferred reclamation (defined in qsbr.cpp).
extern const allocator_type olc_default_allocator;

/// Sync point: fires in try_chain_cut after Step 2, before Step 3 extends the
/// chain where needed and acquires the cut-point parent.
UNODB_DETAIL_DISABLE_CLANG_WARNING("-Wunknown-warning-option")
UNODB_DETAIL_DISABLE_CLANG_WARNING("-Wunique-object-duplication")
inline sync_point sync_after_chain_locked;

/// Sync point: fires inside Step 2 loop between chain node locks.
inline sync_point sync_between_chain_locks;

/// Sync point: fires in remove_or_choose_subtree after leaf match confirmed
/// and min_size read, before write guard acquisition.
inline sync_point sync_before_remove_write_guard;

/// Sync point: fires in try_remove_key_view after it has checked the root
/// pointer, before it read-locks the root node.
inline sync_point sync_before_remove_root_read;

/// Sync point: fires in remove_or_choose_subtree before it read-locks the
/// child for the key byte: an inode it descends to or a leaf it checks for
/// removal.
inline sync_point sync_before_remove_child_read;

/// Sync point: fires in remove_or_choose_subtree after it has loaded the child
/// and checked the node, before it reads whether the child's slot holds a
/// packed value.
inline sync_point sync_before_remove_value_bit_read;

/// Sync point: fires in try_remove_key_view's chain-I4 branch after it has
/// loaded the child and checked the node, before it reads whether the child's
/// slot holds a packed value.
inline sync_point sync_before_chain_value_bit_read;

/// Sync point: fires in add_or_choose_subtree before write guard acquisition
/// during node growth (I4→I16 etc.).
inline sync_point sync_before_insert_grow_guard;
inline sync_point sync_before_nonfull_chain_guard;

/// Sync point: fires in try_upsert after duplicate detected and value read,
/// before version checks. Allows tests to interleave writers at the CAS
/// observation point regardless of the lambda's return action.
inline sync_point sync_after_upsert_dup_found;

/// Sync point: fires in try_insert after it finds a packed value in the slot
/// for the key byte and checks the node, before it checks the parent.
inline sync_point sync_after_insert_dup_found;

/// Sync point: fires in olc_db::match_key_prefix(), on every OLC descent and
/// seek, after it reads an inode's key prefix length and before it compares the
/// prefix with the key.
inline sync_point sync_after_prefix_length_load;

/// Sync point: fires in try_insert, try_upsert and try_remove_key_view before
/// the descent reads an inode's key prefix.  Fires once per inode on the path,
/// the root first.
inline sync_point sync_before_prefix_load;

/// Sync point: fires in try_upsert_erase's key_view descent before it reads an
/// inode's key prefix.  Fires once per inode on the path, the root first.
inline sync_point sync_in_upsert_erase_before_prefix_load;

/// Sync point: fires in try_upsert at the top of each descent step, after the
/// parent's check and before the node is read-locked.  Fires once per node on
/// the path, the root first.
inline sync_point sync_in_upsert_before_node_lock;

/// Sync point: fires in try_insert at the top of each descent step, after the
/// parent's check and before the node is read-locked.  Fires once per node on
/// the path, the root first.
inline sync_point sync_in_insert_before_node_lock;

/// Sync point: fires in try_get after a node is read-locked and its parent's
/// read lock is released, before the node's key prefix is read.  Fires once
/// per node on the lookup path, the root first.
inline sync_point sync_in_get_after_parent_unlock;

/// Sync point: fires in olc_db::iterator::try_left_most_traversal() and
/// olc_db::iterator::try_right_most_traversal() after a node is read-locked
/// and its parent's read lock is released, before the node's key prefix is
/// read.  Fires once per node on the descent, the first node first.
inline sync_point sync_in_scan_after_parent_unlock;

/// Sync point: fires in olc_db::iterator::try_seek() after a node is
/// read-locked and its parent checked, before the node's key prefix is read.
/// Fires once per inode on the seek path, the root first.
inline sync_point sync_in_seek_before_prefix_load;

/// Sync point: fires in olc_db::iterator::try_left_most_traversal() and
/// olc_db::iterator::try_right_most_traversal() after the check() that follows
/// begin() or last(), before is_value_in_slot() and get_child() load the chosen
/// child; in basic_inode_48 both loads re-resolve its key byte through
/// `detail::basic_inode_48::child_indexes`.  Fires once per inode on the
/// descent, the first inode first.
///
/// Lets a test park a reader between its scan and those two loads while a
/// writer removes the scanned child in place, which is what makes the
/// `detail::basic_inode_48::empty_child` guards in
/// detail::basic_inode_48::is_value_in_slot(std::uint8_t) const and
/// detail::basic_inode_48::get_child(std::uint8_t) deterministic.
inline sync_point sync_before_descent_child_loads;
UNODB_DETAIL_RESTORE_CLANG_WARNINGS()
UNODB_DETAIL_RESTORE_CLANG_WARNINGS()

/// OLC ART node header contains an unodb::optimistic_lock object for this node.
///
/// The node type is constant throughout the node lifetime, is stored outside of
/// the node (in the pointing-to pointer tag), and should be accessed without
/// following the \ref olc-read-protocol "OLC read protocol."
struct [[nodiscard]] olc_node_header {
  // Return a reference to the [optimistic_lock].
  [[nodiscard]] constexpr optimistic_lock& lock() const noexcept {
    return m_lock;
  }

#ifndef NDEBUG
  // This is passed as a debug callback to QSBR deallocation to be
  // checked at the physical deallocation time. This checks that the
  // node being deallocated has no open RCS (read_critical_section).
  static void check_on_dealloc(const void* ptr) noexcept {
    static_cast<const olc_node_header*>(ptr)->m_lock.check_on_dealloc();
  }
#endif

 private:
  mutable optimistic_lock m_lock;  // The lock.
};
static_assert(std::is_standard_layout_v<olc_node_header>);

template <typename Key, typename Value>
class olc_inode;

template <typename Key, typename Value, typename HeapTag = void>
class olc_inode_4;

template <typename Key, typename Value, typename HeapTag = void>
class olc_inode_16;

template <typename Key, typename Value, typename HeapTag = void>
class olc_inode_48;

template <typename Key, typename Value, typename HeapTag = void>
class olc_inode_256;

template <typename Key, typename Value, typename HeapTag = void>
using olc_inode_defs =
    basic_inode_def<olc_inode<Key, Value>, olc_inode_4<Key, Value, HeapTag>,
                    olc_inode_16<Key, Value, HeapTag>,
                    olc_inode_48<Key, Value, HeapTag>,
                    olc_inode_256<Key, Value, HeapTag>>;

/// Node pointer type for OLC ART.
using olc_node_ptr = basic_node_ptr<olc_node_header>;

static_assert(sizeof(olc_node_ptr) == sizeof(void*));

static_assert(olc_node_ptr{nullptr} == nullptr,
              "the nullptr constructor and comparison must be "
              "constant-evaluable");
static_assert((olc_node_ptr{nullptr} = nullptr) == nullptr,
              "the nullptr assignment must be constant-evaluable");
static_assert(olc_node_ptr{nullptr}.raw_val() == 0,
              "the null must be the all-zero tagged value that "
              "basic_inode_48's free-slot scan compares against");
static_assert(olc_node_ptr{} == nullptr,
              "value-initialization must produce the null olc_node_ptr");

template <typename, typename, class, typename>
class db_inode_qsbr_deleter;  // IWYU pragma: keep

template <class>
class db_leaf_qsbr_deleter;  // IWYU pragma: keep

struct olc_impl_helpers;

template <typename Key, typename Value, typename HeapTag = void>
using olc_art_policy =
    basic_art_policy<Key, Value, unodb::olc_db, unodb::in_critical_section,
                     unodb::optimistic_lock,
                     unodb::optimistic_lock::read_critical_section,
                     olc_node_ptr, olc_inode_defs, db_inode_qsbr_deleter,
                     db_leaf_qsbr_deleter, HeapTag>;

template <typename Key, typename Value>
using olc_db_leaf_unique_ptr =
    typename olc_art_policy<Key, Value>::db_leaf_unique_ptr;

template <typename Key, typename Value>
using olc_inode_base = basic_inode_impl<olc_art_policy<Key, Value>>;

template <typename Key, typename Value>
class olc_inode : public olc_inode_base<Key, Value> {};

template <typename Key, typename Value>
using olc_leaf_type = typename olc_art_policy<Key, Value>::leaf_type;

//
//
//

template <class AtomicArray>
using non_atomic_array =
    std::array<typename AtomicArray::value_type::value_type,
               std::tuple_size<AtomicArray>::value>;

template <class T>
inline non_atomic_array<T> copy_atomic_to_nonatomic(T& atomic_array) noexcept {
  UNODB_DETAIL_DISABLE_MSVC_WARNING(26494)
  non_atomic_array<T> result;
  UNODB_DETAIL_RESTORE_MSVC_WARNINGS()

  for (typename decltype(result)::size_type i = 0; i < result.size(); ++i) {
    result[i] = atomic_array[i].load(std::memory_order_relaxed);
  }
  return result;
}

template <typename Key, typename Value>
using olc_leaf_unique_ptr =
    basic_db_leaf_unique_ptr<Key, Value, olc_node_header, olc_db>;

/// Forward declarations of bulk_load algorithm and helpers.
template <typename Db, typename Fork, typename RandomIt>
void bulk_load_impl(Db& self, Fork&& fork, std::size_t max_tasks,
                    RandomIt first, RandomIt last);

template <typename Db, typename RandomIt>
struct bulk_load_helpers;

}  // namespace detail

/// A thread-safe Adaptive Radix Tree that is synchronized using optimistic lock
/// coupling. At any time, at most two directly-related tree nodes can be
/// write-locked by the insert algorithm and three by the delete algorithm. The
/// lock used is optimistic lock (see optimistic_lock.hpp), where only writers
/// lock and readers access nodes optimistically with node version checks. For
/// deleted node reclamation, Quiescent State-Based Reclamation is used.
template <typename Key, typename Value, typename HeapTag>
class olc_db final {
  static_assert(detail::heap_key_check_v<Key, HeapTag>,
                "TupleHeap requires Key = key_view");

 public:
  /// Whether a TupleHeap is configured for key retrieval.
  static constexpr bool has_heap = detail::is_heap_v<HeapTag, Value>;

  /// The type of the keys in the index.
  using key_type = Key;
  /// The type of the value associated with the key in the index.
  using value_type = Value;
  using get_result = std::optional<value_type>;
  using inode_base = detail::olc_inode_base<Key, Value>;
  using leaf_type = detail::olc_leaf_type<Key, Value>;
  using db_type = olc_db<Key, Value, HeapTag>;

  /// Internal encoded key type used for tree operations.
  using art_key_type = detail::basic_art_key<Key>;

 private:
  /// Query for a value associated with an encoded key.
  [[nodiscard]] UNODB_DETAIL_RELEASE_PURE get_result
  get_internal(art_key_type search_key) const noexcept;

  /// Insert a value under an encoded key iff there is no entry for
  /// that key.
  ///
  /// \note Cannot be called during stack unwinding with
  /// `std::uncaught_exceptions() > 0`.
  ///
  /// \return true iff the key value pair was inserted.
  [[nodiscard]] bool insert_internal(art_key_type insert_key, value_type v);

  /// Remove the entry associated with the encoded key.
  ///
  /// \return true if the delete was successful (i.e. the key was found in the
  /// tree and the associated index entry was removed).
  [[nodiscard]] bool remove_internal(art_key_type remove_key);

 public:
  // Creation and destruction

  /// Construct empty OLC ART index with default allocator.
  olc_db() noexcept
    requires(!has_heap)
  = default;

  /// Construct empty OLC ART index backed by a tuple heap for key retrieval.
  template <typename H = HeapTag>
    requires(has_heap && std::is_same_v<H, HeapTag>)
  // cppcheck-suppress uninitMemberVar  // false positive: collapse_i4 is
  //   a member function, not a variable.
  constexpr explicit olc_db(const H& heap) noexcept : heap_{heap} {}

  /// Construct empty OLC ART index with a custom allocator.
  constexpr explicit olc_db(const allocator_type& alloc) noexcept
    requires(!has_heap)
      : allocator_{alloc} {
    UNODB_DETAIL_ASSERT(allocator_.alloc != nullptr);
    UNODB_DETAIL_ASSERT(allocator_.dealloc != nullptr);
    UNODB_DETAIL_ASSERT(allocator_.defer_dealloc != nullptr);
  }

  /// Construct heap-backed OLC ART index with a custom allocator.
  template <typename H = HeapTag>
    requires(has_heap && std::is_same_v<H, HeapTag>)
  constexpr olc_db(const H& heap, const allocator_type& alloc) noexcept
      : heap_{heap}, allocator_{alloc} {
    UNODB_DETAIL_ASSERT(allocator_.alloc != nullptr);
    UNODB_DETAIL_ASSERT(allocator_.dealloc != nullptr);
    UNODB_DETAIL_ASSERT(allocator_.defer_dealloc != nullptr);
  }

  ~olc_db() noexcept;

  /// Query for a value associated with a key.
  ///
  /// \param search_key If Key is a simple primitive type, then it is converted
  /// into a binary comparable key.  If Key is unodb::key_view, then it is
  /// assumed to already be a binary comparable key, e.g., as produced by
  /// unodb::key_encoder.
  [[nodiscard]] UNODB_DETAIL_RELEASE_PURE get_result
  get(Key search_key) const noexcept {
    const auto k = art_key_type{search_key};
    return get_internal(k);
  }

  /// Return true iff the tree is empty (no root leaf).
  [[nodiscard]] auto empty() const noexcept { return root == nullptr; }

  /// Return the allocator used by this tree.
  [[nodiscard]] constexpr const allocator_type& get_allocator() const noexcept {
    return allocator_;
  }

  /// Insert a value under a binary comparable key iff there is no entry for
  /// that key.
  ///
  /// \note Cannot be called during stack unwinding with
  /// `std::uncaught_exceptions() > 0`.
  ///
  /// \param insert_key If Key is a simple primitive type, then it is converted
  /// into a binary comparable key.  If Key is unodb::key_view, then it is
  /// assumed to already be a binary comparable key, e.g., as produced by
  /// unodb::key_encoder.
  ///
  /// \param v The value of type `value_type` to be inserted under that key.
  ///
  /// \return true iff the key value pair was inserted.
  ///
  /// \sa key_encoder, which provides for encoding text and multi-field records
  /// when Key is unodb::key_view.
  [[nodiscard]] bool insert(Key insert_key, value_type v) {
    const auto k = art_key_type{insert_key};
    return insert_internal(k, v);
  }

  /// Remove the entry associated with the key.
  ///
  /// \param search_key If Key is a simple primitive type, then it is converted
  /// into a binary comparable key.  If Key is unodb::key_view, then it is
  /// assumed to already be a binary comparable key, e.g., as produced by
  /// unodb::key_encoder.
  ///
  /// \return true if the delete was successful (i.e. the key was found in the
  /// tree and the associated index entry was removed).
  [[nodiscard]] bool remove(Key search_key) {
    const auto k = art_key_type{search_key};
    return remove_internal(k);
  }

  /// Insert or update a key.
  ///
  /// If the key is absent, inserts \a v and returns \c true without calling
  /// \a fn.  If the key is present, invokes \a fn with a mutable reference to
  /// the existing value; the returned \c upsert_action determines whether the
  /// value is kept, updated, or erased.  Returns \c false in this case.
  ///
  /// \tparam FN Callable as `upsert_action(value_type&)`.
  template <typename FN>
  [[nodiscard]] bool upsert(Key k, value_type v, FN fn);

  /// Removes all entries in the index.
  ///
  /// \note Only legal in single-threaded context, as destructor
  void clear() noexcept;

  /// Bulk-load sorted key-value pairs into an empty tree.
  ///
  /// \note Only legal in single-threaded context (same as clear).
  /// \tparam Fork Callable: fork(Callable) -> Future<R> with .get()
  /// \tparam RandomIt Random access iterator over pairs of (key, value)
  /// \param fork Callable to submit parallel tasks
  /// \param max_tasks Maximum tasks to fork
  /// \param first Start of sorted range
  /// \param last End of sorted range
  template <typename Fork, typename RandomIt>
  void bulk_load(Fork&& fork, std::size_t max_tasks, RandomIt first,
                 RandomIt last);

  /// Convenience overload: sequential execution.
  template <typename RandomIt>
  void bulk_load(RandomIt first, RandomIt last) {
    bulk_load(nullptr, 0, first, last);
  }

  //
  // iterator (the iterator is an internal API, the public API is scan()).
  //

  /// The OLC scan() logic tracks the version tag (a read_critical_section) for
  /// each node in the stack.  This information is required because the
  /// iter_result tuples already contain physical information read from nodes
  /// which may have been invalidated by subsequent mutations.  The scan is
  /// built on iterator methods for seek(), next(), prior(), etc.  These methods
  /// must restart (rebuilding the stack and redoing the work) if they encounter
  /// a version tag for an element on the stack which is no longer valid.
  /// Restart works by performing a seek() to the key for the leaf on the bottom
  /// of the stack.  Restarts can be full (from the root) or partial (from the
  /// first element in the stack which was not invalidated by the structural
  /// modification).
  ///
  /// During scan(), the iterator seek()s to some key and then invokes the
  /// caller's lambda passing a reference to a visitor object.  That visitor
  /// allows the caller to access the key and/or value associated with the leaf.
  /// If the leaf is concurrently deleted from the structure, the visitor relies
  /// on epoch protection to return the data from the now invalidated leaf.
  /// This is still the state that the caller would have observed without the
  /// concurrent structural modification.  When next() is called, it will
  /// discover that the leaf on the bottom of the stack is not valid (it is
  /// marked as obsolete) and it will have to restart by seek() to the key for
  /// that leaf and then invoking next() if the key still exists and otherwise
  /// we should already be on the successor of that leaf.
  ///
  /// \note The OLC thread safety mechanisms permit concurrent non-atomic
  /// (multi-work) mutations to be applied to nodes.  This means that a thread
  /// can read junk in the middle of some reorganization of a node (e.g., the
  /// keys or children are being reordered to maintain an invariant for \c I16).
  /// To protect against reading such junk, the thread reads the version tag
  /// before and after it accesses data in the node and restarts if the version
  /// information has changed.  The thread must not act on information that it
  /// had read until it verifies that the version tag remained unchanged across
  /// the read operation.
  ///
  /// \note The iterator is backed by a std::stack. This means that the iterator
  /// methods accessing the stack can not be declared as \c noexcept.
  class iterator {
    static_assert(
        !detail::olc_art_policy<Key, Value, HeapTag>::can_eliminate_leaf ||
            detail::olc_art_policy<Key, Value,
                                   HeapTag>::full_key_in_inode_path ||
            detail::olc_art_policy<Key, Value, HeapTag>::has_heap,
        "VIS requires full_key_in_inode_path or a TupleHeap for key retrieval");

    friend class olc_db<Key, Value, HeapTag>;
    template <class>
    friend class visitor;

    /// Element of the iterator stack.
    ///
    /// A `detail::iter_result` extended with the version tag that must still
    /// be valid for the data read from the node.
    struct stack_entry : public inode_base::iter_result {
      /// The version tag invariant for the node.  This contains the version
      /// information that must be valid to use data read from the node.  The
      /// version tag is cached when those data are read from the node.
      ///
      /// \note This is just the data for the version tag and not the
      /// unodb::read_critical_section (RCS).  Moving the RCS onto the stack
      /// creates problems in the `while(...)` loops that use parent and node
      /// lock chaining since the RCS in the loop is invalid as soon as it is
      /// moved onto the stack.  Hence, this is just the data and the \c while
      /// loops continue to use the normal OLC pattern for lock chaining.
      version_tag_type version;
    };

   protected:
    /// Construct an empty iterator (one that is logically not
    /// positioned on anything and which will report !valid()).
    // Not noexcept: the default-constructed stack_ member (std::stack over
    // std::deque) may allocate on construction (libstdc++ allocates the deque
    // map eagerly), so this can throw std::bad_alloc.
    explicit iterator(olc_db& tree UNODB_DETAIL_LIFETIMEBOUND) : db_{tree} {}

    // iterator is not flyweight. disallow copy and move.
    iterator(const iterator&) = delete;
    iterator(iterator&&) = delete;
    iterator& operator=(const iterator&) = delete;
    // iterator& operator=(iterator&&) = delete; // test_only_iterator()

   public:
    using key_type = Key;
    using value_type = Value;

    // EXPOSED TO THE TESTS

    /// Position the iterator on the first entry in the index.
    iterator& first();

    /// Advance the iterator to next entry in the index.
    iterator& next();

    /// Position the iterator on the last entry in the index, which
    /// can be used to initiate a reverse traversal.
    iterator& last();

    /// Position the iterator on the previous entry in the index.
    iterator& prior();

    /// Position the iterator on, before, or after the caller's key.  If the
    /// iterator can not be positioned, it will be invalidated.  For example, if
    /// `fwd:=true` and the \a search_key is GT any key in the index then the
    /// iterator will be invalidated since there is no index entry greater than
    /// the search key.  Likewise, if `fwd:=false` and the \a search_key is LT
    /// any key in the index, then the iterator will be invalidated since there
    /// is no index entry LT the \c search_key.
    ///
    /// \param search_key The internal key used to position the iterator.
    ///
    /// \param match Will be set to true iff the search key is an exact match in
    /// the index data.  Otherwise, the match is not exact and the iterator is
    /// positioned either before or after the search_key.
    ///
    /// \param fwd When true, the iterator will be positioned first entry which
    /// orders GTE the search_key and invalidated if there is no such entry.
    /// Otherwise, the iterator will be positioned on the last key which orders
    /// LTE the search_key and invalidated if there is no such entry.
    iterator& seek(art_key_type search_key, bool& match, bool fwd = true);

    /// Return type for get_key().
    using get_key_result = std::conditional_t<
        detail::olc_art_policy<Key, Value, HeapTag>::full_key_in_inode_path,
        transient_key_view, key_view>;

    /// Return the key associated with the current position of the iterator.
    ///
    /// \pre The iterator MUST be valid().
    [[nodiscard]] get_key_result get_key() const
        noexcept(!art_policy::has_heap);

    /// Return the value_view associated with the current position of
    /// the iterator.
    ///
    /// \pre The iterator MUST be valid().
    [[nodiscard, gnu::pure]] auto get_val() const noexcept
        -> std::conditional_t<std::is_same_v<Value, unodb::value_view>,
                              unodb::value_view, value_type>;

    /// Output iterator state to stream \a os for debugging.
    // LCOV_EXCL_START
    [[gnu::cold]] UNODB_DETAIL_NOINLINE void dump(std::ostream& os) const {
      if (empty()) {
        os << "iter::stack:: empty\n";
        return;
      }
      // Dump the key buffer maintained by the iterator.
      os << "keybuf=";
      detail::dump_key(os, keybuf_.get_key_view());
      os << "\n";
      // Create a new stack and copy everything there.  Using the new
      // stack, print out the stack in top-bottom order.  This avoids
      // modifications to the existing stack for the iterator.
      auto tmp = stack_;
      auto level = tmp.size() - 1;
      while (!tmp.empty()) {
        const auto& e = tmp.top();
        const auto& np = e.node;
        os << "iter::stack:: level = " << level << ", key_byte=0x" << std::hex
           << std::setfill('0') << std::setw(2)
           << static_cast<uint64_t>(e.key_byte) << std::dec
           << ", child_index=0x" << std::hex << std::setfill('0')
           << std::setw(2) << static_cast<std::uint64_t>(e.child_index)
           << std::dec << ", prefix(" << e.prefix.length() << ")=";
        detail::dump_key(os, e.prefix.get_key_view());
        os << ", version=";
        optimistic_lock::version_type(e.version).dump(os);  // version tag.
        os << ", ";
        // Node, leaf, or a packed value at a leaf position.
        art_policy::dump_stack_node(os, np, e.is_packed_value);
        tmp.pop();
        level--;
      }
    }
    // LCOV_EXCL_STOP

    /// Output iterator state to stderr for debugging.
    ///
    /// Convenience wrapper for `dump(std::cerr)`.
    /// \note For debugging purposes only, not part of stable API
    // LCOV_EXCL_START
    [[gnu::cold]] UNODB_DETAIL_NOINLINE void dump() const { dump(std::cerr); }
    // LCOV_EXCL_STOP

    /// Return true unless the stack is empty (exposed to tests)
    [[nodiscard]] bool valid() const noexcept { return !stack_.empty(); }

    /// Return stack entries bottom-to-top (test only).
    [[nodiscard]] std::vector<stack_entry> test_only_stack() const {
      auto tmp = stack_;
      std::vector<stack_entry> result;
      while (!tmp.empty()) {
        result.push_back(tmp.top());
        tmp.pop();
      }
      std::reverse(result.begin(), result.end());
      return result;
    }

   protected:
    /// Compare the given key (e.g., the to_key) to the current key in the
    /// internal buffer.
    ///
    /// \return -1, 0, or 1 if this key is LT, EQ, or GT the other key.
    [[nodiscard]] int cmp(const art_key_type& akey) const
        noexcept(!art_policy::has_heap);

    //
    // stack access methods.
    //

    /// Return true iff the stack is empty.
    [[nodiscard]] bool empty() const noexcept { return stack_.empty(); }

    /// Push internal node entry onto iterator stack.
    ///
    /// Updates both the stack and the key buffer to reflect descent through
    /// the given node.
    ///
    /// \param node Internal node pointer (must not be a leaf)
    /// \param key_byte Byte value along which descent occurs
    /// \param child_index Child traversal index; see
    /// detail::iter_result::child_index for node-type-specific semantics
    /// \param prefix Snapshot of node's key prefix
    ///
    /// \param rcs Read critical section for \a node, covering its prefix and
    /// child-selection data; only its version tag is stored on the entry, as
    /// stack_entry explains
    ///
    /// \note The incoming \a node pointer is validated under its parent (or
    /// root-pointer) critical section. The iter_result overload below
    /// separately requires validation of the node data under \a rcs.
    void push(detail::olc_node_ptr node, std::byte key_byte,
              std::uint8_t child_index, detail::key_prefix_snapshot prefix,
              const optimistic_lock::read_critical_section& rcs) {
      // For variable length keys we need to know the number of bytes
      // associated with the node's key_prefix.  In addition there is
      // one byte for the descent to the child node along the
      // child_index.  That information needs to be stored on the
      // stack so we can pop off the right number of bytes even for
      // OLC where the node might be concurrently modified.
      UNODB_DETAIL_ASSERT(node.type() != node_type::LEAF);
      stack_.push({{node, key_byte, child_index, prefix}, rcs.get()});
      keybuf_.push(prefix.get_key_view());
      keybuf_.push(key_byte);
    }

    /// Push a leaf-position entry \a aleaf onto the stack.
    ///
    /// \param aleaf Leaf node pointer, or in value-in-slot mode the packed
    /// value
    ///
    /// \param rcs Read critical section for the leaf node, or for the
    /// containing inode when \a aleaf is a packed value; only its version
    /// tag is stored on the entry
    ///
    /// \sa detail::iter_result::is_packed_value, which tells the two apart
    void push_leaf(detail::olc_node_ptr aleaf,
                   const optimistic_lock::read_critical_section& rcs) {
      // The [key], [child_index] and [prefix] are ignored at a leaf position.
      stack_.push({{aleaf,
                    static_cast<std::byte>(0xFFU),     // ignored, see above
                    static_cast<std::uint8_t>(0xFFU),  // ignored, see above
                    detail::key_prefix_snapshot(0),    // ignored, see above
                    art_policy::can_eliminate_leaf},   // is_packed_value
                   rcs.get()});
    }

    /// Push an entry \a e onto the stack.
    ///
    /// \pre \a e.node is non-null. Every caller check()s the read that produced
    /// \a e before pushing it, and a successful check() means the producing
    /// scan was consistent, so a null here means a missed version bump, not a
    /// torn read.
    ///
    /// \sa detail::basic_inode_impl::torn_read_result for why the assert lives
    /// here rather than at the callers
    void push(const typename inode_base::iter_result& e,
              const optimistic_lock::read_critical_section& rcs) {
      UNODB_DETAIL_ASSERT(e.node != nullptr);
      push(e.node, e.key_byte, e.child_index, e.prefix, rcs);
    }

    /// Pop an entry from the stack and the corresponding bytes from
    /// the key_buffer.
    void pop() noexcept {
      UNODB_DETAIL_ASSERT(!empty());

      // Note: We DO NOT need to check the RCS here. The prefix_len
      // on the stack is known to be valid at the time that the entry
      // was pushed onto the stack and the stack and the keybuf are in
      // sync with one another.  So we can just do a simple POP for
      // each of them.
      const auto& e = top();
      const auto n = static_cast<std::size_t>(
          !e.is_leaf_position() ? e.prefix.length() + 1 : 0);
      keybuf_.pop(n);
      stack_.pop();
    }

    /// Return the entry on the top of the stack.
    [[nodiscard]] const stack_entry& top() const noexcept {
      UNODB_DETAIL_ASSERT(!stack_.empty());
      return stack_.top();
    }

    /// Return the node on the top of the stack and nullptr if the
    /// stack is empty (similar to top(), but handles an empty stack).
    ///
    /// A `nullptr` return does *not* imply an empty stack: in value-in-slot
    /// mode a packed zero value reads as a null node pointer (see
    /// detail::basic_art_policy::pack_value()), so callers must additionally
    /// test `!empty() && top().is_packed_value`, as next() and prior() do.
    [[nodiscard]] detail::olc_node_ptr current_node() const noexcept {
      return stack_.empty() ? detail::olc_node_ptr(nullptr) : stack_.top().node;
    }

   private:
    /// Invalidate the iterator (pops everything off of the stack).
    ///
    /// post-condition: The iterator is !valid().
    iterator& invalidate() noexcept {
      while (!stack_.empty()) stack_.pop();
      keybuf_.reset();
      return *this;
    }

    //
    // Core logic invoked from retry loops.
    //

    /// Position the iterator on the first entry in the index, leaving it
    /// !valid() if the tree is empty.
    ///
    /// Each attempt clears the stack and key buffer before descending, so
    /// first() can retry directly.
    ///
    /// \return `false` if an optimistic read failed and the caller must retry.
    [[nodiscard]] bool try_first();

    /// Position the iterator on the last entry in the index, leaving it
    /// !valid() if the tree is empty.
    ///
    /// Each attempt clears the stack and key buffer before descending, so
    /// last() can retry directly.
    ///
    /// \return `false` if an optimistic read failed and the caller must retry.
    [[nodiscard]] bool try_last();

    /// Advance the iterator to the next entry, emptying the stack — leaving
    /// the iterator !valid(), i.e. at `end()` — when there is none.
    ///
    /// A failed attempt may modify the stack and `keybuf_`, so next()
    /// re-seeks to the key that reseek_key() returns.
    ///
    /// \return `false` if an optimistic read failed and the caller must
    /// recover as next() does.
    [[nodiscard]] bool try_next();

    /// Step the iterator to the previous entry, emptying the stack — leaving
    /// the iterator !valid(), i.e. at `end()` — when there is none.
    ///
    /// A failed attempt may modify the stack and `keybuf_`, so prior()
    /// re-seeks to the key that reseek_key() returns.
    ///
    /// \return `false` if an optimistic read failed and the caller must
    /// recover as prior() does.
    [[nodiscard]] bool try_prior();

    /// Push \a node onto the stack and traverse from it to the left-most leaf
    /// under it, pushing nodes onto the stack as they are visited.
    ///
    /// An optimistic lock is obtained for \a node and \a
    /// parent_critical_section is then released (lock chaining).
    ///
    /// \param node Subtree root to descend from; must not be `nullptr`
    /// \param parent_critical_section RCS covering the read that produced \a
    /// node; consumed by this call and unusable afterwards, on either outcome
    ///
    /// \pre `parent_critical_section.must_restart()` returned `false`
    ///
    /// \return `true` with the iterator positioned and no optimistic locks
    /// held, or `false` if an optimistic read failed and the caller must
    /// restart
    [[nodiscard]] bool try_left_most_traversal(
        detail::olc_node_ptr node,
        optimistic_lock::read_critical_section& parent_critical_section);

    /// Push \a node onto the stack and traverse from it to the right-most leaf
    /// under it, pushing nodes onto the stack as they are visited.
    ///
    /// An optimistic lock is obtained for \a node and \a
    /// parent_critical_section is then released (lock chaining).
    ///
    /// \param node Subtree root to descend from; must not be `nullptr`
    /// \param parent_critical_section RCS covering the read that produced \a
    /// node; consumed by this call and unusable afterwards, on either outcome
    ///
    /// \pre `parent_critical_section.must_restart()` returned `false`
    ///
    /// \return `true` with the iterator positioned and no optimistic locks
    /// held, or `false` if an optimistic read failed and the caller must
    /// restart
    [[nodiscard]] bool try_right_most_traversal(
        detail::olc_node_ptr node,
        optimistic_lock::read_critical_section& parent_critical_section);

    /// Core logic invoked from retry loop.
    [[nodiscard]] bool try_seek(art_key_type search_key, bool& match, bool fwd);

    /// Copy the current key out of `keybuf_` into `reseek_key_buf_`, for
    /// reseek_key() to return if the step that follows fails.
    ///
    /// A step writes its target's key prefix and dispatch bytes into
    /// `keybuf_`, and may reallocate it, before checks that can still fail, so
    /// the copy must precede the step.  Only `full_key_in_inode_path` needs
    /// it, and otherwise this does nothing: reseek_key() then reads the key
    /// from the heap or the leaf, which the step does not change.
    ///
    /// \pre The iterator is positioned on an entry.
    void save_reseek_key() noexcept(
        !detail::olc_art_policy<Key, Value, HeapTag>::full_key_in_inode_path) {
      // Not a requires-clause: clang before 15 instantiates a constrained
      // member on an explicit instantiation of the class whose arguments
      // fail the constraint, and reseek_key_buf_ has no assign_from() then.
      if constexpr (detail::olc_art_policy<Key, Value,
                                           HeapTag>::full_key_in_inode_path)
        reseek_key_buf_.assign_from(keybuf_);
    }

    /// The key for next() or prior() to re-seek to after its step failed.
    ///
    /// Under `full_key_in_inode_path`, this is the copy that save_reseek_key()
    /// made before the step.  In heap mode, the key is extracted into
    /// `reseek_key_buf_` only now, so that a step that succeeds reads nothing
    /// from the heap.  Otherwise it is the key of \a node's leaf.
    ///
    /// \param node The entry the iterator was positioned on before the step
    ///
    /// \return The key, valid until the next save_reseek_key() or
    /// reseek_key() call
    [[nodiscard]] art_key_type reseek_key(detail::olc_node_ptr node) noexcept(
        !art_policy::has_heap);

    /// The outer db instance.
    olc_db& db_;

    /// A stack reflecting the parent path from the root of the tree
    /// to the current leaf position — a leaf, or under
    /// `detail::basic_art_policy::can_eliminate_leaf` the packed value.  An
    /// empty stack corresponds to a logically empty iterator and can be
    /// detected using !valid().  The iterator for an empty tree is an empty
    /// stack.
    ///
    /// \sa unodb::db::iterator::stack_ for the full entry invariants,
    /// including the packed-zero/`nullptr` aliasing
    std::stack<stack_entry> stack_{};

    /// A buffer into which visited encoded (binary comparable) keys
    /// are materialized by during the iterator traversal.  Bytes are
    /// pushed onto this buffer when we push something onto the
    /// iterator stack and popped off of this buffer when we pop
    /// something off of the iterator stack.
    detail::key_buffer keybuf_{};

    /// Buffer for get_key() in heap mode — the returned key_view must remain
    /// valid until the next get_key() call or iterator movement.
    struct empty_key_buf {};
    /// Scratch buffer for heap key retrieval.  Mutable because it is not
    /// part of the iterator's observable state — it caches the last
    /// extract_key() result for get_key() reuse.  Note: cmp()/get_key()
    /// must NOT be marked gnu::pure despite being const, because they
    /// mutate this buffer as a side effect the caller depends on.
    UNODB_DETAIL_NO_UNIQUE_ADDRESS mutable std::conditional_t<
        detail::olc_art_policy<Key, Value, HeapTag>::has_heap, key_encoder,
        empty_key_buf>
        get_key_buf_{};

    /// The key that save_reseek_key() saves, or in heap mode that
    /// reseek_key() extracts.  A member, so that the key outlives
    /// reseek_key() and the buffer keeps its capacity from one step to the
    /// next.
    UNODB_DETAIL_NO_UNIQUE_ADDRESS std::conditional_t<
        detail::olc_art_policy<Key, Value, HeapTag>::full_key_in_inode_path,
        detail::key_buffer,
        std::conditional_t<
            detail::olc_art_policy<Key, Value, HeapTag>::has_heap, key_encoder,
            empty_key_buf>>
        reseek_key_buf_{};
  };  // class iterator

  //
  // end of the iterator API, which is an internal API.
  //

 public:
  //
  // public scan API
  //

  // Note: The scan() interface is public.  The iterator and the
  // methods to obtain an iterator are protected (except for tests).
  // This encapsulation makes it easier to define methods which
  // operate on external keys (scan()) and those which operate on
  // internal keys (seek() and the iterator). It also makes life
  // easier for mutex_db since scan() can take the lock.

  /// Scan the tree, applying the caller's lambda to each visited leaf.
  ///
  /// \param fn A function `f(unodb::visitor<unodb::olc_db::iterator>&)`
  /// returning `bool`.  The traversal will halt if the function returns \c
  /// true.
  ///
  /// \param fwd When \c true perform a forward scan, otherwise perform a
  /// reverse scan.
  template <typename FN>
  void scan(FN fn, bool fwd = true) {
    if (fwd) {
      iterator it(*this);
      it.first();
      const visitor_type v{it};
      while (it.valid()) {
        if (UNODB_DETAIL_UNLIKELY(fn(v))) break;
        it.next();
      }
    } else {
      iterator it(*this);
      it.last();
      const visitor_type v{it};
      while (it.valid()) {
        if (UNODB_DETAIL_UNLIKELY(fn(v))) break;
        it.prior();
      }
    }
  }

  /// Scan in the indicated direction, applying the caller's lambda to each
  /// visited leaf.
  ///
  /// \param from_key is an inclusive lower bound for the starting point of the
  /// scan.
  ///
  /// \param fn A function `f(unodb::visitor<unodb::olc_db::iterator>&)`
  /// returning `bool`.  The traversal will halt if the function returns \c
  /// true.
  ///
  /// \param fwd When \c true perform a forward scan, otherwise perform a
  /// reverse scan.
  template <typename FN>
  void scan_from(Key from_key, FN fn, bool fwd = true) {
    const auto from_key_ = art_key_type{from_key};  // convert to internal key
    bool match{};
    if (fwd) {
      iterator it(*this);
      it.seek(from_key_, match, true /*fwd*/);
      const visitor_type v{it};
      while (it.valid()) {
        if (UNODB_DETAIL_UNLIKELY(fn(v))) break;
        it.next();
      }
    } else {
      iterator it(*this);
      it.seek(from_key_, match, false /*fwd*/);
      const visitor_type v{it};
      while (it.valid()) {
        if (UNODB_DETAIL_UNLIKELY(fn(v))) break;
        it.prior();
      }
    }
  }

  /// Scan a half-open key range, applying the caller's lambda to each visited
  /// leaf.  The scan will proceed in lexicographic order iff \a from_key is
  /// less than \a to_key and in reverse lexicographic order iff \a to_key is
  /// less than \a from_key.  When `from_key < to_key`, the scan will visit all
  /// index entries in the half-open range `[from_key,to_key)` in forward order.
  /// Otherwise the scan will visit all index entries in the half-open range
  /// `(from_key,to_key]` in reverse order.
  ///
  /// \param from_key is an inclusive bound for the starting point of the scan.
  ///
  /// \param to_key is an exclusive bound for the ending point of the scan.
  ///
  /// \param fn A function `f(unodb::visitor<unodb::olc_db::iterator>&)`
  /// returning `bool`.  The traversal will halt if the function returns \c
  /// true.
  template <typename FN>
  void scan_range(Key from_key, Key to_key, FN fn) {
    // TODO(thompsonbry) : variable length keys. Explore a cheaper way
    // to handle the exclusive bound case when developing variable
    // length key support based on the maintained key buffer.
    constexpr bool debug = false;                   // set true to debug scan.
    const auto from_key_ = art_key_type{from_key};  // convert to internal key
    const auto to_key_ = art_key_type{to_key};      // convert to internal key
    const auto ret = from_key_.cmp(to_key_);  // compare the internal keys.
    const bool fwd{ret < 0};                  // from key is less than to key
    if (ret == 0) return;                     // NOP
    bool match{};
    if (fwd) {
      iterator it(*this);
      it.seek(from_key_, match, true /*fwd*/);
      if constexpr (debug) {
        std::cerr << "scan_range:: fwd"
                  << ", from_key=" << from_key_ << ", to_key=" << to_key_
                  << "\n";
        it.dump(std::cerr);
      }
      const visitor_type v{it};
      while (it.valid() && it.cmp(to_key_) < 0) {
        if (UNODB_DETAIL_UNLIKELY(fn(v))) break;
        it.next();
        if constexpr (debug) {
          std::cerr << "scan: next()\n";
          it.dump(std::cerr);
        }
      }
    } else {  // reverse traversal.
      iterator it(*this);
      it.seek(from_key_, match, false /*fwd*/);
      if constexpr (debug) {
        std::cerr << "scan_range:: rev"
                  << ", from_key=" << from_key_ << ", to_key=" << to_key_
                  << "\n";
        it.dump(std::cerr);
      }
      const visitor_type v{it};
      while (it.valid() && it.cmp(to_key_) > 0) {
        if (UNODB_DETAIL_UNLIKELY(fn(v))) break;
        it.prior();
        if constexpr (debug) {
          std::cerr << "scan: prior()\n";
          it.dump(std::cerr);
        }
      }
    }
  }

  //
  // TEST ONLY METHODS
  //

  // Used to write the iterator tests.
  [[nodiscard]] iterator test_only_iterator() { return iterator(*this); }

  // Stats

#ifdef UNODB_DETAIL_WITH_STATS

  // Return current memory use by tree nodes in bytes
  [[nodiscard]] std::size_t get_current_memory_use() const noexcept {
    return current_memory_use.load(std::memory_order_relaxed);
  }

  template <node_type NodeType>
  [[nodiscard]] std::uint64_t get_node_count() const noexcept {
    return node_counts[as_i<NodeType>].load(std::memory_order_relaxed);
  }

  [[nodiscard]] node_type_counter_array get_node_counts() const noexcept {
    return detail::copy_atomic_to_nonatomic(node_counts);
  }

  template <node_type NodeType>
  [[nodiscard]] std::uint64_t get_growing_inode_count() const noexcept {
    return growing_inode_counts[internal_as_i<NodeType>].load(
        std::memory_order_relaxed);
  }

  [[nodiscard]] inode_type_counter_array get_growing_inode_counts()
      const noexcept {
    return detail::copy_atomic_to_nonatomic(growing_inode_counts);
  }

  template <node_type NodeType>
  [[nodiscard]] std::uint64_t get_shrinking_inode_count() const noexcept {
    return shrinking_inode_counts[internal_as_i<NodeType>].load(
        std::memory_order_relaxed);
  }

  [[nodiscard]] inode_type_counter_array get_shrinking_inode_counts()
      const noexcept {
    return detail::copy_atomic_to_nonatomic(shrinking_inode_counts);
  }

  [[nodiscard]] std::uint64_t get_key_prefix_splits() const noexcept {
    return key_prefix_splits.load(std::memory_order_relaxed);
  }

#endif  // UNODB_DETAIL_WITH_STATS

  // Public utils
  [[nodiscard]] static constexpr bool key_found(
      const get_result& result) noexcept {
    return static_cast<bool>(result);
  }

  // Debugging
  [[gnu::cold]] UNODB_DETAIL_NOINLINE void dump(std::ostream& os) const;
  [[gnu::cold]] UNODB_DETAIL_NOINLINE void dump() const;

  olc_db(const olc_db&) noexcept = delete;
  olc_db(olc_db&&) noexcept = delete;
  olc_db& operator=(const olc_db&) noexcept = delete;
  olc_db& operator=(olc_db&&) noexcept = delete;

 private:
  using art_policy = detail::olc_art_policy<Key, Value, HeapTag>;
  using header_type = typename art_policy::header_type;
  using inode_type = detail::basic_inode_impl<art_policy>;
  using inode_4 = detail::olc_inode_4<Key, Value, HeapTag>;
  using inode_16 = detail::olc_inode_16<Key, Value, HeapTag>;
  using inode_48 = detail::olc_inode_48<Key, Value, HeapTag>;
  using inode_256 = detail::olc_inode_256<Key, Value, HeapTag>;

 public:
  /// Tree depth tracking type.
  using tree_depth_type = detail::tree_depth<art_key_type>;

  /// Result of subtree construction during bulk_load.
  /// Tagged return from build_subtree.
  using build_result = detail::bulk_build_result<art_policy>;

  /// RAII guard for subtrees during bulk construction.
  using bulk_subtree_guard = detail::bulk_subtree_guard<art_policy>;

 private:
  using visitor_type = visitor<db_type::iterator>;
  using olc_db_leaf_unique_ptr_type =
      typename detail::olc_art_policy<Key, Value, HeapTag>::db_leaf_unique_ptr;

  // If get_result is not present, the search was interrupted. Yes, this
  // resolves to std::optional<std::optional<value_view>>, but IMHO both
  // levels of std::optional are clear here
  using try_get_result_type = std::optional<get_result>;

  using try_update_result_type = std::optional<bool>;

  /// An inode's key prefix, its length, and the length it shares with a key.
  struct prefix_match {
    /// The prefix, copied in one load.
    detail::key_prefix_snapshot prefix;
    /// The length of \a prefix.
    detail::key_prefix_size length{0};
    /// `prefix.get_shared_length()` of the key, at most \a length, which can
    /// reach past the end of a short key_view key.
    unsigned shared_length{0};
  };

  /// Match \a inode's key prefix against \a remaining_key on an optimistic
  /// descent.
  ///
  /// An I4 collapse rewrites the surviving inode's prefix in place, so the
  /// length and the shared length come from one snapshot: loaded separately,
  /// they could pair two prefix versions and give a shared length above the
  /// length.
  [[nodiscard]] static constexpr prefix_match match_key_prefix(
      const inode_type& inode, art_key_type remaining_key) noexcept {
    const auto prefix{inode.get_key_prefix().get_snapshot()};
    const auto length{prefix.length()};
    detail::sync(detail::sync_after_prefix_length_load);
    return {prefix, length, prefix.get_shared_length(remaining_key.get_u64())};
  }

  /// Whether \a remaining_key matches an inode's key prefix up to the key's own
  /// end, so that the key ends inside or at the end of that prefix, or is
  /// empty.
  /// \a shared_length is that prefix's prefix_match::shared_length, which then
  /// reaches at least the key's size.  A key that mismatches the prefix before
  /// its end does not qualify, however short it is.  A fixed-width key never
  /// ends in a prefix.
  [[nodiscard]] static constexpr bool key_matches_prefix_to_end(
      [[maybe_unused]] art_key_type remaining_key,
      [[maybe_unused]] unsigned shared_length) noexcept {
    if constexpr (std::is_same_v<Key, key_view>) {
      return remaining_key.size() <= shared_length;
    } else {
      return false;
    }
  }

  /// Whether an insert or upsert descent must restart because
  /// key_matches_prefix_to_end() holds for \a remaining_key and an inode's key
  /// prefix, \a shared_length being that prefix's prefix_match::shared_length.
  ///
  /// Keys are prefix-free, so the key ends there only if the inode's prefix
  /// was rewritten in place after the descent checked the parent, leaving the
  /// descent at the inode's old depth.  An I4 collapse lengthens it and moves
  /// the inode's version, or obsoletes the parent if it finished before the
  /// inode was read-locked.  A prefix split shortens it and write-locks the
  /// parent.  If both versions held, the key is a strict prefix of every key
  /// below the inode: a caller error, which this asserts on.
  [[nodiscard]] static constexpr bool must_restart_on_key_ending_in_prefix(
      art_key_type remaining_key, unsigned shared_length,
      const optimistic_lock::read_critical_section& parent_critical_section,
      const optimistic_lock::read_critical_section&
          node_critical_section) noexcept {
    if (key_matches_prefix_to_end(remaining_key, shared_length) &&
        (!parent_critical_section.check() || !node_critical_section.check()))
      return true;
    UNODB_DETAIL_ASSERT(
        !key_matches_prefix_to_end(remaining_key, shared_length));
    return false;
  }

  [[nodiscard]] try_get_result_type try_get(art_key_type k) const noexcept;

  /// Single-attempt insert.
  ///
  /// For variable-length keys (key_view) only, two keys may share more than
  /// key_prefix_capacity (7) bytes at a given depth, causing their dispatch
  /// bytes to collide.  When this happens, a single-child "chain" I4 node is
  /// created that consumes 7 prefix bytes + 1 dispatch byte, advancing depth
  /// by 8.  The insert then restarts from the root.  Subsequent attempts
  /// descend through the chain and either extend it (if keys still collide)
  /// or complete a normal two-child split.
  [[nodiscard]] try_update_result_type try_insert(
      art_key_type k, value_type v, olc_db_leaf_unique_ptr_type& cached_leaf);

  /// Single-attempt upsert (insert-or-apply-lambda).
  template <typename FN>
  [[nodiscard]] try_update_result_type try_upsert(
      art_key_type k, value_type v, FN fn,
      olc_db_leaf_unique_ptr_type& cached_leaf);

  /// Erase pass for upsert when the lambda returns upsert_action::erase.
  [[nodiscard]] try_update_result_type try_upsert_erase(
      art_key_type k, version_tag_type captured_ver);

  /// Build an inode chain encoding key bytes from start_depth to end.
  [[nodiscard]] detail::olc_node_ptr build_chain(
      art_key_type k, detail::olc_node_ptr child,
      detail::tree_depth<art_key_type> start_depth);

  [[nodiscard]] try_update_result_type try_remove(art_key_type k);

  /// Stack entry for key_view remove traversal.
  struct remove_entry {
    detail::olc_node_ptr node;
    std::byte key_byte;  // dispatch byte used to descend FROM this node
    version_tag_type version{};
    in_critical_section<detail::olc_node_ptr>* slot{nullptr};
  };
  using remove_stack_type = boost::container::small_vector<remove_entry, 32>;

  /// Two-pass removal with chain cleanup for variable-length keys.
  ///
  /// Pass 1 (downward): traverses from root to the target leaf, building
  /// a stack of inode entries with cached versions.  Single-child I4
  /// nodes are identified as chain members.
  ///
  /// Pass 2 (upward / chain cut): if the leaf is under a chain, delegates
  /// to try_chain_cut for atomic disconnection.  Otherwise, uses the
  /// standard remove_or_choose_subtree path.
  [[nodiscard]] try_update_result_type try_remove_key_view(
      art_key_type k,
      std::optional<version_tag_type> captured_ver = std::nullopt);

  /// Atomic chain cut: remove a leaf under a chain of single-child I4 nodes.
  ///
  /// Locks the chain bottom-up, then atomically disconnects the entire chain
  /// from its parent (the "cut point") in a single child-pointer update.
  /// Chain nodes are locked at the versions the downward pass read, up to the
  /// first whose version moved.  From there each node is read at its current
  /// version and must still lead to the node below it: a one-child I4 joins
  /// the chain, and the first other node becomes the cut-point parent, so a
  /// chain node that gained a child moves the cut point down.  The operation
  /// restarts without modifying the tree if a node it re-reads is obsolete or
  /// no longer leads to the node below it, if it would replace the cut-point
  /// parent in its own parent and that parent has changed, if the root pointer
  /// it would rewrite no longer points to stk[0], or if the cut-point parent is
  /// an I4 that will collapse and the inode it would leave cannot be
  /// write-locked without waiting, since waiting could deadlock against another
  /// chain cut that holds it.
  /// After the cut, the cut-point parent is shrunk or collapsed as needed
  /// to maintain well-formedness (no single-child I4 except during chain
  /// insert).  Disconnected nodes are reclaimed via QSBR.
  [[nodiscard]] try_update_result_type try_chain_cut(
      detail::olc_node_ptr chain_bottom, detail::olc_node_ptr leaf_ptr,
      optimistic_lock::write_guard parent_guard,
      optimistic_lock::write_guard chain_bottom_guard,
      optimistic_lock::write_guard leaf_guard, remove_stack_type& stk,
      std::size_t stk_n);

  /// Collapse an I4 after removing one of its two children: remove del_ci,
  /// promote the remaining child into *slot (or root if slot==nullptr), and
  /// reclaim the I4.  Serves only try_chain_cut, which runs only for key_view
  /// keys.  There the required can_collapse(del_ci) rejects a packed-value or
  /// keyless-leaf survivor, so the survivor is an inode.  The merge rewrites
  /// that inode's key prefix, so \a remaining_guard must hold its write lock.
  void collapse_i4(detail::olc_node_ptr i4_node, std::uint8_t del_ci,
                   in_critical_section<detail::olc_node_ptr>* slot,
                   optimistic_lock::write_guard& guard,
                   const optimistic_lock::write_guard& remaining_guard);

  /// Write-lock, without waiting, the child that removing \a child_to_delete
  /// from \a i4 leaves, if it is an inode: collapsing \a i4 prepends its
  /// prefix to that child's prefix.  Waiting could deadlock against a writer
  /// that holds that child and waits for one of the caller's locks.
  /// \pre The caller holds \a i4's write lock, \a i4 has exactly two
  /// children, and the child left is not a packed value.
  /// \param i4 The I4 to collapse
  /// \param child_to_delete Index of the child to remove (0 or 1)
  /// \param guard Receives the write guard; stays inactive for a leaf
  /// \return false if the caller must restart
  [[nodiscard]] static bool try_write_lock_i4_survivor(
      inode_4& i4, std::uint8_t child_to_delete,
      optimistic_lock::write_guard& guard) noexcept;

  /// Single-pass removal for fixed-width keys (no chain nodes).
  [[nodiscard]] try_update_result_type try_remove_fixed_width_key(
      art_key_type k);

  void delete_root_subtree() noexcept;

#ifdef UNODB_DETAIL_WITH_STATS
  void increase_memory_use(std::size_t delta) noexcept;
  void decrease_memory_use(std::size_t delta) noexcept;

  void increment_leaf_count(std::size_t leaf_size) noexcept {
    increase_memory_use(leaf_size);
    node_counts[as_i<node_type::LEAF>].fetch_add(1, std::memory_order_relaxed);
  }

  void decrement_leaf_count(std::size_t leaf_size) noexcept {
    decrease_memory_use(leaf_size);

    const auto old_leaf_count UNODB_DETAIL_USED_IN_DEBUG =
        node_counts[as_i<node_type::LEAF>].fetch_sub(1,
                                                     std::memory_order_relaxed);
    UNODB_DETAIL_ASSERT(old_leaf_count > 0);
  }

  template <class INode>
  constexpr void increment_inode_count() noexcept;

  template <class INode>
  constexpr void decrement_inode_count() noexcept;

  template <node_type NodeType>
  constexpr void account_growing_inode() noexcept;

  template <node_type NodeType>
  constexpr void account_shrinking_inode() noexcept;

  /// Merge accumulated stats from a parallel bulk_load subtree.
  /// For olc_db this is a no-op: atomic counters are updated directly.
  // cppcheck-suppress functionStatic
  constexpr void merge_bulk_load_stats(
      const detail::bulk_load_stats_accumulator& /*acc*/) noexcept {}

#endif  // UNODB_DETAIL_WITH_STATS

  // optimistic lock guarding the [root].
  alignas(
      detail::hardware_destructive_interference_size) mutable optimistic_lock
      root_pointer_lock;

  // The root of the tree, guarded by the [root_pointer_lock].
  in_critical_section<detail::olc_node_ptr> root{detail::olc_node_ptr{nullptr}};

  static_assert(sizeof(root_pointer_lock) + sizeof(root) <=
                detail::hardware_constructive_interference_size);

  /// Allocator for tree nodes (cold — read only at deallocation time).
  alignas(detail::hardware_destructive_interference_size)
      allocator_type allocator_{detail::olc_default_allocator};

  /// Heap reference (zero-size when no heap is configured via HeapTag).
  UNODB_DETAIL_NO_UNIQUE_ADDRESS detail::heap_holder_t<HeapTag, Value> heap_{};

#ifdef UNODB_DETAIL_WITH_STATS

  // Current logically allocated memory that is not scheduled to be reclaimed.
  // The total memory currently allocated is this plus the QSBR deallocation
  // backlog (qsbr::previous_interval_total_dealloc_size +
  // qsbr::current_interval_total_dealloc_size).
  alignas(detail::hardware_destructive_interference_size)
      std::atomic<std::size_t> current_memory_use{0};

  alignas(detail::hardware_destructive_interference_size)
      std::atomic<std::uint64_t> key_prefix_splits{0};

  template <class T>
  using atomic_array = std::array<std::atomic<typename T::value_type>,
                                  std::tuple_size<T>::value>;

  alignas(detail::hardware_destructive_interference_size)
      atomic_array<node_type_counter_array> node_counts{};
  alignas(detail::hardware_destructive_interference_size)
      atomic_array<inode_type_counter_array> growing_inode_counts{};
  alignas(detail::hardware_destructive_interference_size)
      atomic_array<inode_type_counter_array> shrinking_inode_counts{};

#endif  // UNODB_DETAIL_WITH_STATS

  friend auto detail::make_db_leaf_ptr<Key, Value, olc_db>(
      art_key_type, value_type, UNODB_DETAIL_NO_STATS_CONST olc_db&);

  /// detail::bulk_load_impl
  template <typename Db2, typename Fork2, typename It2>
  friend void detail::bulk_load_impl(Db2&, Fork2&&, std::size_t, It2, It2);

  /// detail::bulk_load_helpers
  template <typename, typename>
  friend struct detail::bulk_load_helpers;

  /// detail::bulk_build_chain
  template <class ArtPolicy2>
  friend typename ArtPolicy2::node_ptr detail::bulk_build_chain(
      UNODB_DETAIL_NO_STATS_CONST typename ArtPolicy2::db_type&,
      typename ArtPolicy2::art_key_type, typename ArtPolicy2::node_ptr,
      detail::tree_depth<typename ArtPolicy2::art_key_type>);

  template <class>
  friend class detail::basic_db_leaf_deleter;

  template <class>
  friend class detail::db_leaf_qsbr_deleter;

  template <typename, typename, class, typename>
  friend class detail::db_inode_qsbr_deleter;

  template <
      typename,                                       // Key
      typename,                                       // Value
      template <typename, typename, typename> class,  // Db
      template <class> class,                         // CriticalSectionPolicy
      class,                                          // LockPolicy
      class,                                          // ReadCriticalSection
      class,                                          // NodePtr
      template <typename, typename, typename> class,  // INodeDefs
      template <typename, typename, class, typename> class,  // INodeReclamator
      template <class> class,                                // LeafReclamator
      typename>                                              // HeapTag
  friend struct detail::basic_art_policy;

  template <class, class>
  friend class detail::basic_db_inode_deleter;

  friend struct detail::olc_impl_helpers;
};

namespace detail {

template <typename Key, typename Value, class INode, typename HeapTag>
using db_inode_qsbr_deleter_parent =
    unodb::detail::basic_db_inode_deleter<INode,
                                          unodb::olc_db<Key, Value, HeapTag>>;

template <typename Key, typename Value, class INode, typename HeapTag>
class db_inode_qsbr_deleter
    : public db_inode_qsbr_deleter_parent<Key, Value, INode, HeapTag> {
 public:
  using db_inode_qsbr_deleter_parent<Key, Value, INode,
                                     HeapTag>::db_inode_qsbr_deleter_parent;

  UNODB_DETAIL_DISABLE_MSVC_WARNING(26447)
  void operator()(INode* inode_ptr) noexcept {
    static_assert(std::is_trivially_destructible_v<INode>);

    const auto& alloc = this->get_db().get_allocator();
    alloc.defer_dealloc(inode_ptr, sizeof(INode), alloc.dealloc, alloc.ctx);

#ifdef UNODB_DETAIL_WITH_STATS
    this->get_db().template decrement_inode_count<INode>();
#endif  // UNODB_DETAIL_WITH_STATS
  }
  UNODB_DETAIL_RESTORE_MSVC_WARNINGS()
};

template <class Db>
class db_leaf_qsbr_deleter {
 public:
  using key_type = typename Db::key_type;
  using leaf_type = basic_leaf<leaf_key_type<key_type, typename Db::value_type>,
                               typename Db::header_type>;

  static_assert(std::is_trivially_destructible_v<leaf_type>);

  constexpr explicit db_leaf_qsbr_deleter(UNODB_DETAIL_NO_STATS_CONST Db& db_
                                          UNODB_DETAIL_LIFETIMEBOUND) noexcept
      : db_instance{db_} {}

  UNODB_DETAIL_DISABLE_MSVC_WARNING(26447)
  void operator()(leaf_type* to_delete) const noexcept {
    const auto leaf_size = to_delete->get_size();
    const auto& alloc = db_instance.get_allocator();
    alloc.defer_dealloc(to_delete, leaf_size, alloc.dealloc, alloc.ctx);

#ifdef UNODB_DETAIL_WITH_STATS
    db_instance.decrement_leaf_count(leaf_size);
#endif  // UNODB_DETAIL_WITH_STATS
  }
  UNODB_DETAIL_RESTORE_MSVC_WARNINGS()

  ~db_leaf_qsbr_deleter() = default;
  db_leaf_qsbr_deleter(const db_leaf_qsbr_deleter&) = default;
  db_leaf_qsbr_deleter& operator=(const db_leaf_qsbr_deleter&) = delete;
  db_leaf_qsbr_deleter(db_leaf_qsbr_deleter&&) = delete;
  db_leaf_qsbr_deleter& operator=(db_leaf_qsbr_deleter&&) = delete;

 private:
  // NOLINTNEXTLINE(cppcoreguidelines-avoid-const-or-ref-data-members)
  UNODB_DETAIL_NO_STATS_CONST Db& db_instance;
};

/// Return a reference to the unodb::optimistic_lock from the node header
/// associated with the unodb::detail::olc_node_ptr..
///
/// \note This returns the lock rather than trying to acquire the lock.
[[nodiscard]] inline auto& node_ptr_lock(const unodb::detail::olc_node_ptr& node
                                         UNODB_DETAIL_LIFETIMEBOUND) noexcept {
  return node.ptr<unodb::detail::olc_node_header*>()->lock();
}

#ifndef NDEBUG

template <typename Key, typename Value>
[[nodiscard]] auto& node_ptr_lock(
    const unodb::detail::olc_leaf_type<Key, Value>* const node
    UNODB_DETAIL_LIFETIMEBOUND) noexcept {
  return node->lock();
}

#endif

template <class INode>
[[nodiscard]] constexpr auto& lock(const INode& inode
                                   UNODB_DETAIL_LIFETIMEBOUND) noexcept {
  return inode.lock();
}

template <class T>
[[nodiscard]] T& obsolete(T& t UNODB_DETAIL_LIFETIMEBOUND,
                          unodb::optimistic_lock::write_guard& guard) noexcept {
  UNODB_DETAIL_ASSERT(guard.guards(lock(t)));

  // My first attempt was to pass guard by value and let it destruct at the end
  // of this scope, but due to copy elision (?) the destructor got called way
  // too late, after the owner node was destructed.
  guard.unlock_and_obsolete();

  return t;
}

[[nodiscard]] inline auto obsolete_child_by_index(
    std::uint8_t child UNODB_DETAIL_LIFETIMEBOUND,
    unodb::optimistic_lock::write_guard& guard) noexcept {
  guard.unlock_and_obsolete();

  return child;
}

// Wrap olc_inode_add in a struct so that the latter and not the former could be
// declared as friend of olc_db, avoiding the need to forward declare the likes
// of olc_db_leaf_unique_ptr.
struct olc_impl_helpers {
  // GCC 10 diagnoses parameters that are present only in uninstantiated if
  // constexpr branch, such as node_in_parent for olc_inode_256.
  UNODB_DETAIL_DISABLE_GCC_10_WARNING("-Wunused-parameter")

  template <typename Key, typename Value, typename HeapTag, class INode>
  [[nodiscard]] static std::optional<in_critical_section<olc_node_ptr>*>
  add_or_choose_subtree(
      INode& inode, std::byte key_byte, basic_art_key<Key> k, Value v,
      olc_db<Key, Value, HeapTag>& db_instance,
      tree_depth<basic_art_key<Key>> depth,
      optimistic_lock::read_critical_section& node_critical_section,
      in_critical_section<olc_node_ptr>* node_in_parent,
      optimistic_lock::read_critical_section& parent_critical_section,
      typename olc_art_policy<Key, Value, HeapTag>::db_leaf_unique_ptr&
          cached_leaf);

  UNODB_DETAIL_RESTORE_GCC_10_WARNINGS()

  /// \param remaining_key The key's bytes from \a inode's dispatch byte on.
  /// \param captured_ver Version observed by the upsert lambda.
  ///   Default (0) means no CAS check — used by plain remove().
  ///   Note: version 0 is a valid lock state (newly-created inode, never
  ///   write-locked). If a lambda observes version 0, the CAS gate is
  ///   skipped, but correctness is still guaranteed by write_guard's own
  ///   version validation (must_restart).
  template <typename Key, typename Value, typename HeapTag, class INode>
  [[nodiscard]] static std::optional<bool> remove_or_choose_subtree(
      INode& inode, basic_art_key<Key> remaining_key, basic_art_key<Key> k,
      olc_db<Key, Value, HeapTag>& db_instance,
      optimistic_lock::read_critical_section& parent_critical_section,
      optimistic_lock::read_critical_section& node_critical_section,
      in_critical_section<olc_node_ptr>* node_in_parent,
      in_critical_section<olc_node_ptr>** child_in_parent,
      optimistic_lock::read_critical_section* child_critical_section,
      node_type* child_type, olc_node_ptr* child,
      std::optional<version_tag_type> captured_ver = std::nullopt);

  /// Whether \a leaf, found for \a remaining_key's first byte, does not hold
  /// the key \a k, given that the descent reached \a leaf at \a k's depth.  A
  /// keyless leaf has no key to compare: a key with bytes left past that one
  /// extends the stored key.  At a depth that a prefix split or an I4 collapse
  /// made stale, a keyless leaf's answer can be wrong either way; the caller's
  /// later parent unlock or write lock restarts such a descent.
  template <typename Key, typename Value, typename HeapTag>
  [[nodiscard]] static constexpr bool leaf_key_mismatch(
      [[maybe_unused]] const olc_leaf_type<Key, Value>* leaf,
      [[maybe_unused]] basic_art_key<Key> remaining_key,
      [[maybe_unused]] basic_art_key<Key> k) noexcept {
    if constexpr (olc_art_policy<Key, Value,
                                 HeapTag>::can_eliminate_key_in_leaf) {
      return remaining_key.size() != 1;
    } else {
      return !leaf->matches(k);
    }
  }

  olc_impl_helpers() = delete;
};

//
// OLC inode classes extend the basic inode classes and wrap them with
// additional policy stuff.
//
// Note: These classes may assert that appropriate optimistic locks are held,
// but they do not take those locks.  That happens above the inode abstraction
// in the various algorithms which must follow the OLC patterns to ensure that
// they do not take action on data before they have verified that the optimistic
// condition remained true while data was read from the inode.
//

template <typename Key, typename Value, typename HeapTag>
using olc_inode_4_parent = basic_inode_4<olc_art_policy<Key, Value, HeapTag>>;

template <typename Key, typename Value, typename HeapTag>
class [[nodiscard]] olc_inode_4 final
    : public olc_inode_4_parent<Key, Value, HeapTag> {
  using parent_class = olc_inode_4_parent<Key, Value, HeapTag>;

 public:
  using db_type = olc_db<Key, Value, HeapTag>;
  using inode_16_type = olc_inode_16<Key, Value, HeapTag>;
  using art_key_type = basic_art_key<Key>;
  using tree_depth_type = tree_depth<art_key_type>;
  using leaf_type = olc_leaf_type<Key, Value>;
  using olc_db_leaf_unique_ptr_type = typename parent_class::db_leaf_unique_ptr;

  using parent_class::parent_class;

  using parent_class::init;
  void init(UNODB_DETAIL_NO_STATS_CONST db_type& db_instance,
            inode_16_type& source_node,
            unodb::optimistic_lock::write_guard& source_node_guard,
            std::uint8_t child_to_delete,
            unodb::optimistic_lock::write_guard& child_guard);

  // Overload for packed value deletion (no child lock).
  void init(UNODB_DETAIL_NO_STATS_CONST db_type& db_instance,
            inode_16_type& source_node,
            unodb::optimistic_lock::write_guard& source_node_guard,
            std::uint8_t child_to_delete);

  void init(key_view k1, art_key_type shifted_k2, tree_depth_type depth,
            const leaf_type* child1,
            olc_db_leaf_unique_ptr_type&& child2) noexcept {
    UNODB_DETAIL_ASSERT((node_ptr_lock<Key, Value>(child1).is_write_locked()));

    parent_class::init(k1, shifted_k2, depth, child1, std::move(child2));
  }

  void init(olc_node_ptr source_node, unsigned len, tree_depth_type depth,
            olc_db_leaf_unique_ptr_type&& child1) {
    UNODB_DETAIL_ASSERT(node_ptr_lock(source_node).is_write_locked());

    parent_class::init(source_node, len, depth, std::move(child1));
  }

  template <typename... Args>
  [[nodiscard]] auto add_or_choose_subtree(Args&&... args) {
    return olc_impl_helpers::add_or_choose_subtree(*this,
                                                   std::forward<Args>(args)...);
  }

  template <typename... Args>
  [[nodiscard]] auto remove_or_choose_subtree(Args&&... args) {
    return olc_impl_helpers::remove_or_choose_subtree(
        *this, std::forward<Args>(args)...);
  }

  void remove(std::uint8_t child_index,
              UNODB_DETAIL_NO_STATS_CONST db_type& db_instance) noexcept {
    UNODB_DETAIL_ASSERT(lock(*this).is_write_locked());

    parent_class::remove(child_index, db_instance);
  }

  /// Remove a child of this two-child I4 and return the other one, with this
  /// I4's prefix and dispatch byte prepended to its prefix if it is an inode.
  /// \param child_to_delete Index of the child to remove (0 or 1)
  /// \param child_to_leave_guard Write guard on the remaining child if it is an
  /// inode; inactive for a leaf
  /// \param db_instance Database instance
  [[nodiscard]] auto leave_last_child(
      std::uint8_t child_to_delete,
      [[maybe_unused]] const optimistic_lock::write_guard& child_to_leave_guard,
      UNODB_DETAIL_NO_STATS_CONST db_type& db_instance) noexcept {
    UNODB_DETAIL_ASSERT(lock(*this).is_obsoleted_by_this_thread());
    UNODB_DETAIL_ASSERT(node_ptr_lock(this->children[child_to_delete].load())
                            .is_obsoleted_by_this_thread());
#ifndef NDEBUG
    const auto child_to_leave_ptr{
        this->children[parent_class::other_child_index(child_to_delete)]
            .load()};
    UNODB_DETAIL_ASSERT(
        child_to_leave_ptr.type() == node_type::LEAF ||
        child_to_leave_guard.guards(node_ptr_lock(child_to_leave_ptr)));
#endif

    return parent_class::leave_last_child(child_to_delete, db_instance);
  }

  [[gnu::cold]] UNODB_DETAIL_NOINLINE void dump(std::ostream& os,
                                                bool recursive) const {
    os << ", ";
    lock(*this).dump(os);
    parent_class::dump(os, recursive);
  }
};  // basic_inode_4

using olc_inode_4_test_type = olc_inode_4<std::uint64_t, unodb::value_view>;
// 48 (or 56) == sizeof(inode_4)
#ifndef _MSC_VER
#ifdef NDEBUG
static_assert(sizeof(olc_inode_4_test_type) == 48 + 8);
#else
static_assert(sizeof(olc_inode_4_test_type) == 48 + 24);
#endif
#else  // #ifndef _MSC_VER
#ifdef NDEBUG
static_assert(sizeof(olc_inode_4_test_type) == 56 + 8);
#else
static_assert(sizeof(olc_inode_4_test_type) == 56 + 24);
#endif
#endif  // #ifndef _MSC_VER

template <typename Key, typename Value, typename HeapTag>
using olc_inode_16_parent = basic_inode_16<olc_art_policy<Key, Value, HeapTag>>;

template <typename Key, typename Value, typename HeapTag>
class [[nodiscard]] olc_inode_16 final
    : public olc_inode_16_parent<Key, Value, HeapTag> {
  using parent_class = olc_inode_16_parent<Key, Value, HeapTag>;

 public:
  using typename parent_class::find_result;
  using db_type = olc_db<Key, Value, HeapTag>;
  using inode_4_type = olc_inode_4<Key, Value, HeapTag>;
  using inode_48_type = olc_inode_48<Key, Value, HeapTag>;
  using art_key_type = basic_art_key<Key>;
  using tree_depth_type = tree_depth<art_key_type>;
  using olc_db_leaf_unique_ptr_type = typename parent_class::db_leaf_unique_ptr;

  using parent_class::init;
  using parent_class::parent_class;

  void init(UNODB_DETAIL_NO_STATS_CONST db_type& db_instance,
            inode_4_type& source_node,
            unodb::optimistic_lock::write_guard& source_node_guard,
            olc_db_leaf_unique_ptr_type&& child, tree_depth_type depth,
            std::byte key_byte) noexcept {
    UNODB_DETAIL_ASSERT(source_node_guard.guards(lock(source_node)));
    parent_class::init(db_instance, obsolete(source_node, source_node_guard),
                       std::move(child), depth, key_byte);
    UNODB_DETAIL_ASSERT(!source_node_guard.active());
  }

  void init(UNODB_DETAIL_NO_STATS_CONST db_type& db_instance,
            inode_4_type& source_node,
            unodb::optimistic_lock::write_guard& source_node_guard,
            olc_node_ptr packed_value, tree_depth_type depth,
            std::byte key_byte) noexcept {
    UNODB_DETAIL_ASSERT(source_node_guard.guards(lock(source_node)));
    parent_class::init(db_instance, obsolete(source_node, source_node_guard),
                       packed_value, depth, key_byte);
    UNODB_DETAIL_ASSERT(!source_node_guard.active());
  }

  void init(UNODB_DETAIL_NO_STATS_CONST db_type& db_instance,
            inode_48_type& source_node,
            unodb::optimistic_lock::write_guard& source_node_guard,
            std::uint8_t child_to_delete,
            unodb::optimistic_lock::write_guard& child_guard) noexcept;

  void init(UNODB_DETAIL_NO_STATS_CONST db_type& db_instance,
            inode_48_type& source_node,
            unodb::optimistic_lock::write_guard& source_node_guard,
            std::uint8_t child_to_delete) noexcept;

  template <typename... Args>
  [[nodiscard]] auto add_or_choose_subtree(Args&&... args) {
    return olc_impl_helpers::add_or_choose_subtree(*this,
                                                   std::forward<Args>(args)...);
  }

  template <typename... Args>
  [[nodiscard]] auto remove_or_choose_subtree(Args&&... args) {
    return olc_impl_helpers::remove_or_choose_subtree(
        *this, std::forward<Args>(args)...);
  }

  void remove(std::uint8_t child_index,
              UNODB_DETAIL_NO_STATS_CONST db_type& db_instance) noexcept {
    UNODB_DETAIL_ASSERT(lock(*this).is_write_locked());

    parent_class::remove(child_index, db_instance);
  }

  [[nodiscard]] find_result find_child(std::byte key_byte) noexcept {
#ifdef UNODB_DETAIL_THREAD_SANITIZER
    const auto children_count_ = this->get_children_count();
    for (unsigned i = 0; i < children_count_; ++i)
      if (parent_class::keys.byte_array[i] == key_byte)
        return std::make_pair(i, &parent_class::children[i]);
    return parent_class::child_not_found;
#else
    return parent_class::find_child(key_byte);
#endif
  }

  [[gnu::cold]] UNODB_DETAIL_NOINLINE void dump(std::ostream& os,
                                                bool recursive) const {
    os << ", ";
    lock(*this).dump(os);
    parent_class::dump(os, recursive);
  }
};

using olc_inode_16_test_type = olc_inode_16<std::uint64_t, unodb::value_view>;
// 160 == sizeof(inode_16)
#ifdef NDEBUG
static_assert(sizeof(olc_inode_16_test_type) == 160 + 16);
#else   // #ifdef NDEBUG
static_assert(sizeof(olc_inode_16_test_type) == 160 + 32);
#endif  // #ifdef NDEBUG

template <typename Key, typename Value, typename HeapTag>
void olc_inode_4<Key, Value, HeapTag>::init(
    UNODB_DETAIL_NO_STATS_CONST db_type& db_instance,
    inode_16_type& source_node,
    unodb::optimistic_lock::write_guard& source_node_guard,
    std::uint8_t child_to_delete,
    unodb::optimistic_lock::write_guard& child_guard) {
  UNODB_DETAIL_ASSERT(source_node_guard.guards(lock(source_node)));
  UNODB_DETAIL_ASSERT(child_guard.active());

  parent_class::init(db_instance, obsolete(source_node, source_node_guard),
                     obsolete_child_by_index(child_to_delete, child_guard));

  UNODB_DETAIL_ASSERT(!source_node_guard.active());
  UNODB_DETAIL_ASSERT(!child_guard.active());
}

template <typename Key, typename Value, typename HeapTag>
void olc_inode_4<Key, Value, HeapTag>::init(
    UNODB_DETAIL_NO_STATS_CONST db_type& db_instance,
    inode_16_type& source_node,
    unodb::optimistic_lock::write_guard& source_node_guard,
    std::uint8_t child_to_delete) {
  UNODB_DETAIL_ASSERT(source_node_guard.guards(lock(source_node)));
  parent_class::init(db_instance, obsolete(source_node, source_node_guard),
                     child_to_delete);
  UNODB_DETAIL_ASSERT(!source_node_guard.active());
}

template <typename Key, typename Value, typename HeapTag>
using olc_inode_48_parent = basic_inode_48<olc_art_policy<Key, Value, HeapTag>>;

template <typename Key, typename Value, typename HeapTag>
class [[nodiscard]] olc_inode_48 final
    : public olc_inode_48_parent<Key, Value, HeapTag> {
  using parent_class = olc_inode_48_parent<Key, Value, HeapTag>;

 public:
  using db_type = olc_db<Key, Value, HeapTag>;
  using inode_16_type = olc_inode_16<Key, Value, HeapTag>;
  using inode_256_type = olc_inode_256<Key, Value, HeapTag>;
  using art_key_type = basic_art_key<Key>;
  using tree_depth_type = tree_depth<art_key_type>;
  using olc_db_leaf_unique_ptr_type = typename parent_class::db_leaf_unique_ptr;

  using parent_class::parent_class;

  using parent_class::init;
  void init(UNODB_DETAIL_NO_STATS_CONST db_type& db_instance,
            inode_16_type& source_node,
            unodb::optimistic_lock::write_guard& source_node_guard,
            olc_db_leaf_unique_ptr_type&& child, tree_depth_type depth,
            std::byte key_byte) noexcept {
    UNODB_DETAIL_ASSERT(source_node_guard.guards(lock(source_node)));
    parent_class::init(db_instance, obsolete(source_node, source_node_guard),
                       std::move(child), depth, key_byte);
    UNODB_DETAIL_ASSERT(!source_node_guard.active());
  }

  void init(UNODB_DETAIL_NO_STATS_CONST db_type& db_instance,
            inode_16_type& source_node,
            unodb::optimistic_lock::write_guard& source_node_guard,
            olc_node_ptr packed_value, tree_depth_type depth,
            std::byte key_byte) noexcept {
    UNODB_DETAIL_ASSERT(source_node_guard.guards(lock(source_node)));
    parent_class::init(db_instance, obsolete(source_node, source_node_guard),
                       packed_value, depth, key_byte);
    UNODB_DETAIL_ASSERT(!source_node_guard.active());
  }

  void init(UNODB_DETAIL_NO_STATS_CONST db_type& db_instance,
            inode_256_type& source_node,
            unodb::optimistic_lock::write_guard& source_node_guard,
            std::uint8_t child_to_delete,
            unodb::optimistic_lock::write_guard& child_guard) noexcept;

  void init(UNODB_DETAIL_NO_STATS_CONST db_type& db_instance,
            inode_256_type& source_node,
            unodb::optimistic_lock::write_guard& source_node_guard,
            std::uint8_t child_to_delete) noexcept;

  template <typename... Args>
  [[nodiscard]] auto add_or_choose_subtree(Args&&... args) {
    return olc_impl_helpers::add_or_choose_subtree(*this,
                                                   std::forward<Args>(args)...);
  }

  template <typename... Args>
  [[nodiscard]] auto remove_or_choose_subtree(Args&&... args) {
    return olc_impl_helpers::remove_or_choose_subtree(
        *this, std::forward<Args>(args)...);
  }

  void remove(std::uint8_t child_index,
              UNODB_DETAIL_NO_STATS_CONST db_type& db_instance) noexcept {
    UNODB_DETAIL_ASSERT(lock(*this).is_write_locked());

    parent_class::remove(child_index, db_instance);
  }

  [[gnu::cold]] UNODB_DETAIL_NOINLINE void dump(std::ostream& os,
                                                bool recursive) const {
    os << ", ";
    lock(*this).dump(os);
    parent_class::dump(os, recursive);
  }
};

using olc_inode_48_test_type = olc_inode_48<std::uint64_t, unodb::value_view>;
// sizeof(inode_48) == 672 on AVX2, 656 otherwise
#ifdef NDEBUG
// AVX2 too. Padding?
static_assert(sizeof(olc_inode_48_test_type) == 656 + 16);
#else  // #ifdef NDEBUG
#if defined(UNODB_DETAIL_AVX2)
static_assert(sizeof(olc_inode_48_test_type) == 672 + 32);
#else
static_assert(sizeof(olc_inode_48_test_type) == 656 + 32);
#endif
#endif  // #ifdef NDEBUG

template <typename Key, typename Value, typename HeapTag>
void olc_inode_16<Key, Value, HeapTag>::init(
    UNODB_DETAIL_NO_STATS_CONST db_type& db_instance,
    inode_48_type& source_node,
    unodb::optimistic_lock::write_guard& source_node_guard,
    std::uint8_t child_to_delete,
    unodb::optimistic_lock::write_guard& child_guard) noexcept {
  UNODB_DETAIL_ASSERT(source_node_guard.guards(lock(source_node)));
  UNODB_DETAIL_ASSERT(child_guard.active());

  parent_class::init(db_instance, obsolete(source_node, source_node_guard),
                     obsolete_child_by_index(child_to_delete, child_guard));

  UNODB_DETAIL_ASSERT(!source_node_guard.active());
  UNODB_DETAIL_ASSERT(!child_guard.active());
}

template <typename Key, typename Value, typename HeapTag>
void olc_inode_16<Key, Value, HeapTag>::init(
    UNODB_DETAIL_NO_STATS_CONST db_type& db_instance,
    inode_48_type& source_node,
    unodb::optimistic_lock::write_guard& source_node_guard,
    std::uint8_t child_to_delete) noexcept {
  UNODB_DETAIL_ASSERT(source_node_guard.guards(lock(source_node)));
  parent_class::init(db_instance, obsolete(source_node, source_node_guard),
                     child_to_delete);
  UNODB_DETAIL_ASSERT(!source_node_guard.active());
}

template <typename Key, typename Value, typename HeapTag>
using olc_inode_256_parent =
    basic_inode_256<olc_art_policy<Key, Value, HeapTag>>;

template <typename Key, typename Value, typename HeapTag>
class [[nodiscard]] olc_inode_256 final
    : public olc_inode_256_parent<Key, Value, HeapTag> {
  using parent_class = olc_inode_256_parent<Key, Value, HeapTag>;

 public:
  using db_type = olc_db<Key, Value, HeapTag>;
  using inode_48_type = olc_inode_48<Key, Value, HeapTag>;
  using art_key_type = basic_art_key<Key>;
  using tree_depth_type = tree_depth<art_key_type>;
  using olc_db_leaf_unique_ptr_type = typename parent_class::db_leaf_unique_ptr;

  using parent_class::parent_class;

  using parent_class::init;
  void init(UNODB_DETAIL_NO_STATS_CONST db_type& db_instance,
            inode_48_type& source_node,
            unodb::optimistic_lock::write_guard& source_node_guard,
            olc_db_leaf_unique_ptr_type&& child, tree_depth_type depth,
            std::byte key_byte) noexcept {
    UNODB_DETAIL_ASSERT(source_node_guard.guards(lock(source_node)));
    parent_class::init(db_instance, obsolete(source_node, source_node_guard),
                       std::move(child), depth, key_byte);
    UNODB_DETAIL_ASSERT(!source_node_guard.active());
  }

  void init(UNODB_DETAIL_NO_STATS_CONST db_type& db_instance,
            inode_48_type& source_node,
            unodb::optimistic_lock::write_guard& source_node_guard,
            olc_node_ptr packed_value, tree_depth_type depth,
            std::byte key_byte) noexcept {
    UNODB_DETAIL_ASSERT(source_node_guard.guards(lock(source_node)));
    parent_class::init(db_instance, obsolete(source_node, source_node_guard),
                       packed_value, depth, key_byte);
    UNODB_DETAIL_ASSERT(!source_node_guard.active());
  }

  template <typename... Args>
  [[nodiscard]] auto add_or_choose_subtree(Args&&... args) {
    return olc_impl_helpers::add_or_choose_subtree(*this,
                                                   std::forward<Args>(args)...);
  }

  template <typename... Args>
  [[nodiscard]] auto remove_or_choose_subtree(Args&&... args) {
    return olc_impl_helpers::remove_or_choose_subtree(
        *this, std::forward<Args>(args)...);
  }

  void remove(std::uint8_t child_index,
              UNODB_DETAIL_NO_STATS_CONST db_type& db_instance) noexcept {
    UNODB_DETAIL_ASSERT(lock(*this).is_write_locked());

    parent_class::remove(child_index, db_instance);
  }

  [[gnu::cold]] UNODB_DETAIL_NOINLINE void dump(std::ostream& os,
                                                bool recursive) const {
    os << ", ";
    lock(*this).dump(os);
    parent_class::dump(os, recursive);
  }
};

using olc_inode_256_test_type = olc_inode_256<std::uint64_t, unodb::value_view>;
// 2064 == sizeof(inode_256)
#ifdef NDEBUG
static_assert(sizeof(olc_inode_256_test_type) == 2064 + 8);
#else
static_assert(sizeof(olc_inode_256_test_type) == 2064 + 24);
#endif

template <typename Key, typename Value, typename HeapTag>
void olc_inode_48<Key, Value, HeapTag>::init(
    UNODB_DETAIL_NO_STATS_CONST db_type& db_instance,
    inode_256_type& source_node,
    unodb::optimistic_lock::write_guard& source_node_guard,
    std::uint8_t child_to_delete,
    unodb::optimistic_lock::write_guard& child_guard) noexcept {
  UNODB_DETAIL_ASSERT(source_node_guard.guards(lock(source_node)));
  UNODB_DETAIL_ASSERT(child_guard.active());

  parent_class::init(db_instance, obsolete(source_node, source_node_guard),
                     obsolete_child_by_index(child_to_delete, child_guard));

  UNODB_DETAIL_ASSERT(!source_node_guard.active());
  UNODB_DETAIL_ASSERT(!child_guard.active());
}

template <typename Key, typename Value, typename HeapTag>
void olc_inode_48<Key, Value, HeapTag>::init(
    UNODB_DETAIL_NO_STATS_CONST db_type& db_instance,
    inode_256_type& source_node,
    unodb::optimistic_lock::write_guard& source_node_guard,
    std::uint8_t child_to_delete) noexcept {
  UNODB_DETAIL_ASSERT(source_node_guard.guards(lock(source_node)));
  parent_class::init(db_instance, obsolete(source_node, source_node_guard),
                     child_to_delete);
  UNODB_DETAIL_ASSERT(!source_node_guard.active());
}

UNODB_DETAIL_DISABLE_MSVC_WARNING(26440)
UNODB_DETAIL_DISABLE_MSVC_WARNING(26411)
UNODB_DETAIL_DISABLE_MSVC_WARNING(26415)
UNODB_DETAIL_DISABLE_MSVC_WARNING(26460)
template <typename Key, typename Value, typename HeapTag>
void create_leaf_if_needed(
    typename olc_art_policy<Key, Value, HeapTag>::db_leaf_unique_ptr&
        cached_leaf,
    basic_art_key<Key> k, Value v,
    unodb::olc_db<Key, Value, HeapTag>& db_instance) {
  if constexpr (olc_art_policy<Key, Value, HeapTag>::can_eliminate_leaf) {
    // No leaf allocation needed — values are packed in inode slots.
  } else {
    if (UNODB_DETAIL_LIKELY(cached_leaf == nullptr)) {
      UNODB_DETAIL_ASSERT(&cached_leaf.get_deleter().get_db() == &db_instance);
      // Do not assign because we do not need to assign the deleter
      // NOLINTNEXTLINE(misc-uniqueptr-reset-release)
      cached_leaf.reset(olc_art_policy<Key, Value, HeapTag>::make_db_leaf_ptr(
                            k, v, db_instance)
                            .release());
    }
  }
}
UNODB_DETAIL_RESTORE_MSVC_WARNINGS()
UNODB_DETAIL_RESTORE_MSVC_WARNINGS()
UNODB_DETAIL_RESTORE_MSVC_WARNINGS()
UNODB_DETAIL_RESTORE_MSVC_WARNINGS()

UNODB_DETAIL_DISABLE_MSVC_WARNING(26460)
template <typename Key, typename Value, typename HeapTag, class INode>
[[nodiscard]] std::optional<in_critical_section<olc_node_ptr>*>
olc_impl_helpers::add_or_choose_subtree(
    INode& inode, std::byte key_byte, basic_art_key<Key> k, Value v,
    olc_db<Key, Value, HeapTag>& db_instance,
    tree_depth<basic_art_key<Key>> depth,
    optimistic_lock::read_critical_section& node_critical_section,
    in_critical_section<olc_node_ptr>* node_in_parent,
    optimistic_lock::read_critical_section& parent_critical_section,
    typename olc_art_policy<Key, Value, HeapTag>::db_leaf_unique_ptr&
        cached_leaf) {
  auto* const child_in_parent = inode.find_child(key_byte).second;

  if (child_in_parent == nullptr) {
    create_leaf_if_needed(cached_leaf, k, v, db_instance);

    const auto children_count = inode.get_children_count();

    if constexpr (!std::is_same_v<INode, olc_inode_256<Key, Value, HeapTag>>) {
      if (UNODB_DETAIL_UNLIKELY(children_count == INode::capacity)) {
        if constexpr (detail::olc_art_policy<Key, Value,
                                             HeapTag>::full_key_in_inode_path ||
                      detail::olc_art_policy<Key, Value, HeapTag>::has_heap) {
          const auto chain_start =
              static_cast<tree_depth<basic_art_key<Key>>>(depth + 1);
          if (chain_start < k.size()) {
            // OOM safety: build chain BEFORE acquiring write guards.
            detail::olc_node_ptr chain_top{};
            if constexpr (detail::olc_art_policy<Key, Value,
                                                 HeapTag>::can_eliminate_leaf) {
              chain_top = db_instance.build_chain(
                  k, detail::olc_art_policy<Key, Value, HeapTag>::pack_value(v),
                  chain_start);
            } else {
              create_leaf_if_needed(cached_leaf, k, v, db_instance);
              UNODB_DETAIL_DISABLE_MSVC_WARNING(26815)
              const auto leaf_ptr =
                  detail::olc_node_ptr{cached_leaf.release(), node_type::LEAF};
              UNODB_DETAIL_RESTORE_MSVC_WARNINGS()
              chain_top = db_instance.build_chain(k, leaf_ptr, chain_start);
            }
            typename detail::olc_art_policy<Key, Value, HeapTag>::subtree_guard
                chain_guard{chain_top, db_instance};
            auto larger_node{
                INode::larger_derived_type::create(db_instance, inode)};
            chain_guard.release();
            detail::sync(detail::sync_before_insert_grow_guard);
            {
              const optimistic_lock::write_guard write_unlock_on_exit{
                  std::move(parent_critical_section)};
              if (UNODB_DETAIL_UNLIKELY(write_unlock_on_exit.must_restart())) {
                detail::olc_art_policy<Key, Value, HeapTag>::delete_subtree(
                    chain_top, db_instance);
                return {};
              }

              optimistic_lock::write_guard node_write_guard{
                  std::move(node_critical_section)};
              if (UNODB_DETAIL_UNLIKELY(node_write_guard.must_restart())) {
                detail::olc_art_policy<Key, Value, HeapTag>::delete_subtree(
                    chain_top, db_instance);
                return {};
              }

              larger_node->init(db_instance, inode, node_write_guard, chain_top,
                                depth, key_byte);
              *node_in_parent = detail::olc_node_ptr{
                  larger_node.release(), INode::larger_derived_type::type};

              auto& new_inode =
                  *node_in_parent->load()
                       .template ptr<typename INode::larger_derived_type*>();
              auto [ci_g, slot_g] = new_inode.find_child(key_byte);
              new_inode.clear_value_bit(ci_g);

              UNODB_DETAIL_ASSERT(!node_write_guard.active());
            }

#ifdef UNODB_DETAIL_WITH_STATS
            db_instance.template account_growing_inode<
                INode::larger_derived_type::type>();
#endif  // UNODB_DETAIL_WITH_STATS

            return child_in_parent;
          }
        }
        auto larger_node{
            INode::larger_derived_type::create(db_instance, inode)};
        {
          const optimistic_lock::write_guard write_unlock_on_exit{
              std::move(parent_critical_section)};
          if (UNODB_DETAIL_UNLIKELY(write_unlock_on_exit.must_restart()))
            return {};  // LCOV_EXCL_LINE

          optimistic_lock::write_guard node_write_guard{
              std::move(node_critical_section)};
          if (UNODB_DETAIL_UNLIKELY(node_write_guard.must_restart())) return {};

          if constexpr (detail::olc_art_policy<Key, Value,
                                               HeapTag>::can_eliminate_leaf) {
            larger_node->init(
                db_instance, inode, node_write_guard,
                detail::olc_art_policy<Key, Value, HeapTag>::pack_value(v),
                depth, key_byte);
          } else {
            larger_node->init(db_instance, inode, node_write_guard,
                              std::move(cached_leaf), depth, key_byte);
          }
          *node_in_parent = detail::olc_node_ptr{
              larger_node.release(), INode::larger_derived_type::type};

          UNODB_DETAIL_ASSERT(!node_write_guard.active());
        }

#ifdef UNODB_DETAIL_WITH_STATS
        db_instance
            .template account_growing_inode<INode::larger_derived_type::type>();
#endif  // UNODB_DETAIL_WITH_STATS

        return child_in_parent;
      }
    }

    if constexpr (detail::olc_art_policy<Key, Value,
                                         HeapTag>::full_key_in_inode_path ||
                  detail::olc_art_policy<Key, Value, HeapTag>::has_heap) {
      const auto chain_start =
          static_cast<tree_depth<basic_art_key<Key>>>(depth + 1);
      if (chain_start < k.size()) {
        // OOM safety: build chain BEFORE acquiring write guard.
        detail::olc_node_ptr chain_top{};
        if constexpr (detail::olc_art_policy<Key, Value,
                                             HeapTag>::can_eliminate_leaf) {
          chain_top = db_instance.build_chain(
              k, detail::olc_art_policy<Key, Value, HeapTag>::pack_value(v),
              chain_start);
        } else {
          create_leaf_if_needed(cached_leaf, k, v, db_instance);
          UNODB_DETAIL_DISABLE_MSVC_WARNING(26815)
          const auto leaf_ptr =
              detail::olc_node_ptr{cached_leaf.release(), node_type::LEAF};
          UNODB_DETAIL_RESTORE_MSVC_WARNINGS()
          chain_top = db_instance.build_chain(k, leaf_ptr, chain_start);
        }

        detail::sync(detail::sync_before_nonfull_chain_guard);
        const optimistic_lock::write_guard write_unlock_on_exit{
            std::move(node_critical_section)};
        if (UNODB_DETAIL_UNLIKELY(write_unlock_on_exit.must_restart())) {
          detail::olc_art_policy<Key, Value, HeapTag>::delete_subtree(
              chain_top, db_instance);
          return {};  // LCOV_EXCL_LINE
        }

        if (UNODB_DETAIL_UNLIKELY(!parent_critical_section.try_read_unlock())) {
          detail::olc_art_policy<Key, Value,
                                 HeapTag>::delete_subtree(  // LCOV_EXCL_LINE
              chain_top, db_instance);
          return {};  // LCOV_EXCL_LINE
        }

        if constexpr (detail::olc_art_policy<Key, Value,
                                             HeapTag>::can_eliminate_leaf) {
          // Insert packed value first (sets value bit), then overwrite
          // with chain_top and clear value bit.
          inode.add_to_nonfull(
              detail::olc_art_policy<Key, Value, HeapTag>::pack_value(v), depth,
              key_byte, children_count);
          std::atomic_signal_fence(std::memory_order_acq_rel);
          auto [ci_nf, slot_nf] = inode.find_child(key_byte);
          UNODB_DETAIL_ASSERT(slot_nf != nullptr);
          *slot_nf = chain_top;
          inode.clear_value_bit(ci_nf);
        } else {
          // node_ptr overload; value bitmask disabled when
          // can_eliminate_leaf is false.
          inode.add_to_nonfull(chain_top, depth, key_byte, children_count);
        }

        return child_in_parent;
      }
    }

    const optimistic_lock::write_guard write_unlock_on_exit{
        std::move(node_critical_section)};
    if (UNODB_DETAIL_UNLIKELY(write_unlock_on_exit.must_restart())) return {};

    if (UNODB_DETAIL_UNLIKELY(!parent_critical_section.try_read_unlock()))
      return {};  // LCOV_EXCL_LINE

    inode.add_to_nonfull(
        [&]() noexcept -> auto {
          if constexpr (detail::olc_art_policy<Key, Value,
                                               HeapTag>::can_eliminate_leaf)
            return detail::olc_art_policy<Key, Value, HeapTag>::pack_value(v);
          else
            return std::move(cached_leaf);
        }(),
        depth, key_byte, children_count);
  }

  return child_in_parent;
}
UNODB_DETAIL_RESTORE_MSVC_WARNINGS()

UNODB_DETAIL_DISABLE_MSVC_WARNING(26460)
template <typename Key, typename Value, typename HeapTag, class INode>
// cppcheck-suppress missingReturn
[[nodiscard]] std::optional<bool> olc_impl_helpers::remove_or_choose_subtree(
    INode& inode, basic_art_key<Key> remaining_key, basic_art_key<Key> k,
    olc_db<Key, Value, HeapTag>& db_instance,
    optimistic_lock::read_critical_section& parent_critical_section,
    optimistic_lock::read_critical_section& node_critical_section,
    in_critical_section<olc_node_ptr>* node_in_parent,
    in_critical_section<olc_node_ptr>** child_in_parent,
    optimistic_lock::read_critical_section* child_critical_section,
    node_type* child_type, olc_node_ptr* child,
    std::optional<version_tag_type> captured_ver) {
  const auto [child_i, found_child]{inode.find_child(remaining_key[0])};

  if (found_child == nullptr) {
    if (UNODB_DETAIL_UNLIKELY(!parent_critical_section.try_read_unlock()))
      return {};
    if (UNODB_DETAIL_UNLIKELY(!node_critical_section.try_read_unlock()))
      return {};  // LCOV_EXCL_LINE

    return false;
  }

  *child = found_child->load();

  if (UNODB_DETAIL_UNLIKELY(!node_critical_section.check())) return {};

  if constexpr (olc_art_policy<Key, Value, HeapTag>::can_eliminate_leaf) {
    detail::sync(detail::sync_before_remove_value_bit_read);
    if (inode.is_value_in_slot(child_i)) {
      // A key with bytes left past this packed value is not stored: it extends
      // the stored key.  The descent also gets here with a stored key if a
      // prefix split or an I4 collapse left it at this node's old depth; each
      // writes or obsoletes the parent, so the parent's unlock restarts it.
      if (remaining_key.size() != 1) {
        if (UNODB_DETAIL_UNLIKELY(!parent_critical_section.try_read_unlock()))
          return {};
        if (UNODB_DETAIL_UNLIKELY(!node_critical_section.try_read_unlock()))
          return {};
        return false;
      }
      *child_in_parent = nullptr;
      const auto is_node_min_size{inode.is_min_size()};
      detail::sync(detail::sync_before_remove_write_guard);

      // CAS version gate: if called from try_upsert_erase, verify the
      // inode version matches what the lambda observed.
      if (UNODB_DETAIL_UNLIKELY(captured_ver.has_value()) &&
          node_critical_section.get() != *captured_ver)
        return {};

      if (UNODB_DETAIL_LIKELY(!is_node_min_size)) {
        if (UNODB_DETAIL_UNLIKELY(!parent_critical_section.try_read_unlock()))
          return {};
        const optimistic_lock::write_guard node_guard{
            std::move(node_critical_section)};
        if (UNODB_DETAIL_UNLIKELY(node_guard.must_restart())) return {};
        inode.remove(child_i, db_instance);
      } else if constexpr (std::is_same_v<INode,
                                          olc_inode_4<Key, Value, HeapTag>>) {
        // Min-size I4 with packed value — don't collapse for now (D3).
        // Just remove the child, leaving I4 with 1 child.
        if (UNODB_DETAIL_UNLIKELY(!parent_critical_section.try_read_unlock()))
          return {};
        const optimistic_lock::write_guard node_guard{
            std::move(node_critical_section)};
        if (UNODB_DETAIL_UNLIKELY(node_guard.must_restart())) return {};
        inode.remove(child_i, db_instance);
      } else {
        // Larger inode at min_size with packed value — shrink.
        // No child_guard needed since packed values have no lock.
        auto smaller_node{
            INode::smaller_derived_type::create(db_instance, inode)};

        const optimistic_lock::write_guard parent_guard{
            std::move(parent_critical_section)};
        if (UNODB_DETAIL_UNLIKELY(parent_guard.must_restart())) return {};

        optimistic_lock::write_guard node_guard{
            std::move(node_critical_section)};
        if (UNODB_DETAIL_UNLIKELY(node_guard.must_restart())) return {};

        smaller_node->init(db_instance, inode, node_guard, child_i);
        *node_in_parent = detail::olc_node_ptr{
            smaller_node.release(), INode::smaller_derived_type::type};
#ifdef UNODB_DETAIL_WITH_STATS
        db_instance.template account_shrinking_inode<INode::type>();
#endif  // UNODB_DETAIL_WITH_STATS
      }
      return true;
    }
  }

  // A concurrent writer may clear the bitmask between check() above and
  // the is_value_in_slot read.  Re-validate version before dereferencing child
  // as a pointer — a stale bitmask could route a packed value here.
  if constexpr (olc_art_policy<Key, Value, HeapTag>::can_eliminate_leaf) {
    if (UNODB_DETAIL_UNLIKELY(!node_critical_section.check())) return {};
  }

  detail::sync(detail::sync_before_remove_child_read);
  auto& child_lock{node_ptr_lock(*child)};
  *child_critical_section = child_lock.try_read_lock();
  if (UNODB_DETAIL_UNLIKELY(child_critical_section->must_restart())) return {};

  *child_type = child->type();

  if (*child_type != node_type::LEAF) {
    *child_in_parent = found_child;
    if (UNODB_DETAIL_UNLIKELY(!parent_critical_section.try_read_unlock()))
      return {};
    return true;
  }

  if constexpr (olc_art_policy<Key, Value, HeapTag>::can_eliminate_leaf) {
    // No LEAF nodes exist — child was an inode, handled above.
    // cppcheck-suppress missingReturn
    UNODB_DETAIL_CANNOT_HAPPEN();  // LCOV_EXCL_LINE
  } else {
    const auto* const leaf{child->ptr<olc_leaf_type<Key, Value>*>()};
    if (leaf_key_mismatch<Key, Value, HeapTag>(leaf, remaining_key, k)) {
      if (UNODB_DETAIL_UNLIKELY(!parent_critical_section.try_read_unlock()))
        return {};
      if (UNODB_DETAIL_UNLIKELY(!node_critical_section.try_read_unlock()))
        return {};
      if (UNODB_DETAIL_UNLIKELY(!child_critical_section->try_read_unlock()))
        return {};  // LCOV_EXCL_LINE

      return false;
    }

    const auto is_node_min_size{inode.is_min_size()};

    detail::sync(detail::sync_before_remove_write_guard);

    // CAS version gate: if called from try_upsert_erase, verify the
    // leaf version matches what the lambda observed.
    if (UNODB_DETAIL_UNLIKELY(captured_ver.has_value()) &&
        child_critical_section->get() != *captured_ver)
      return {};  // LCOV_EXCL_LINE

    if (UNODB_DETAIL_LIKELY(!is_node_min_size)) {
      if (UNODB_DETAIL_UNLIKELY(!parent_critical_section.try_read_unlock()))
        return {};

      const optimistic_lock::write_guard node_guard{
          std::move(node_critical_section)};
      if (UNODB_DETAIL_UNLIKELY(node_guard.must_restart())) return {};

      optimistic_lock::write_guard child_guard{
          std::move(*child_critical_section)};
      if (UNODB_DETAIL_UNLIKELY(child_guard.must_restart())) return {};

      child_guard.unlock_and_obsolete();

      inode.remove(child_i, db_instance);

      *child_in_parent = nullptr;
      return true;
    }

    UNODB_DETAIL_ASSERT(is_node_min_size);

    if constexpr (std::is_same_v<INode, olc_inode_4<Key, Value, HeapTag>>) {
      const optimistic_lock::write_guard parent_guard{
          std::move(parent_critical_section)};
      if (UNODB_DETAIL_UNLIKELY(parent_guard.must_restart())) return {};

      optimistic_lock::write_guard node_guard{std::move(node_critical_section)};
      if (UNODB_DETAIL_UNLIKELY(node_guard.must_restart())) return {};

      optimistic_lock::write_guard child_guard{
          std::move(*child_critical_section)};
      if (UNODB_DETAIL_UNLIKELY(child_guard.must_restart())) return {};

      // For variable-length keys, check leave_last_child precondition:
      // prefix merge must not overflow key_prefix_capacity.
      if constexpr (std::is_same_v<Key, key_view>) {
        const std::uint8_t child_to_leave = INode::other_child_index(child_i);
        const auto remaining = inode.get_child(child_to_leave);
        if (remaining.type() != node_type::LEAF) {
          const auto* const ri{
              remaining
                  .template ptr<detail::olc_inode_base<Key, Value> const*>()};
          if (ri->get_key_prefix().length() + inode.get_key_prefix().length() +
                  1 >
              detail::key_prefix_capacity) {
            child_guard.unlock_and_obsolete();
            inode.remove(child_i, db_instance);
            *child_in_parent = nullptr;
            return true;
          }
        } else if constexpr (detail::can_eliminate_key_in_leaf_v<Key, Value>) {
          // Keyless leaf: don't collapse — keep the chain intact.
          child_guard.unlock_and_obsolete();
          inode.remove(child_i, db_instance);
          *child_in_parent = nullptr;
          return true;
        }
      }
      optimistic_lock::write_guard remaining_guard;
      if (UNODB_DETAIL_UNLIKELY(
              (!olc_db<Key, Value, HeapTag>::try_write_lock_i4_survivor(
                  inode, child_i, remaining_guard))))
        return {};
      auto current_node{
          olc_art_policy<Key, Value, HeapTag>::make_db_inode_reclaimable_ptr(
              &inode, db_instance)};
      node_guard.unlock_and_obsolete();
      child_guard.unlock_and_obsolete();
      *node_in_parent =
          current_node->leave_last_child(child_i, remaining_guard, db_instance);

      UNODB_DETAIL_ASSERT(!node_guard.active());
      UNODB_DETAIL_ASSERT(!child_guard.active());

      *child_in_parent = nullptr;
    } else {
      auto smaller_node{
          INode::smaller_derived_type::create(db_instance, inode)};

      const optimistic_lock::write_guard parent_guard{
          std::move(parent_critical_section)};
      if (UNODB_DETAIL_UNLIKELY(parent_guard.must_restart())) return {};

      optimistic_lock::write_guard node_guard{std::move(node_critical_section)};
      if (UNODB_DETAIL_UNLIKELY(node_guard.must_restart())) return {};

      optimistic_lock::write_guard child_guard{
          std::move(*child_critical_section)};
      if (UNODB_DETAIL_UNLIKELY(child_guard.must_restart())) return {};

      smaller_node->init(db_instance, inode, node_guard, child_i, child_guard);
      *node_in_parent = detail::olc_node_ptr{smaller_node.release(),
                                             INode::smaller_derived_type::type};

      UNODB_DETAIL_ASSERT(!node_guard.active());
      UNODB_DETAIL_ASSERT(!child_guard.active());

      *child_in_parent = nullptr;
    }

#ifdef UNODB_DETAIL_WITH_STATS
    db_instance.template account_shrinking_inode<INode::type>();
#endif  // UNODB_DETAIL_WITH_STATS

    return true;
  }  // else (!can_eliminate_leaf)
}
UNODB_DETAIL_RESTORE_MSVC_WARNINGS()

}  // namespace detail

//
// olc_db implementation
//

template <typename Key, typename Value, typename HeapTag>
olc_db<Key, Value, HeapTag>::~olc_db() noexcept {
  UNODB_DETAIL_QSBR_ASSERT(
      qsbr_state::single_thread_mode(qsbr::instance().get_state()));

  delete_root_subtree();
}  // namespace >::~

template <typename Key, typename Value, typename HeapTag>
void olc_db<Key, Value, HeapTag>::delete_root_subtree() noexcept {
  UNODB_DETAIL_QSBR_ASSERT(
      qsbr_state::single_thread_mode(qsbr::instance().get_state()));

  if (root != nullptr) art_policy::delete_subtree(root, *this);

#ifdef UNODB_DETAIL_WITH_STATS
  // It is possible to reset the counter to zero instead of decrementing it for
  // each leaf, but not sure the savings will be significant.
  UNODB_DETAIL_ASSERT(
      node_counts[as_i<node_type::LEAF>].load(std::memory_order_relaxed) == 0);
#endif  // UNODB_DETAIL_WITH_STATS
}

template <typename Key, typename Value, typename HeapTag>
void olc_db<Key, Value, HeapTag>::clear() noexcept {
  UNODB_DETAIL_QSBR_ASSERT(
      qsbr_state::single_thread_mode(qsbr::instance().get_state()));

  delete_root_subtree();

  root = detail::olc_node_ptr{nullptr};

#ifdef UNODB_DETAIL_WITH_STATS
  current_memory_use.store(0, std::memory_order_relaxed);

  node_counts[as_i<node_type::I4>].store(0, std::memory_order_relaxed);
  node_counts[as_i<node_type::I16>].store(0, std::memory_order_relaxed);
  node_counts[as_i<node_type::I48>].store(0, std::memory_order_relaxed);
  node_counts[as_i<node_type::I256>].store(0, std::memory_order_relaxed);
#endif  // UNODB_DETAIL_WITH_STATS
}

template <typename Key, typename Value, typename HeapTag>
typename olc_db<Key, Value, HeapTag>::get_result
olc_db<Key, Value, HeapTag>::get_internal(art_key_type k) const noexcept {
  if constexpr (std::is_same_v<Key, key_view>) {
    if (UNODB_DETAIL_UNLIKELY(k.size() == 0)) return {};
  }
  try_get_result_type result;

  while (true) {
    result = try_get(k);
    if (result) break;
    // TODO(laurynas): upgrade to write locks to prevent starving after a
    // certain number of failures?
  }

  return *result;
}

template <typename Key, typename Value, typename HeapTag>
typename olc_db<Key, Value, HeapTag>::try_get_result_type
olc_db<Key, Value, HeapTag>::try_get(art_key_type k) const noexcept {
  auto parent_critical_section = root_pointer_lock.try_read_lock();
  if (UNODB_DETAIL_UNLIKELY(parent_critical_section.must_restart())) {
    // LCOV_EXCL_START
    spin_wait_loop_body();
    return {};
    // LCOV_EXCL_STOP
  }

  detail::olc_node_ptr node{root.load()};  // load root into [node].

  if (UNODB_DETAIL_UNLIKELY(node == nullptr)) {  // special path if empty tree.
    if (UNODB_DETAIL_UNLIKELY(!parent_critical_section.try_read_unlock())) {
      // LCOV_EXCL_START
      spin_wait_loop_body();
      return {};
      // LCOV_EXCL_STOP
    }
    // return an empty result (breaks out of caller's while(true) loop)
    return std::make_optional<get_result>(std::nullopt);
  }

  // A check() is required before acting on [node] by taking the lock.
  if (UNODB_DETAIL_UNLIKELY(!parent_critical_section.check())) {
    // LCOV_EXCL_START
    spin_wait_loop_body();
    return {};
    // LCOV_EXCL_STOP
  }

  auto remaining_key{k};

  while (true) {
    // Lock version chaining (node and parent)
    auto node_critical_section = node_ptr_lock(node).try_read_lock();
    if (UNODB_DETAIL_UNLIKELY(node_critical_section.must_restart())) return {};
    if (UNODB_DETAIL_UNLIKELY(!parent_critical_section.try_read_unlock()))
      return {};  // LCOV_EXCL_LINE

    detail::sync(detail::sync_in_get_after_parent_unlock);

    const auto node_type = node.type();

    if (node_type == node_type::LEAF) {
      if constexpr (art_policy::can_eliminate_leaf) {
        UNODB_DETAIL_CANNOT_HAPPEN();  // LCOV_EXCL_LINE
      } else {
        const auto* const leaf{node.ptr<leaf_type*>()};
        const bool key_matches = [&]() {
          if constexpr (art_policy::can_eliminate_key_in_leaf) {
            return remaining_key.size() == 0;
          } else {
            return leaf->matches(k);
          }
        }();
        if (key_matches) {
          const auto leaf_val{leaf->template get_value<Value>()};
          if (UNODB_DETAIL_UNLIKELY(!node_critical_section.try_read_unlock()))
            return {};  // LCOV_EXCL_LINE
          return std::make_optional<get_result>(leaf_val);
        }
        if (UNODB_DETAIL_UNLIKELY(!node_critical_section.try_read_unlock()))
          return {};  // LCOV_EXCL_LINE
        return std::make_optional<get_result>(std::nullopt);
      }  // else (!can_eliminate_leaf)
    }

    auto* const inode{node.ptr<inode_type*>()};
    const auto [key_prefix, key_prefix_length, shared_key_prefix_length] =
        match_key_prefix(*inode, remaining_key);

    // A key that mismatches this node's prefix, or a key_view key that ends
    // inside or at the end of it, is not stored.  The descent can also get
    // here with a stored key if an I4 collapse lengthened this node's prefix,
    // or a prefix split shortened it, after try_get released the parent.
    // Either moved this node's version.
    if (shared_key_prefix_length < key_prefix_length ||
        key_matches_prefix_to_end(remaining_key, shared_key_prefix_length)) {
      if (UNODB_DETAIL_UNLIKELY(!node_critical_section.try_read_unlock()))
        return {};
      return std::make_optional<get_result>(std::nullopt);
    }

    UNODB_DETAIL_ASSERT(shared_key_prefix_length == key_prefix_length);

    remaining_key.shift_right(key_prefix_length);

    const auto [child_i, child_in_parent]{
        inode->find_child(node_type, remaining_key[0])};

    if (child_in_parent == nullptr) {
      if (UNODB_DETAIL_UNLIKELY(!node_critical_section.try_read_unlock()))
        return {};  // LCOV_EXCL_LINE
      return std::make_optional<get_result>(std::nullopt);
    }

    if constexpr (art_policy::can_eliminate_leaf) {
      if (inode->is_value_in_slot(node_type, child_i)) {
        if (remaining_key.size() != 1) {
          if (UNODB_DETAIL_UNLIKELY(!node_critical_section.try_read_unlock()))
            return {};  // LCOV_EXCL_LINE
          return std::make_optional<get_result>(std::nullopt);
        }
        const auto leaf_val = art_policy::unpack_value(child_in_parent->load());
        if (UNODB_DETAIL_UNLIKELY(!node_critical_section.try_read_unlock()))
          return {};  // LCOV_EXCL_LINE
        return std::make_optional<get_result>(leaf_val);
      }
    }

    const auto child = child_in_parent->load();

    parent_critical_section = std::move(node_critical_section);
    node = child;
    remaining_key.shift_right(1);

    if (UNODB_DETAIL_UNLIKELY(!parent_critical_section.check())) return {};
  }
}

template <typename Key, typename Value, typename HeapTag>
bool olc_db<Key, Value, HeapTag>::insert_internal(art_key_type insert_key,
                                                  value_type v) {
  if constexpr (std::is_same_v<Key, key_view>) {
    if (UNODB_DETAIL_UNLIKELY(insert_key.size() == 0)) {
      throw std::length_error("Key must not be empty");
    }
    if (UNODB_DETAIL_UNLIKELY(
            insert_key.size() >
            std::numeric_limits<unodb::key_size_type>::max())) {
      throw std::length_error("Key length must fit in std::uint32_t");
    }
  }

  try_update_result_type result;
  olc_db_leaf_unique_ptr_type cached_leaf{
      nullptr,
      detail::basic_db_leaf_deleter<olc_db<Key, Value, HeapTag>>{*this}};

  while (true) {
    result = try_insert(insert_key, v, cached_leaf);
    if (result) break;
  }

  return *result;
}

template <typename Key, typename Value, typename HeapTag>
detail::olc_node_ptr olc_db<Key, Value, HeapTag>::build_chain(
    art_key_type k, detail::olc_node_ptr child, tree_depth_type start_depth) {
  return detail::bulk_build_chain<art_policy>(*this, k, child, start_depth);
}

template <typename Key, typename Value, typename HeapTag>
typename olc_db<Key, Value, HeapTag>::try_update_result_type
olc_db<Key, Value, HeapTag>::try_insert(
    art_key_type k, value_type v, olc_db_leaf_unique_ptr_type& cached_leaf) {
  auto parent_critical_section = root_pointer_lock.try_read_lock();
  if (UNODB_DETAIL_UNLIKELY(parent_critical_section.must_restart())) {
    // LCOV_EXCL_START
    spin_wait_loop_body();
    return {};
    // LCOV_EXCL_STOP
  }

  auto node{root.load()};

  if (UNODB_DETAIL_UNLIKELY(node == nullptr)) {
    create_leaf_if_needed(cached_leaf, k, v, *this);

    const optimistic_lock::write_guard write_unlock_on_exit{
        std::move(parent_critical_section)};
    if (UNODB_DETAIL_UNLIKELY(write_unlock_on_exit.must_restart())) {
      // Do not call spin_wait_loop_body here - creating the leaf took some time
      return {};  // LCOV_EXCL_LINE
    }

    if constexpr (art_policy::can_eliminate_leaf) {
      root = build_chain(k, art_policy::pack_value(v), tree_depth_type{0});
      if (cached_leaf) cached_leaf.reset();
    } else if constexpr (art_policy::can_eliminate_key_in_leaf) {
      UNODB_DETAIL_DISABLE_MSVC_WARNING(26815)
      const auto leaf_ptr =
          detail::olc_node_ptr{cached_leaf.release(), node_type::LEAF};
      UNODB_DETAIL_RESTORE_MSVC_WARNINGS()
      root = build_chain(k, leaf_ptr, tree_depth_type{0});
    } else {
      root = detail::olc_node_ptr{cached_leaf.release(), node_type::LEAF};
    }
    return true;
  }

  auto* node_in_parent{&root};
  tree_depth_type depth{};
  auto remaining_key{k};

  if (UNODB_DETAIL_UNLIKELY(!parent_critical_section.check())) {
    // LCOV_EXCL_START
    spin_wait_loop_body();
    return {};
    // LCOV_EXCL_STOP
  }

  while (true) {
    detail::sync(detail::sync_in_insert_before_node_lock);
    auto node_critical_section = node_ptr_lock(node).try_read_lock();
    if (UNODB_DETAIL_UNLIKELY(node_critical_section.must_restart())) return {};

    const auto node_type = node.type();

    if (node_type == node_type::LEAF) {
      if constexpr (art_policy::can_eliminate_key_in_leaf) {
        // Keyless leaf: the inode path consumed all bytes of the existing
        // key.  The ART prefix restriction guarantees no key is a prefix
        // of another, so remaining_key must be empty → duplicate.
        UNODB_DETAIL_ASSERT(remaining_key.size() == 0);
        if (UNODB_DETAIL_UNLIKELY(!parent_critical_section.try_read_unlock()))
          return {};
        if (UNODB_DETAIL_UNLIKELY(!node_critical_section.try_read_unlock()))
          return {};  // LCOV_EXCL_LINE
        if (UNODB_DETAIL_UNLIKELY(cached_leaf != nullptr)) {
          cached_leaf.reset();  // LCOV_EXCL_LINE
        }
        return false;
      } else {
        // LCOV_EXCL_START — dead for key_view: can_eliminate_key_in_leaf is
        // always true when Key == key_view, so this else branch (keyed-leaf
        // comparison, dispatch-byte collision, and leaf-vs-leaf insert) is
        // never compiled for any key_view instantiation.
        const auto* const leaf{node.template ptr<leaf_type*>()};
        const auto existing_key{leaf->get_key_view()};
        if (UNODB_DETAIL_UNLIKELY(k.cmp(existing_key) == 0)) {
          if (UNODB_DETAIL_UNLIKELY(!parent_critical_section.try_read_unlock()))
            return {};  // LCOV_EXCL_LINE
          if (UNODB_DETAIL_UNLIKELY(!node_critical_section.try_read_unlock()))
            return {};  // LCOV_EXCL_LINE

          if (UNODB_DETAIL_UNLIKELY(cached_leaf != nullptr)) {
            cached_leaf.reset();  // LCOV_EXCL_LINE
          }
          return false;  // exists
        }

        // When the keys share more than key_prefix_capacity bytes at
        // this depth, the dispatch bytes collide and we cannot create a
        // two-child inode_4 directly.  Instead, create a single-child
        // chain inode_4 and restart — the next attempt will descend
        // through the chain and repeat until the keys diverge.
        constexpr auto cap = detail::key_prefix_capacity;
        const auto remaining_existing = existing_key.subspan(depth);
        const auto shared = detail::key_prefix_snapshot::shared_len(
            detail::get_u64(remaining_existing), remaining_key.get_u64(), cap);
        if (shared >= cap && remaining_existing.size() > cap &&
            remaining_key.size() > cap &&
            remaining_existing[cap] == remaining_key[cap]) {
          const auto dispatch = remaining_existing[cap];
          auto chain{inode_4::create(*this, existing_key, remaining_key, depth,
                                     dispatch, node)};
          {
            const optimistic_lock::write_guard parent_guard{
                std::move(parent_critical_section)};
            if (UNODB_DETAIL_UNLIKELY(parent_guard.must_restart()))
              return {};  // LCOV_EXCL_LINE

            const optimistic_lock::write_guard node_guard{
                std::move(node_critical_section)};
            if (UNODB_DETAIL_UNLIKELY(node_guard.must_restart()))
              return {};  // LCOV_EXCL_LINE

            *node_in_parent =
                detail::olc_node_ptr{chain.release(), node_type::I4};
          }
#ifdef UNODB_DETAIL_WITH_STATS
          account_growing_inode<node_type::I4>();
#endif                // UNODB_DETAIL_WITH_STATS
          return {};  // restart to descend through the new chain node
        }

        create_leaf_if_needed(cached_leaf, k, v, *this);
        auto new_node{
            inode_4::create(*this, existing_key, remaining_key, depth)};

        {
          const optimistic_lock::write_guard parent_guard{
              std::move(parent_critical_section)};
          if (UNODB_DETAIL_UNLIKELY(parent_guard.must_restart())) return {};

          const optimistic_lock::write_guard node_guard{
              std::move(node_critical_section)};
          if (UNODB_DETAIL_UNLIKELY(node_guard.must_restart())) return {};

          new_node->init(existing_key, remaining_key, depth, leaf,
                         std::move(cached_leaf));
          *node_in_parent =
              detail::olc_node_ptr{new_node.release(), node_type::I4};

          // full_key_in_inode_path == can_eliminate_key_in_leaf, so
          // inside !can_eliminate_key_in_leaf the chain path is dead.
          static_assert(!art_policy::full_key_in_inode_path);
        }
#ifdef UNODB_DETAIL_WITH_STATS
        account_growing_inode<node_type::I4>();
#endif  // UNODB_DETAIL_WITH_STATS
        return true;
      }  // else (keyed leaf)
    }

    UNODB_DETAIL_ASSERT(node_type != node_type::LEAF);

    auto* const inode{node.template ptr<inode_type*>()};
    detail::sync(detail::sync_before_prefix_load);
    const auto [key_prefix, key_prefix_length, shared_prefix_length] =
        match_key_prefix(*inode, remaining_key);
    if (UNODB_DETAIL_UNLIKELY(must_restart_on_key_ending_in_prefix(
            remaining_key, shared_prefix_length, parent_critical_section,
            node_critical_section)))
      return {};

    if (shared_prefix_length < key_prefix_length) {
      if constexpr (art_policy::full_key_in_inode_path ||
                    art_policy::has_heap) {
        const auto chain_start =
            static_cast<tree_depth_type>(depth + shared_prefix_length + 1);
        if (chain_start < k.size()) {
          // OOM safety: build chain BEFORE acquiring write guards.
          detail::olc_node_ptr chain_top{};
          if constexpr (art_policy::can_eliminate_leaf) {
            chain_top = build_chain(k, art_policy::pack_value(v), chain_start);
          } else {
            create_leaf_if_needed(cached_leaf, k, v, *this);
            UNODB_DETAIL_DISABLE_MSVC_WARNING(26815)
            const auto leaf_ptr =
                detail::olc_node_ptr{cached_leaf.release(), node_type::LEAF};
            UNODB_DETAIL_RESTORE_MSVC_WARNINGS()
            chain_top = build_chain(k, leaf_ptr, chain_start);
          }
          typename art_policy::subtree_guard chain_guard{chain_top, *this};
          auto new_node{inode_4::create(*this, node, shared_prefix_length)};
          chain_guard.release();

          {
            const optimistic_lock::write_guard parent_guard{
                std::move(parent_critical_section)};
            if (UNODB_DETAIL_UNLIKELY(parent_guard.must_restart())) {
              art_policy::delete_subtree(chain_top, *this);
              return {};  // LCOV_EXCL_LINE
            }

            const optimistic_lock::write_guard node_guard{
                std::move(node_critical_section)};
            if (UNODB_DETAIL_UNLIKELY(node_guard.must_restart())) {
              art_policy::delete_subtree(chain_top, *this);
              return {};  // LCOV_EXCL_LINE
            }

            new_node->init(node, shared_prefix_length, depth, chain_top,
                           remaining_key[shared_prefix_length]);
            *node_in_parent =
                detail::olc_node_ptr{new_node.release(), node_type::I4};

            if constexpr (art_policy::can_eliminate_leaf) {
              auto* const new_i4 =
                  node_in_parent->load().template ptr<inode_type*>();
              auto [ci_new, slot_new] = new_i4->find_child(
                  node_type::I4, remaining_key[shared_prefix_length]);
              new_i4->clear_value_bit(node_type::I4, ci_new);
            }
          }

#ifdef UNODB_DETAIL_WITH_STATS
          account_growing_inode<node_type::I4>();
          key_prefix_splits.fetch_add(1, std::memory_order_relaxed);
#endif  // UNODB_DETAIL_WITH_STATS

          return true;
        }
      }
      create_leaf_if_needed(cached_leaf, k, v, *this);
      auto new_node{inode_4::create(*this, node, shared_prefix_length)};

      {
        const optimistic_lock::write_guard parent_guard{
            std::move(parent_critical_section)};
        if (UNODB_DETAIL_UNLIKELY(parent_guard.must_restart())) return {};

        const optimistic_lock::write_guard node_guard{
            std::move(node_critical_section)};
        if (UNODB_DETAIL_UNLIKELY(node_guard.must_restart())) return {};

        if constexpr (art_policy::can_eliminate_leaf) {
          new_node->init(node, shared_prefix_length, depth,
                         art_policy::pack_value(v),
                         remaining_key[shared_prefix_length]);
        } else {
          new_node->init(node, shared_prefix_length, depth,
                         std::move(cached_leaf),
                         remaining_key[shared_prefix_length]);
        }
        *node_in_parent =
            detail::olc_node_ptr{new_node.release(), node_type::I4};
      }

#ifdef UNODB_DETAIL_WITH_STATS
      account_growing_inode<node_type::I4>();
      key_prefix_splits.fetch_add(1, std::memory_order_relaxed);
#endif  // UNODB_DETAIL_WITH_STATS

      return true;
    }

    UNODB_DETAIL_ASSERT(shared_prefix_length == key_prefix_length);

    depth += key_prefix_length;
    remaining_key.shift_right(key_prefix_length);

    const auto add_result{inode->template add_or_choose_subtree<
        std::optional<in_critical_section<detail::olc_node_ptr>*>>(
        node_type, remaining_key[0], k, v, *this, depth, node_critical_section,
        node_in_parent, parent_critical_section, cached_leaf)};

    if (UNODB_DETAIL_UNLIKELY(!add_result)) return {};

    auto* const child_in_parent = *add_result;
    if (child_in_parent == nullptr) return true;

    if constexpr (art_policy::can_eliminate_leaf) {
      const auto [ci_chk, _] = inode->find_child(node_type, remaining_key[0]);
      if (inode->is_value_in_slot(node_type, ci_chk)) {
        // Validate version — inode may have been restructured since
        // add_or_choose_subtree returned.
        if (UNODB_DETAIL_UNLIKELY(!node_critical_section.check())) return {};
        detail::sync(detail::sync_after_insert_dup_found);
        // Packed value in slot — key already exists (duplicate).
        if (UNODB_DETAIL_UNLIKELY(!parent_critical_section.try_read_unlock()))
          return {};
        // Keys are prefix-free, so once both checks have passed, one key byte
        // is left: an I4 collapse or a prefix split that left the descent at
        // this inode's old depth fails one of them.  Otherwise the key
        // extends the stored one, a caller error.
        UNODB_DETAIL_ASSERT(remaining_key.size() == 1);
        if (UNODB_DETAIL_UNLIKELY(!node_critical_section.try_read_unlock()))
          return {};  // LCOV_EXCL_LINE
        if (UNODB_DETAIL_UNLIKELY(cached_leaf != nullptr)) cached_leaf.reset();
        return false;
      }
    }

    if (UNODB_DETAIL_UNLIKELY(!parent_critical_section.try_read_unlock()))
      return {};

    const auto child = child_in_parent->load();

    parent_critical_section = std::move(node_critical_section);
    node = child;
    node_in_parent = child_in_parent;
    ++depth;
    remaining_key.shift_right(1);

    if (UNODB_DETAIL_UNLIKELY(!parent_critical_section.check())) return {};
  }
}

template <typename Key, typename Value, typename HeapTag>
template <typename FN>
bool olc_db<Key, Value, HeapTag>::upsert(Key k, value_type v, FN fn) {
  static_assert(std::is_invocable_r_v<upsert_action, FN, value_type&>,
                "upsert lambda must be callable as upsert_action(value_type&)");

  const art_key_type art_k{k};

  if constexpr (std::is_same_v<Key, key_view>) {
    if (UNODB_DETAIL_UNLIKELY(art_k.size() == 0)) {
      throw std::length_error("Key must not be empty");
    }
    if (UNODB_DETAIL_UNLIKELY(
            art_k.size() > std::numeric_limits<unodb::key_size_type>::max())) {
      throw std::length_error("Key length must fit in std::uint32_t");
    }
  }

  olc_db_leaf_unique_ptr_type cached_leaf{
      nullptr,
      detail::basic_db_leaf_deleter<olc_db<Key, Value, HeapTag>>{*this}};

  // Unbounded spin — standard OLC practice (Leis et al.
  // 2016). Liveness via OS scheduler + O(1) critical sections.
  while (true) {
    auto result = try_upsert(art_k, v, fn, cached_leaf);
    if (result.has_value()) return *result;
    spin_wait_loop_body();
  }
}

template <typename Key, typename Value, typename HeapTag>
template <typename FN>
typename olc_db<Key, Value, HeapTag>::try_update_result_type
olc_db<Key, Value, HeapTag>::try_upsert(
    art_key_type k, value_type v, FN fn,
    olc_db_leaf_unique_ptr_type& cached_leaf) {
  auto parent_critical_section = root_pointer_lock.try_read_lock();
  if (UNODB_DETAIL_UNLIKELY(parent_critical_section.must_restart())) {
    // LCOV_EXCL_START
    spin_wait_loop_body();
    return {};
    // LCOV_EXCL_STOP
  }

  auto node{root.load()};

  if (UNODB_DETAIL_UNLIKELY(node == nullptr)) {
    // Key absent — take insert path (empty tree).
    create_leaf_if_needed(cached_leaf, k, v, *this);

    const optimistic_lock::write_guard write_unlock_on_exit{
        std::move(parent_critical_section)};
    if (UNODB_DETAIL_UNLIKELY(write_unlock_on_exit.must_restart())) {
      return {};  // LCOV_EXCL_LINE
    }

    if constexpr (art_policy::can_eliminate_leaf) {
      root = build_chain(k, art_policy::pack_value(v), tree_depth_type{0});
      if (cached_leaf) cached_leaf.reset();
    } else if constexpr (art_policy::can_eliminate_key_in_leaf) {
      UNODB_DETAIL_DISABLE_MSVC_WARNING(26815)
      const auto leaf_ptr =
          detail::olc_node_ptr{cached_leaf.release(), node_type::LEAF};
      UNODB_DETAIL_RESTORE_MSVC_WARNINGS()
      root = build_chain(k, leaf_ptr, tree_depth_type{0});
    } else {
      root = detail::olc_node_ptr{cached_leaf.release(), node_type::LEAF};
    }
    return true;
  }

  auto* node_in_parent{&root};
  tree_depth_type depth{};
  auto remaining_key{k};

  if (UNODB_DETAIL_UNLIKELY(!parent_critical_section.check())) {
    // LCOV_EXCL_START
    spin_wait_loop_body();
    return {};
    // LCOV_EXCL_STOP
  }

  while (true) {
    detail::sync(detail::sync_in_upsert_before_node_lock);
    auto node_critical_section = node_ptr_lock(node).try_read_lock();
    if (UNODB_DETAIL_UNLIKELY(node_critical_section.must_restart())) return {};

    const auto node_type = node.type();

    if (node_type == node_type::LEAF) {
      if constexpr (art_policy::can_eliminate_leaf) {
        UNODB_DETAIL_CANNOT_HAPPEN();  // LCOV_EXCL_LINE
      } else if constexpr (art_policy::can_eliminate_key_in_leaf) {
        // Keyless leaf: duplicate found.
        UNODB_DETAIL_ASSERT(remaining_key.size() == 0);
        UNODB_DETAIL_DISABLE_MSVC_WARNING(26462)
        auto* const leaf{node.template ptr<leaf_type*>()};
        UNODB_DETAIL_RESTORE_MSVC_WARNINGS()
        auto local = leaf->template get_value<value_type>();
        detail::sync(detail::sync_after_upsert_dup_found);
        if (!parent_critical_section.check()) return {};
        if (!node_critical_section.check()) return {};
        const auto action = fn(local);
        UNODB_DETAIL_DISABLE_MSVC_WARNING(6326)
        switch (action) {
          case upsert_action::keep:
            if (UNODB_DETAIL_UNLIKELY(
                    !parent_critical_section.try_read_unlock()))
              return {};
            if (UNODB_DETAIL_UNLIKELY(!node_critical_section.try_read_unlock()))
              return {};  // LCOV_EXCL_LINE
            if (UNODB_DETAIL_UNLIKELY(cached_leaf != nullptr))
              cached_leaf.reset();
            return false;
          case upsert_action::update: {
            if constexpr (std::is_same_v<value_type, value_view>) {
              // Replace leaf: allocate new leaf with the proposed value,
              // swap the pointer in the parent under write lock, and
              // defer-reclaim the old leaf.
              create_leaf_if_needed(cached_leaf, k, v, *this);
              optimistic_lock::write_guard parent_guard{
                  std::move(parent_critical_section)};
              if (UNODB_DETAIL_UNLIKELY(parent_guard.must_restart())) {
                // LCOV_EXCL_START
                spin_wait_loop_body();
                return {};
                // LCOV_EXCL_STOP
              }
              if (UNODB_DETAIL_UNLIKELY(
                      !node_critical_section.try_read_unlock())) {
                // LCOV_EXCL_START
                spin_wait_loop_body();
                return {};
                // LCOV_EXCL_STOP
              }
              const auto r{art_policy::reclaim_leaf_on_scope_exit(leaf, *this)};
              *node_in_parent =
                  detail::olc_node_ptr{cached_leaf.release(), node_type::LEAF};
              return false;
            } else {
              optimistic_lock::write_guard node_guard{
                  std::move(node_critical_section)};
              if (UNODB_DETAIL_UNLIKELY(node_guard.must_restart())) {
                spin_wait_loop_body();
                return {};
              }
              std::ignore = parent_critical_section.try_read_unlock();
              leaf->template set_value<value_type>(local);
              if (UNODB_DETAIL_UNLIKELY(cached_leaf != nullptr))
                cached_leaf.reset();
              return false;
            }
          }
          case upsert_action::erase: {
            const auto captured_ver = node_critical_section.get();
            if (UNODB_DETAIL_UNLIKELY(
                    !parent_critical_section.try_read_unlock()))
              return {};  // LCOV_EXCL_LINE
            if (UNODB_DETAIL_UNLIKELY(!node_critical_section.try_read_unlock()))
              return {};  // LCOV_EXCL_LINE
            if (UNODB_DETAIL_UNLIKELY(cached_leaf != nullptr))
              cached_leaf.reset();
            return try_upsert_erase(k, captured_ver);
          }
        }
        UNODB_DETAIL_RESTORE_MSVC_WARNINGS()
        UNODB_DETAIL_CANNOT_HAPPEN();  // LCOV_EXCL_LINE
      } else {
        const auto* const leaf{node.template ptr<leaf_type*>()};
        const auto existing_key{leaf->get_key_view()};
        if (k.cmp(existing_key) == 0) {
          // Duplicate found — keyed leaf.
          auto local = leaf->template get_value<value_type>();
          detail::sync(detail::sync_after_upsert_dup_found);
          if (!parent_critical_section.check()) return {};
          if (!node_critical_section.check()) return {};
          const auto action = fn(local);
          UNODB_DETAIL_DISABLE_MSVC_WARNING(6326)
          switch (action) {
            case upsert_action::keep:
              if (UNODB_DETAIL_UNLIKELY(
                      !parent_critical_section.try_read_unlock()))
                return {};
              if (UNODB_DETAIL_UNLIKELY(
                      !node_critical_section.try_read_unlock()))
                return {};  // LCOV_EXCL_LINE
              if (UNODB_DETAIL_UNLIKELY(cached_leaf != nullptr))
                cached_leaf.reset();
              return false;
            case upsert_action::update: {
              if constexpr (std::is_same_v<value_type, value_view>) {
                // Replace leaf with one containing the proposed value.
                create_leaf_if_needed(cached_leaf, k, v, *this);
                optimistic_lock::write_guard parent_guard{
                    std::move(parent_critical_section)};
                if (UNODB_DETAIL_UNLIKELY(parent_guard.must_restart())) {
                  // LCOV_EXCL_START
                  spin_wait_loop_body();
                  return {};
                  // LCOV_EXCL_STOP
                }
                if (UNODB_DETAIL_UNLIKELY(
                        !node_critical_section.try_read_unlock())) {
                  // LCOV_EXCL_START
                  spin_wait_loop_body();
                  return {};
                  // LCOV_EXCL_STOP
                }
                UNODB_DETAIL_DISABLE_MSVC_WARNING(26492)
                const auto r{art_policy::reclaim_leaf_on_scope_exit(
                    // const_cast safe: we hold parent write lock, leaf is
                    // being replaced and will be deferred-reclaimed.
                    const_cast<leaf_type*>(leaf), *this)};
                UNODB_DETAIL_RESTORE_MSVC_WARNINGS()
                *node_in_parent = detail::olc_node_ptr{cached_leaf.release(),
                                                       node_type::LEAF};
                return false;
              } else {
                optimistic_lock::write_guard node_guard{
                    std::move(node_critical_section)};
                if (UNODB_DETAIL_UNLIKELY(node_guard.must_restart())) {
                  spin_wait_loop_body();
                  return {};
                }
                std::ignore = parent_critical_section.try_read_unlock();
                // const_cast safe: we hold the write lock.
                const_cast<leaf_type*>(leaf)->template set_value<value_type>(
                    local);
                if (UNODB_DETAIL_UNLIKELY(cached_leaf != nullptr))
                  cached_leaf.reset();
                return false;
              }
            }
            case upsert_action::erase: {
              const auto captured_ver = node_critical_section.get();
              if (UNODB_DETAIL_UNLIKELY(
                      !parent_critical_section.try_read_unlock()))
                return {};  // LCOV_EXCL_LINE
              if (UNODB_DETAIL_UNLIKELY(
                      !node_critical_section.try_read_unlock()))
                return {};  // LCOV_EXCL_LINE
              if (UNODB_DETAIL_UNLIKELY(cached_leaf != nullptr))
                cached_leaf.reset();
              return try_upsert_erase(k, captured_ver);
            }
          }
          UNODB_DETAIL_RESTORE_MSVC_WARNINGS()
          UNODB_DETAIL_CANNOT_HAPPEN();  // LCOV_EXCL_LINE
        }

        // Key mismatch — take insert path (leaf-vs-leaf split).
        constexpr auto cap = detail::key_prefix_capacity;
        const auto remaining_existing = existing_key.subspan(depth);
        const auto shared = detail::key_prefix_snapshot::shared_len(
            detail::get_u64(remaining_existing), remaining_key.get_u64(), cap);
        if (shared >= cap && remaining_existing.size() > cap &&
            remaining_key.size() > cap &&
            remaining_existing[cap] == remaining_key[cap]) {
          // LCOV_EXCL_START — keyed-leaf chain-build requires keys > 8 bytes.
          // The only keyed-leaf OLC type (u64_olc_db) has exactly 8-byte keys,
          // so remaining[cap] is the last byte and two different keys always
          // have different dispatch bytes, making this condition unreachable.
          const auto dispatch = remaining_existing[cap];
          auto chain{inode_4::create(*this, existing_key, remaining_key, depth,
                                     dispatch, node)};
          {
            const optimistic_lock::write_guard parent_guard{
                std::move(parent_critical_section)};
            if (UNODB_DETAIL_UNLIKELY(parent_guard.must_restart())) return {};

            const optimistic_lock::write_guard node_guard{
                std::move(node_critical_section)};
            if (UNODB_DETAIL_UNLIKELY(node_guard.must_restart())) return {};

            *node_in_parent =
                detail::olc_node_ptr{chain.release(), node_type::I4};
          }
#ifdef UNODB_DETAIL_WITH_STATS
          account_growing_inode<node_type::I4>();
#endif
          return {};  // restart to descend through the new chain node
          // LCOV_EXCL_STOP
        }

        create_leaf_if_needed(cached_leaf, k, v, *this);
        auto new_node{
            inode_4::create(*this, existing_key, remaining_key, depth)};

        {
          const optimistic_lock::write_guard parent_guard{
              std::move(parent_critical_section)};
          if (UNODB_DETAIL_UNLIKELY(parent_guard.must_restart())) return {};

          const optimistic_lock::write_guard node_guard{
              std::move(node_critical_section)};
          if (UNODB_DETAIL_UNLIKELY(node_guard.must_restart())) return {};

          new_node->init(existing_key, remaining_key, depth, leaf,
                         std::move(cached_leaf));
          *node_in_parent =
              detail::olc_node_ptr{new_node.release(), node_type::I4};

          static_assert(!art_policy::full_key_in_inode_path);
        }
#ifdef UNODB_DETAIL_WITH_STATS
        account_growing_inode<node_type::I4>();
#endif
        return true;
      }  // else (keyed leaf)
    }

    UNODB_DETAIL_ASSERT(node_type != node_type::LEAF);

    auto* const inode{node.template ptr<inode_type*>()};
    detail::sync(detail::sync_before_prefix_load);
    const auto [key_prefix, key_prefix_length, shared_prefix_length] =
        match_key_prefix(*inode, remaining_key);
    if (UNODB_DETAIL_UNLIKELY(must_restart_on_key_ending_in_prefix(
            remaining_key, shared_prefix_length, parent_critical_section,
            node_critical_section)))
      return {};

    if (shared_prefix_length < key_prefix_length) {
      // Key absent — prefix mismatch means we need to split.
      if constexpr (art_policy::full_key_in_inode_path ||
                    art_policy::has_heap) {
        const auto chain_start =
            static_cast<tree_depth_type>(depth + shared_prefix_length + 1);
        if (chain_start < k.size()) {
          detail::olc_node_ptr chain_top{};
          if constexpr (art_policy::can_eliminate_leaf) {
            chain_top = build_chain(k, art_policy::pack_value(v), chain_start);
          } else {
            create_leaf_if_needed(cached_leaf, k, v, *this);
            UNODB_DETAIL_DISABLE_MSVC_WARNING(26815)
            const auto leaf_ptr =
                detail::olc_node_ptr{cached_leaf.release(), node_type::LEAF};
            UNODB_DETAIL_RESTORE_MSVC_WARNINGS()
            chain_top = build_chain(k, leaf_ptr, chain_start);
          }
          typename art_policy::subtree_guard chain_guard{chain_top, *this};
          auto new_node{inode_4::create(*this, node, shared_prefix_length)};
          chain_guard.release();

          {
            const optimistic_lock::write_guard parent_guard{
                std::move(parent_critical_section)};
            if (UNODB_DETAIL_UNLIKELY(parent_guard.must_restart())) {
              art_policy::delete_subtree(chain_top, *this);
              return {};  // LCOV_EXCL_LINE
            }

            const optimistic_lock::write_guard node_guard{
                std::move(node_critical_section)};
            if (UNODB_DETAIL_UNLIKELY(node_guard.must_restart())) {
              art_policy::delete_subtree(chain_top, *this);
              return {};  // LCOV_EXCL_LINE
            }

            new_node->init(node, shared_prefix_length, depth, chain_top,
                           remaining_key[shared_prefix_length]);
            *node_in_parent =
                detail::olc_node_ptr{new_node.release(), node_type::I4};

            if constexpr (art_policy::can_eliminate_leaf) {
              auto* const new_i4 =
                  node_in_parent->load().template ptr<inode_type*>();
              auto [ci_new, slot_new] = new_i4->find_child(
                  node_type::I4, remaining_key[shared_prefix_length]);
              new_i4->clear_value_bit(node_type::I4, ci_new);
            }
          }

#ifdef UNODB_DETAIL_WITH_STATS
          account_growing_inode<node_type::I4>();
          key_prefix_splits.fetch_add(1, std::memory_order_relaxed);
#endif
          return true;
        }
      }
      // No chain needed.
      create_leaf_if_needed(cached_leaf, k, v, *this);
      auto new_node{inode_4::create(*this, node, shared_prefix_length)};

      {
        const optimistic_lock::write_guard parent_guard{
            std::move(parent_critical_section)};
        if (UNODB_DETAIL_UNLIKELY(parent_guard.must_restart())) return {};

        const optimistic_lock::write_guard node_guard{
            std::move(node_critical_section)};
        if (UNODB_DETAIL_UNLIKELY(node_guard.must_restart())) return {};

        if constexpr (art_policy::can_eliminate_leaf) {
          new_node->init(node, shared_prefix_length, depth,
                         art_policy::pack_value(v),
                         remaining_key[shared_prefix_length]);
        } else {
          new_node->init(node, shared_prefix_length, depth,
                         std::move(cached_leaf),
                         remaining_key[shared_prefix_length]);
        }
        *node_in_parent =
            detail::olc_node_ptr{new_node.release(), node_type::I4};
      }

#ifdef UNODB_DETAIL_WITH_STATS
      account_growing_inode<node_type::I4>();
      key_prefix_splits.fetch_add(1, std::memory_order_relaxed);
#endif
      return true;
    }

    UNODB_DETAIL_ASSERT(shared_prefix_length == key_prefix_length);

    depth += key_prefix_length;
    remaining_key.shift_right(key_prefix_length);

    const auto add_result{inode->template add_or_choose_subtree<
        std::optional<in_critical_section<detail::olc_node_ptr>*>>(
        node_type, remaining_key[0], k, v, *this, depth, node_critical_section,
        node_in_parent, parent_critical_section, cached_leaf)};

    if (UNODB_DETAIL_UNLIKELY(!add_result)) return {};

    auto* const child_in_parent = *add_result;
    if (child_in_parent == nullptr) return true;

    if constexpr (art_policy::can_eliminate_leaf) {
      const auto [ci_chk, _] = inode->find_child(node_type, remaining_key[0]);
      if (inode->is_value_in_slot(node_type, ci_chk)) {
        // Validate version — inode may have been restructured since
        // add_or_choose_subtree returned.
        if (UNODB_DETAIL_UNLIKELY(!node_critical_section.check())) return {};
        // VIS duplicate — unpack, call lambda, handle action.
        auto local = art_policy::unpack_value(child_in_parent->load());
        detail::sync(detail::sync_after_upsert_dup_found);
        if (!node_critical_section.check()) return {};
        // The descent checked the parent before read-locking this node.  An
        // I4 collapse that merged the parent into this node, or a prefix
        // split that moved this node below a new I4, rewrites its prefix in
        // place without obsoleting it, so one in between shows only on the
        // parent's version, and match_key_prefix() may have matched at the
        // old depth.  Validate the parent before fn sees what may be another
        // key's value, as the leaf duplicate arms do.
        if (UNODB_DETAIL_UNLIKELY(!parent_critical_section.check())) return {};
        // Once both checks have passed, a key with more than one byte left
        // extends the stored one: a caller error.
        UNODB_DETAIL_ASSERT(remaining_key.size() == 1);
        const auto action = fn(local);
        UNODB_DETAIL_DISABLE_MSVC_WARNING(6326)
        switch (action) {
          case upsert_action::keep:
            if (UNODB_DETAIL_UNLIKELY(
                    !parent_critical_section.try_read_unlock()))
              return {};  // LCOV_EXCL_LINE
            if (UNODB_DETAIL_UNLIKELY(!node_critical_section.try_read_unlock()))
              return {};  // LCOV_EXCL_LINE
            if (UNODB_DETAIL_UNLIKELY(cached_leaf != nullptr))
              cached_leaf.reset();  // LCOV_EXCL_LINE
            return false;
          case upsert_action::update: {
            if constexpr (std::is_same_v<value_type, value_view>) {
              UNODB_DETAIL_CANNOT_HAPPEN();  // LCOV_EXCL_LINE
            } else {
              // Upgrade the inode RCS (which protects the slot).
              optimistic_lock::write_guard node_guard{
                  std::move(node_critical_section)};
              if (UNODB_DETAIL_UNLIKELY(node_guard.must_restart())) {
                spin_wait_loop_body();
                return {};
              }
              std::ignore = parent_critical_section.try_read_unlock();
              *child_in_parent = art_policy::pack_value(local);
              if (UNODB_DETAIL_UNLIKELY(cached_leaf != nullptr))
                cached_leaf.reset();  // LCOV_EXCL_LINE
              return false;
            }
          }
          case upsert_action::erase: {
            // Capture the inode version (protects the slot).
            const auto captured_ver = node_critical_section.get();
            if (UNODB_DETAIL_UNLIKELY(
                    !parent_critical_section.try_read_unlock()))
              return {};  // LCOV_EXCL_LINE
            if (UNODB_DETAIL_UNLIKELY(!node_critical_section.try_read_unlock()))
              return {};  // LCOV_EXCL_LINE
            if (UNODB_DETAIL_UNLIKELY(cached_leaf != nullptr))
              cached_leaf.reset();  // LCOV_EXCL_LINE
            return try_upsert_erase(k, captured_ver);
          }
        }
        UNODB_DETAIL_RESTORE_MSVC_WARNINGS()
        UNODB_DETAIL_CANNOT_HAPPEN();  // LCOV_EXCL_LINE
      }
    }

    if (UNODB_DETAIL_UNLIKELY(!parent_critical_section.try_read_unlock()))
      return {};  // LCOV_EXCL_LINE

    const auto child = child_in_parent->load();

    parent_critical_section = std::move(node_critical_section);
    node = child;
    node_in_parent = child_in_parent;
    ++depth;
    remaining_key.shift_right(1);

    if (UNODB_DETAIL_UNLIKELY(!parent_critical_section.check())) return {};
  }
}

template <typename Key, typename Value, typename HeapTag>
typename olc_db<Key, Value, HeapTag>::try_update_result_type
olc_db<Key, Value, HeapTag>::try_upsert_erase(art_key_type k,
                                              version_tag_type captured_ver) {
  // Version-validated erase.  Traverses top-down to find the target node,
  // validates that its version matches captured_ver (ensuring the value
  // the lambda observed hasn't been modified), then performs the removal.
  //
  // For fixed-width keys, the removal is done inline (same as
  // try_remove_fixed_width_key).  For key_view, we delegate to try_remove
  // after version validation (chain-cut logic is too complex to duplicate).
  auto parent_critical_section = root_pointer_lock.try_read_lock();
  if (UNODB_DETAIL_UNLIKELY(parent_critical_section.must_restart())) {
    // LCOV_EXCL_START
    spin_wait_loop_body();
    return {};
    // LCOV_EXCL_STOP
  }

  auto node{root.load()};

  if (UNODB_DETAIL_UNLIKELY(!parent_critical_section.check())) {
    // LCOV_EXCL_START
    spin_wait_loop_body();
    return {};
    // LCOV_EXCL_STOP
  }

  // Key absent at root level → restart (outer loop will take insert path).
  if (UNODB_DETAIL_UNLIKELY(node == nullptr)) return {};

  auto node_critical_section = node_ptr_lock(node).try_read_lock();
  if (UNODB_DETAIL_UNLIKELY(node_critical_section.must_restart())) {
    // LCOV_EXCL_START
    spin_wait_loop_body();
    return {};
    // LCOV_EXCL_STOP
  }

  auto node_type = node.type();

  if constexpr (!art_policy::can_eliminate_leaf) {
    if (node_type == node_type::LEAF) {
      UNODB_DETAIL_DISABLE_MSVC_WARNING(26462)
      auto* const leaf{node.template ptr<leaf_type*>()};
      UNODB_DETAIL_RESTORE_MSVC_WARNINGS()
      if (leaf->matches(k)) {
        // Version check: the leaf's lock version must match captured_ver.
        if (node_critical_section.get() != captured_ver) return {};

        if constexpr (std::is_same_v<Key, key_view>) {
          // For key_view, delegate to try_remove after version validation.
          if (UNODB_DETAIL_UNLIKELY(!parent_critical_section.try_read_unlock()))
            return {};  // LCOV_EXCL_LINE
          if (UNODB_DETAIL_UNLIKELY(!node_critical_section.try_read_unlock()))
            return {};  // LCOV_EXCL_LINE
          // LCOV_EXCL_START — key_view with full_key_in_inode_path never
          // has a root leaf (root is always an inode chain).
          const auto result = try_remove_key_view(k, captured_ver);
          if (!result.has_value()) return {};
          return false;
          // LCOV_EXCL_STOP
        } else {
          const optimistic_lock::write_guard parent_guard{
              std::move(parent_critical_section)};
          if (UNODB_DETAIL_UNLIKELY(parent_guard.must_restart())) return {};

          optimistic_lock::write_guard node_guard{
              std::move(node_critical_section)};
          if (UNODB_DETAIL_UNLIKELY(node_guard.must_restart())) return {};

          node_guard.unlock_and_obsolete();

          const auto r{art_policy::reclaim_leaf_on_scope_exit(leaf, *this)};
          root = detail::olc_node_ptr{nullptr};
          return false;
        }
      }

      // Key absent → restart.
      return {};  // LCOV_EXCL_LINE
    }
  }

  if constexpr (std::is_same_v<Key, key_view>) {
    // For key_view types: traverse to find the target, validate version,
    // then delegate to try_remove for the actual removal (which handles
    // chain cuts correctly).
    auto remaining_key{k};

    while (true) {
      UNODB_DETAIL_ASSERT(node_type != node_type::LEAF);

      auto* const inode{node.template ptr<inode_type*>()};
      detail::sync(detail::sync_in_upsert_erase_before_prefix_load);
      const auto [key_prefix, key_prefix_length, shared_prefix_length] =
          match_key_prefix(*inode, remaining_key);

      // A mismatch, or a key that ends inside or at the end of this node's
      // prefix, means that the key has gone since the lambda saw it, or that
      // an I4 collapse or a prefix split rewrote this node's prefix in place
      // after the descent checked its parent.  Restart.
      if (shared_prefix_length < key_prefix_length ||
          key_matches_prefix_to_end(remaining_key, shared_prefix_length))
        return {};

      UNODB_DETAIL_ASSERT(shared_prefix_length == key_prefix_length);
      remaining_key.shift_right(key_prefix_length);

      if constexpr (art_policy::can_eliminate_leaf) {
        const auto [ci_chk, child_ptr] =
            inode->find_child(node_type, remaining_key[0]);
        if (child_ptr == nullptr) return {};  // Key absent → restart.
        if (inode->is_value_in_slot(node_type, ci_chk)) {
          // VIS target — version check on the containing inode.
          if (node_critical_section.get() != captured_ver) return {};
          // Version matches — release locks and delegate to try_remove.
          if (UNODB_DETAIL_UNLIKELY(!parent_critical_section.try_read_unlock()))
            return {};  // LCOV_EXCL_LINE
          if (UNODB_DETAIL_UNLIKELY(!node_critical_section.try_read_unlock()))
            return {};  // LCOV_EXCL_LINE
          const auto result = try_remove_key_view(k, captured_ver);
          if (!result.has_value()) return {};
          return false;
        }
      } else {
        const auto [ci_chk, child_ptr] =
            inode->find_child(node_type, remaining_key[0]);
        if (child_ptr == nullptr) return {};  // Key absent → restart.
      }

      if (UNODB_DETAIL_UNLIKELY(!parent_critical_section.try_read_unlock()))
        return {};  // LCOV_EXCL_LINE

      const auto [ci, child_in_parent] =
          inode->find_child(node_type, remaining_key[0]);
      if (child_in_parent == nullptr) return {};

      const auto child = child_in_parent->load();

      parent_critical_section = std::move(node_critical_section);
      node = child;
      // Validate the parent version BEFORE dereferencing child.  A concurrent
      // writer may have modified the parent (removing/replacing the child)
      // between our find_child/load and now.  If the parent changed, child
      // may be null, freed, or point to a different node.
      if (UNODB_DETAIL_UNLIKELY(!parent_critical_section.check())) return {};
      if (UNODB_DETAIL_UNLIKELY(node == nullptr)) return {};
      node_critical_section = node_ptr_lock(node).try_read_lock();
      if (UNODB_DETAIL_UNLIKELY(node_critical_section.must_restart()))
        return {};  // LCOV_EXCL_LINE
      node_type = node.type();

      remaining_key.shift_right(1);

      if (node_type == node_type::LEAF) {
        // Found the target leaf — validate version.
        if (node_critical_section.get() != captured_ver) return {};
        // Version matches — release locks and delegate to try_remove.
        if (UNODB_DETAIL_UNLIKELY(!parent_critical_section.try_read_unlock()))
          return {};  // LCOV_EXCL_LINE
        if (UNODB_DETAIL_UNLIKELY(!node_critical_section.try_read_unlock()))
          return {};  // LCOV_EXCL_LINE
        const auto result = try_remove_key_view(k, captured_ver);
        if (!result.has_value()) return {};
        return false;
      }
    }
  } else {
    // Fixed-width key path: inline removal (no chain cuts needed).
    auto* node_in_parent{&root};
    tree_depth_type depth{};
    auto remaining_key{k};

    while (true) {
      UNODB_DETAIL_ASSERT(node_type != node_type::LEAF);

      auto* const inode{node.template ptr<inode_type*>()};
      const auto [key_prefix, key_prefix_length, shared_prefix_length] =
          match_key_prefix(*inode, remaining_key);

      if (shared_prefix_length < key_prefix_length) {
        // Key absent → restart.
        return {};  // LCOV_EXCL_LINE
      }

      UNODB_DETAIL_ASSERT(shared_prefix_length == key_prefix_length);
      depth += key_prefix_length;
      remaining_key.shift_right(key_prefix_length);

      if constexpr (art_policy::can_eliminate_leaf) {
        const auto [ci_chk, child_ptr] =
            inode->find_child(node_type, remaining_key[0]);
        if (child_ptr != nullptr &&
            inode->is_value_in_slot(node_type, ci_chk)) {
          // VIS target — version check on the containing inode.
          if (node_critical_section.get() != captured_ver) return {};
          // Version matches — proceed with normal remove.
        }
      }

      in_critical_section<detail::olc_node_ptr>* child_in_parent{nullptr};
      enum node_type child_type {};
      detail::olc_node_ptr child{nullptr};
      optimistic_lock::read_critical_section child_critical_section;

      const auto opt_remove_result{
          inode->template remove_or_choose_subtree<std::optional<bool>>(
              node_type, remaining_key, k, *this, parent_critical_section,
              node_critical_section, node_in_parent, &child_in_parent,
              &child_critical_section, &child_type, &child, captured_ver)};

      if (UNODB_DETAIL_UNLIKELY(!opt_remove_result)) return {};

      if (const auto remove_result{*opt_remove_result}; !remove_result) {
        // Key absent → restart.
        return {};
      }

      if (child_in_parent == nullptr) return false;

      parent_critical_section = std::move(node_critical_section);
      node = child;
      node_in_parent = child_in_parent;
      node_critical_section = std::move(child_critical_section);
      node_type = child_type;

      ++depth;
      remaining_key.shift_right(1);

      // At the target leaf level, validate version.
      if (node_type == node_type::LEAF) {
        if (node_critical_section.get() != captured_ver)
          return {};  // LCOV_EXCL_LINE
      }
    }
  }
}

template <typename Key, typename Value, typename HeapTag>
bool olc_db<Key, Value, HeapTag>::remove_internal(art_key_type remove_key) {
  if constexpr (std::is_same_v<Key, key_view>) {
    if (UNODB_DETAIL_UNLIKELY(remove_key.size() == 0)) return false;
  }
  try_update_result_type result;
  while (true) {
    result = try_remove(remove_key);
    if (result) break;
  }

  return *result;
}

template <typename Key, typename Value, typename HeapTag>
typename olc_db<Key, Value, HeapTag>::try_update_result_type
UNODB_DETAIL_DISABLE_MSVC_WARNING(
    26440) olc_db<Key, Value, HeapTag>::try_remove(art_key_type k) {
  if constexpr (std::is_same_v<Key, key_view>) {
    return try_remove_key_view(k);
  } else {
    return try_remove_fixed_width_key(k);
  }
}
UNODB_DETAIL_RESTORE_MSVC_WARNINGS()

template <typename Key, typename Value, typename HeapTag>
typename olc_db<Key, Value, HeapTag>::try_update_result_type
olc_db<Key, Value, HeapTag>::try_remove_key_view(
    art_key_type k, std::optional<version_tag_type> captured_ver) {
  auto parent_critical_section = root_pointer_lock.try_read_lock();
  if (UNODB_DETAIL_UNLIKELY(parent_critical_section.must_restart())) {
    // LCOV_EXCL_START
    spin_wait_loop_body();
    return {};
    // LCOV_EXCL_STOP
  }

  auto node{root.load()};

  if (UNODB_DETAIL_UNLIKELY(!parent_critical_section.check())) {
    // LCOV_EXCL_START
    spin_wait_loop_body();
    return {};
    // LCOV_EXCL_STOP
  }

  if (UNODB_DETAIL_UNLIKELY(node == nullptr)) return false;

  detail::sync(detail::sync_before_remove_root_read);
  auto node_critical_section = node_ptr_lock(node).try_read_lock();
  if (UNODB_DETAIL_UNLIKELY(node_critical_section.must_restart())) {
    // LCOV_EXCL_START
    spin_wait_loop_body();
    return {};
    // LCOV_EXCL_STOP
  }

  auto node_type = node.type();

  if constexpr (!art_policy::can_eliminate_leaf) {
    // LCOV_EXCL_START — dead for can_eliminate_leaf (VIS)
    if (node_type == node_type::LEAF) {
      UNODB_DETAIL_DISABLE_MSVC_WARNING(26462)
      auto* const leaf{node.template ptr<leaf_type*>()};
      UNODB_DETAIL_RESTORE_MSVC_WARNINGS()
      if (leaf->matches(k)) {
        const optimistic_lock::write_guard parent_guard{
            std::move(parent_critical_section)};
        // Do not call spin_wait_loop_body from this point on - assume
        // the above took enough time.
        if (UNODB_DETAIL_UNLIKELY(parent_guard.must_restart())) return {};

        // CAS version gate: if called from try_upsert_erase, verify the
        // leaf version matches what the lambda observed.
        if (UNODB_DETAIL_UNLIKELY(captured_ver.has_value() &&
                                  node_critical_section.get() != *captured_ver))
          return {};

        optimistic_lock::write_guard node_guard{
            std::move(node_critical_section)};
        if (UNODB_DETAIL_UNLIKELY(node_guard.must_restart())) return {};

        node_guard.unlock_and_obsolete();

        const auto r{art_policy::reclaim_leaf_on_scope_exit(leaf, *this)};
        root = detail::olc_node_ptr{nullptr};
        return true;
      }

      if (UNODB_DETAIL_UNLIKELY(!node_critical_section.try_read_unlock()))
        return {};  // LCOV_EXCL_LINE

      return false;
    }
  }  // if constexpr (!can_eliminate_leaf)
  // LCOV_EXCL_STOP

  auto* node_in_parent{&root};
  tree_depth_type depth{};
  auto remaining_key{k};

  remove_stack_type stk;
  std::size_t stk_n = 0;

  while (true) {
    UNODB_DETAIL_ASSERT(node_type != node_type::LEAF);

    auto* const inode{node.template ptr<inode_type*>()};
    detail::sync(detail::sync_before_prefix_load);
    const auto [key_prefix, key_prefix_length, shared_prefix_length] =
        match_key_prefix(*inode, remaining_key);

    // A key that mismatches this node's prefix, or that ends inside or at the
    // end of it, is not stored.  The descent also gets here with a stored key
    // if an I4 collapse or a prefix split rewrote this node's prefix in place
    // after the descent checked its parent.  Either moved the parent's
    // version, so the descent restarts.
    if (shared_prefix_length < key_prefix_length ||
        key_matches_prefix_to_end(remaining_key, shared_prefix_length)) {
      if (UNODB_DETAIL_UNLIKELY(!parent_critical_section.try_read_unlock()))
        return {};
      if (UNODB_DETAIL_UNLIKELY(!node_critical_section.try_read_unlock()))
        return {};
      return false;
    }

    UNODB_DETAIL_ASSERT(shared_prefix_length == key_prefix_length);

    depth += key_prefix_length;
    remaining_key.shift_right(key_prefix_length);

    // --- Chain I4 detection ---
    if (node_type == node_type::I4 && inode->get_children_count() == 1) {
      const auto [ci, cp]{inode->find_child(node_type, remaining_key[0])};
      if (cp == nullptr) {
        // A key whose dispatch byte has no child here is not stored.  The
        // descent also gets here with a stored key if an I4 collapse or a
        // prefix split left it at this node's old depth.  Neither obsoletes the
        // node, but each obsoletes or writes its parent, so the parent's unlock
        // restarts the descent.
        if (UNODB_DETAIL_UNLIKELY(!parent_critical_section.try_read_unlock()))
          return {};
        if (UNODB_DETAIL_UNLIKELY(!node_critical_section.try_read_unlock()))
          return {};  // LCOV_EXCL_LINE
        return false;
      }
      const auto cv{cp->load()};
      if (UNODB_DETAIL_UNLIKELY(!node_critical_section.check())) return {};

      if constexpr (art_policy::can_eliminate_leaf) {
        detail::sync(detail::sync_before_chain_value_bit_read);
        if (inode->is_value_in_slot(node_type, ci)) {
          // Packed value — key match means remaining_key has 1 byte left.
          if (remaining_key.size() != 1) {
            if (UNODB_DETAIL_UNLIKELY(
                    !parent_critical_section.try_read_unlock()))
              return {};
            if (UNODB_DETAIL_UNLIKELY(!node_critical_section.try_read_unlock()))
              return {};  // LCOV_EXCL_LINE
            return false;
          }
          // Write-lock parent and chain node, then remove.
          optimistic_lock::write_guard pg{std::move(parent_critical_section)};
          if (UNODB_DETAIL_UNLIKELY(pg.must_restart())) return {};
          if (UNODB_DETAIL_UNLIKELY(captured_ver.has_value() &&
                                    node_critical_section.get() !=
                                        *captured_ver))
            return {};  // LCOV_EXCL_LINE
          optimistic_lock::write_guard ng{std::move(node_critical_section)};
          if (UNODB_DETAIL_UNLIKELY(ng.must_restart())) return {};
          return try_chain_cut(node, cv, std::move(pg), std::move(ng),
                               optimistic_lock::write_guard{}, stk, stk_n);
        }
        // An insert into the node since the check above can clear the value
        // bit of cv's slot: while it shifts the bits, or for good once it has
        // moved cv, a packed value, to the next slot.  Check again before cv
        // is used as a pointer.
        if (UNODB_DETAIL_UNLIKELY(!node_critical_section.check())) return {};
      }

      if (cv.type() == node_type::LEAF) {
        // Leaf under chain I4.  Verify match.
        UNODB_DETAIL_DISABLE_MSVC_WARNING(26462)
        const auto* const leaf{cv.template ptr<leaf_type*>()};
        UNODB_DETAIL_RESTORE_MSVC_WARNINGS()
        if (detail::olc_impl_helpers::leaf_key_mismatch<Key, Value, HeapTag>(
                leaf, remaining_key, k)) {
          if (UNODB_DETAIL_UNLIKELY(!parent_critical_section.try_read_unlock()))
            return {};
          if (UNODB_DETAIL_UNLIKELY(!node_critical_section.try_read_unlock()))
            return {};  // LCOV_EXCL_LINE
          return false;
        }

        // Write-lock parent, chain, and leaf.
        optimistic_lock::write_guard pg{std::move(parent_critical_section)};
        if (UNODB_DETAIL_UNLIKELY(pg.must_restart())) return {};
        optimistic_lock::write_guard ng{std::move(node_critical_section)};
        if (UNODB_DETAIL_UNLIKELY(ng.must_restart())) return {};
        auto lcs = node_ptr_lock(cv).try_read_lock();
        if (UNODB_DETAIL_UNLIKELY(lcs.must_restart())) return {};
        // CAS version gate: for leaf-case captures, verify the leaf
        // version matches what the lambda observed.
        if (UNODB_DETAIL_UNLIKELY(captured_ver.has_value() &&
                                  lcs.get() != *captured_ver))
          return {};  // LCOV_EXCL_LINE
        optimistic_lock::write_guard lg{std::move(lcs)};
        if (UNODB_DETAIL_UNLIKELY(lg.must_restart())) return {};

        // ============================================================
        return try_chain_cut(node, cv, std::move(pg), std::move(ng),
                             std::move(lg), stk, stk_n);
      }

      // Chain child is not a leaf — push and descend.
      stk.push_back({node, remaining_key[0], node_critical_section.get(),
                     node_in_parent});
      ++stk_n;

      auto ccs = node_ptr_lock(cv).try_read_lock();
      if (UNODB_DETAIL_UNLIKELY(ccs.must_restart())) return {};

      // The first chain node of a run was read after its parent's last check,
      // and a prefix split in between moves it to a new depth without
      // obsoleting it.  Check the parent before dropping it.
      if (UNODB_DETAIL_UNLIKELY(!parent_critical_section.try_read_unlock()))
        return {};
      parent_critical_section = std::move(node_critical_section);
      node = cv;
      node_in_parent = cp;
      node_critical_section = std::move(ccs);
      node_type = cv.type();
      ++depth;
      remaining_key.shift_right(1);
      // Each later exit validates the new parent again before it returns or
      // writes, so this check only restarts early, before reading the child's
      // prefix.
      if (UNODB_DETAIL_UNLIKELY(!parent_critical_section.check())) return {};
      continue;
    }

    // --- Non-chain: delegate to existing remove_or_choose_subtree ---
    // Capture stack entry BEFORE remove_or_choose_subtree consumes
    // the critical sections (it may move them into write guards).
    const auto pre_version = node_critical_section.get();
    const auto pre_key_byte = remaining_key[0];

    UNODB_DETAIL_DISABLE_MSVC_WARNING(26494)
    in_critical_section<detail::olc_node_ptr>* child_in_parent;
    enum node_type child_type;
    detail::olc_node_ptr child;
    UNODB_DETAIL_RESTORE_MSVC_WARNINGS()

    optimistic_lock::read_critical_section child_critical_section;

    const auto opt_remove_result{
        inode->template remove_or_choose_subtree<std::optional<bool>>(
            node_type, remaining_key, k, *this, parent_critical_section,
            node_critical_section, node_in_parent, &child_in_parent,
            &child_critical_section, &child_type, &child, captured_ver)};

    if (UNODB_DETAIL_UNLIKELY(!opt_remove_result)) return {};

    if (const auto remove_result{*opt_remove_result}; !remove_result)
      return false;

    if (child_in_parent == nullptr) return true;

    // Push stack entry for the non-chain node we just traversed.
    stk.push_back({node, pre_key_byte, pre_version, node_in_parent});
    ++stk_n;

    parent_critical_section = std::move(node_critical_section);
    node = child;
    node_in_parent = child_in_parent;
    node_critical_section = std::move(child_critical_section);
    node_type = child_type;

    ++depth;
    remaining_key.shift_right(1);
  }
}

template <typename Key, typename Value, typename HeapTag>
typename olc_db<Key, Value, HeapTag>::try_update_result_type
olc_db<Key, Value, HeapTag>::try_remove_fixed_width_key(art_key_type k) {
  auto parent_critical_section = root_pointer_lock.try_read_lock();
  if (UNODB_DETAIL_UNLIKELY(parent_critical_section.must_restart())) {
    // LCOV_EXCL_START
    spin_wait_loop_body();
    return {};
    // LCOV_EXCL_STOP
  }

  auto node{root.load()};

  if (UNODB_DETAIL_UNLIKELY(!parent_critical_section.check())) {
    // LCOV_EXCL_START
    spin_wait_loop_body();
    return {};
    // LCOV_EXCL_STOP
  }

  if (UNODB_DETAIL_UNLIKELY(node == nullptr)) return false;

  auto node_critical_section = node_ptr_lock(node).try_read_lock();
  if (UNODB_DETAIL_UNLIKELY(node_critical_section.must_restart())) {
    // LCOV_EXCL_START
    spin_wait_loop_body();
    return {};
    // LCOV_EXCL_STOP
  }

  auto node_type = node.type();

  if constexpr (!art_policy::can_eliminate_leaf) {
    if (node_type == node_type::LEAF) {
      UNODB_DETAIL_DISABLE_MSVC_WARNING(26462)
      auto* const leaf{node.template ptr<leaf_type*>()};
      UNODB_DETAIL_RESTORE_MSVC_WARNINGS()
      if (leaf->matches(k)) {
        const optimistic_lock::write_guard parent_guard{
            std::move(parent_critical_section)};
        // Do not call spin_wait_loop_body from this point on - assume
        // the above took enough time
        if (UNODB_DETAIL_UNLIKELY(parent_guard.must_restart())) return {};

        optimistic_lock::write_guard node_guard{
            std::move(node_critical_section)};
        if (UNODB_DETAIL_UNLIKELY(node_guard.must_restart())) return {};

        node_guard.unlock_and_obsolete();

        const auto r{art_policy::reclaim_leaf_on_scope_exit(leaf, *this)};
        root = detail::olc_node_ptr{nullptr};
        return true;
      }

      if (UNODB_DETAIL_UNLIKELY(!node_critical_section.try_read_unlock()))
        return {};  // LCOV_EXCL_LINE

      return false;
    }
  }  // if constexpr (!can_eliminate_leaf)

  auto* node_in_parent{&root};
  tree_depth_type depth{};
  auto remaining_key{k};

  while (true) {
    UNODB_DETAIL_ASSERT(node_type != node_type::LEAF);

    auto* const inode{node.template ptr<inode_type*>()};
    const auto [key_prefix, key_prefix_length, shared_prefix_length] =
        match_key_prefix(*inode, remaining_key);

    if (shared_prefix_length < key_prefix_length) {
      if (UNODB_DETAIL_UNLIKELY(!parent_critical_section.try_read_unlock()))
        return {};  // LCOV_EXCL_LINE
      if (UNODB_DETAIL_UNLIKELY(!node_critical_section.try_read_unlock()))
        return {};  // LCOV_EXCL_LINE

      return false;
    }

    UNODB_DETAIL_ASSERT(shared_prefix_length == key_prefix_length);
    depth += key_prefix_length;
    remaining_key.shift_right(key_prefix_length);

    in_critical_section<detail::olc_node_ptr>* child_in_parent{nullptr};
    enum node_type child_type {};
    detail::olc_node_ptr child{nullptr};
    optimistic_lock::read_critical_section child_critical_section;

    const auto opt_remove_result{
        inode->template remove_or_choose_subtree<std::optional<bool>>(
            node_type, remaining_key, k, *this, parent_critical_section,
            node_critical_section, node_in_parent, &child_in_parent,
            &child_critical_section, &child_type, &child)};

    if (UNODB_DETAIL_UNLIKELY(!opt_remove_result)) return {};

    if (const auto remove_result{*opt_remove_result}; !remove_result)
      return false;

    if (child_in_parent == nullptr) return true;

    parent_critical_section = std::move(node_critical_section);
    node = child;
    node_in_parent = child_in_parent;
    node_critical_section = std::move(child_critical_section);
    node_type = child_type;

    ++depth;
    remaining_key.shift_right(1);
  }
}

///
/// ART iterator implementation.
///

template <typename Key, typename Value, typename HeapTag>
typename olc_db<Key, Value, HeapTag>::iterator&
olc_db<Key, Value, HeapTag>::iterator::first() {
  while (!try_first()) {
    unodb::spin_wait_loop_body();
  }
  return *this;
}

// Traverse to the left-most leaf. The stack is cleared first and then
// re-populated as we step down along the path to the left-most leaf.
// If the tree is empty, then the result is the same as end().
template <typename Key, typename Value, typename HeapTag>
bool olc_db<Key, Value, HeapTag>::iterator::try_first() {
  invalidate();  // clear the stack
  auto parent_critical_section = db_.root_pointer_lock.try_read_lock();
  if (UNODB_DETAIL_UNLIKELY(parent_critical_section.must_restart()))
    return false;  // LCOV_EXCL_LINE
  auto node{db_.root.load()};
  if (UNODB_DETAIL_UNLIKELY(node == nullptr)) {
    return UNODB_DETAIL_LIKELY(parent_critical_section.try_read_unlock());
  }
  return try_left_most_traversal(node, parent_critical_section);
}

template <typename Key, typename Value, typename HeapTag>
typename olc_db<Key, Value, HeapTag>::iterator&
olc_db<Key, Value, HeapTag>::iterator::last() {
  while (!try_last()) {
    unodb::spin_wait_loop_body();
  }
  return *this;
}

// Traverse to the right-most leaf. The stack is cleared first and then
// re-populated as we step down along the path to the right-most leaf.
// If the tree is empty, then the result is the same as end().
template <typename Key, typename Value, typename HeapTag>
bool olc_db<Key, Value, HeapTag>::iterator::try_last() {
  invalidate();  // clear the stack
  auto parent_critical_section = db_.root_pointer_lock.try_read_lock();
  if (UNODB_DETAIL_UNLIKELY(parent_critical_section.must_restart()))
    return false;  // LCOV_EXCL_LINE
  auto node{db_.root.load()};
  if (UNODB_DETAIL_UNLIKELY(node == nullptr)) {
    return UNODB_DETAIL_LIKELY(parent_critical_section.try_read_unlock());
  }
  return try_right_most_traversal(node, parent_critical_section);
}

UNODB_DETAIL_DISABLE_GCC_WARNING("-Wsuggest-attribute=pure")
template <typename Key, typename Value, typename HeapTag>
typename olc_db<Key, Value, HeapTag>::art_key_type
olc_db<Key, Value, HeapTag>::iterator::reseek_key(
    detail::olc_node_ptr node) noexcept(!art_policy::has_heap) {
  if constexpr (art_policy::full_key_in_inode_path) {
    return art_key_type{reseek_key_buf_.get_key_view()};
  } else if constexpr (art_policy::has_heap) {
    // The packed value is a copy that the step could not change.
    const auto value_id = art_policy::unpack_value(node);
    return art_key_type{
        db_.heap_.heap.extract_key(value_id, reseek_key_buf_.reset())};
  } else {
    UNODB_DETAIL_ASSERT(node.type() == node_type::LEAF);
    return node.template ptr<leaf_type*>()->get_key();
  }
}
UNODB_DETAIL_RESTORE_GCC_WARNINGS()

template <typename Key, typename Value, typename HeapTag>
typename olc_db<Key, Value, HeapTag>::iterator&
olc_db<Key, Value, HeapTag>::iterator::next() {
  const auto node = current_node();
  if (node != nullptr || (!empty() && top().is_packed_value)) {
    save_reseek_key();
    if (UNODB_DETAIL_LIKELY(try_next())) return *this;
    const art_key_type akey{reseek_key(node)};
    while (true) {
      bool match{};
      // seek to the current key (or its successor).
      if (!try_seek(akey, match, true /*fwd*/)) continue;
      if (!match) {
        // The key no longer exists, so its successor is the next leaf
        // and we are done.
        return *this;
      }
      if (!try_next()) continue;  // seek to the successor
      return *this;               // done.
    }
  }
  return *this;  // LCOV_EXCL_LINE
}

template <typename Key, typename Value, typename HeapTag>
bool olc_db<Key, Value, HeapTag>::iterator::try_next() {
  while (!empty()) {
    const auto& e = top();
    const auto node{e.node};  // the node on the top of the stack.
    UNODB_DETAIL_ASSERT(node != nullptr || e.is_packed_value);
    // Packed values have no valid lock — just pop and continue.
    if (e.is_packed_value) {
      pop();
      continue;
    }
    auto node_critical_section(
        node_ptr_lock(node).rehydrate_read_lock(e.version));
    // Restart check (fails if node was modified after it was pushed
    // onto the stack).
    if (UNODB_DETAIL_UNLIKELY(!node_critical_section.check())) return false;
    const auto node_type = node.type();
    if (node_type == node_type::LEAF) {
      pop();  // pop off the leaf
      if (UNODB_DETAIL_UNLIKELY(!node_critical_section.try_read_unlock()))
        return false;  // LCOV_EXCL_LINE
      continue;        // falls through loop if just a root leaf since stack now
                       // empty.
    }
    auto* inode{node.template ptr<inode_type*>()};
    auto nxt = inode->next(node_type,
                           e.child_index);  // next child of that parent.
    if (UNODB_DETAIL_UNLIKELY(!node_critical_section.check())) {
      // restart check
      return false;  // LCOV_EXCL_LINE
    }
    if (!nxt.has_value()) {
      pop();  // Nothing more for that inode.
      if (UNODB_DETAIL_UNLIKELY(!node_critical_section.try_read_unlock()))
        return false;  // LCOV_EXCL_LINE
      continue;  // We will look for the right sibling of the parent inode.
    }
    // Fix up stack for new parent node state and left-most descent.
    const auto& e2 = nxt.value();
    pop();
    push(e2, node_critical_section);
    auto child = inode->get_child(node_type, e2.child_index);   // descend
    if (UNODB_DETAIL_UNLIKELY(!node_critical_section.check()))  // before using
      return false;  // LCOV_EXCL_LINE
    if constexpr (art_policy::can_eliminate_leaf) {
      if (inode->is_value_in_slot(node_type, e2.child_index)) {
        push_leaf(child, node_critical_section);
        return UNODB_DETAIL_LIKELY(node_critical_section.try_read_unlock());
      }
    }
    return try_left_most_traversal(child, node_critical_section);
  }
  return true;  // stack is empty, so iterator == end().
}

template <typename Key, typename Value, typename HeapTag>
typename olc_db<Key, Value, HeapTag>::iterator&
olc_db<Key, Value, HeapTag>::iterator::prior() {
  const auto node = current_node();
  if (node != nullptr || (!empty() && top().is_packed_value)) {
    save_reseek_key();
    if (UNODB_DETAIL_LIKELY(try_prior())) return *this;
    const art_key_type akey{reseek_key(node)};
    while (true) {
      bool match{};
      // seek to the current key (or its predecessor)
      if (!try_seek(akey, match, false /*fwd*/)) continue;
      if (!match) {
        // The key no longer exists, so its predecessor is the prior
        // leaf and we are done.
        return *this;
      }
      if (!try_prior()) continue;  // seek to the predecessor
      return *this;                // done.
    }
  }
  return *this;  // LCOV_EXCL_LINE
}

// Position the iterator on the prior leaf in the index.
template <typename Key, typename Value, typename HeapTag>
bool olc_db<Key, Value, HeapTag>::iterator::try_prior() {
  while (!empty()) {
    const auto& e = top();
    const auto node{e.node};  // the node on the top of the stack.
    UNODB_DETAIL_ASSERT(node != nullptr || e.is_packed_value);
    // Packed values have no valid lock — just pop and continue.
    if (e.is_packed_value) {
      pop();
      continue;
    }
    auto node_critical_section(
        node_ptr_lock(node).rehydrate_read_lock(e.version));
    if (UNODB_DETAIL_UNLIKELY(!node_critical_section.check()))
      return false;  // LCOV_EXCL_LINE
    const auto node_type = node.type();
    if (node_type == node_type::LEAF) {
      pop();  // pop off the leaf
      if (UNODB_DETAIL_UNLIKELY(!node_critical_section.try_read_unlock()))
        return false;  // LCOV_EXCL_LINE
      continue;  // falls through loop if just a root leaf since stack now empty
    }
    auto* inode{node.template ptr<inode_type*>()};
    auto nxt = inode->prior(node_type, e.child_index);  // prev child of parent
    if (UNODB_DETAIL_UNLIKELY(!node_critical_section.check()))
      return false;  // LCOV_EXCL_LINE
    if (!nxt) {
      pop();  // Nothing more for that inode.
      if (UNODB_DETAIL_UNLIKELY(!node_critical_section.try_read_unlock()))
        return false;  // LCOV_EXCL_LINE
      continue;        // We will look for the left sibling of the parent inode.
    }
    // Fix up stack for new parent node state and right-most descent.
    UNODB_DETAIL_ASSERT(nxt);  // value exists for std::optional.
    const auto& e2 = nxt.value();
    pop();
    push(e2, node_critical_section);
    auto child = inode->get_child(node_type, e2.child_index);   // get child
    if (UNODB_DETAIL_UNLIKELY(!node_critical_section.check()))  // before using
      return false;  // LCOV_EXCL_LINE
    if constexpr (art_policy::can_eliminate_leaf) {
      if (inode->is_value_in_slot(node_type, e2.child_index)) {
        push_leaf(child, node_critical_section);
        return UNODB_DETAIL_LIKELY(node_critical_section.try_read_unlock());
      }
    }
    return try_right_most_traversal(child, node_critical_section);
  }
  return true;  // stack is empty, so iterator == end().
}

template <typename Key, typename Value, typename HeapTag>
typename olc_db<Key, Value, HeapTag>::iterator&
olc_db<Key, Value, HeapTag>::iterator::seek(art_key_type search_key,
                                            bool& match, bool fwd) {
  while (!try_seek(search_key, match, fwd)) {
    unodb::spin_wait_loop_body();
  }
  return *this;
}

// Ensure that the read_critical_section is unlocked regardless of the
// outcome of some computation.
//
// \return the outcome of that computation and false if the
// read_critical_section could not be unlocked.
[[nodiscard]] inline bool unlock_and_return(
    const unodb::optimistic_lock::read_critical_section& cs,
    bool ret) noexcept {
  return UNODB_DETAIL_LIKELY(cs.try_read_unlock()) ? ret : false;
}

// Note: The basic seek() logic is similar to ::get() as long as the
// search_key exists in the data.  However, the iterator is positioned
// instead of returning the value for the key.  Life gets a lot more
// complicated when the search_key is not in the data and we have to
// consider the cases for both forward traversal and reverse traversal
// from a key that is not in the data.  See seek() method declaration
// for details.
//
// TODO(thompsonbry) We could do partial invalidation, in which case
// caller's might need to explicitly unwind the stack to the first
// valid node.  This is deferred for now as it would make the logic
// more complicated and there is no data as yet about the importance
// of this (which just optimizes part of the seek away) while the code
// complexity would be definitely increased.
template <typename Key, typename Value, typename HeapTag>
bool olc_db<Key, Value, HeapTag>::iterator::try_seek(art_key_type search_key,
                                                     bool& match, bool fwd) {
  invalidate();   // invalidate the iterator (clear the stack).
  match = false;  // unless we wind up with an exact match.
  auto parent_critical_section = db_.root_pointer_lock.try_read_lock();
  if (UNODB_DETAIL_UNLIKELY(parent_critical_section.must_restart())) {
    // LCOV_EXCL_START
    spin_wait_loop_body();
    return false;
    // LCOV_EXCL_STOP
  }
  auto node{db_.root.load()};
  if (UNODB_DETAIL_UNLIKELY(node == nullptr)) {
    return UNODB_DETAIL_LIKELY(parent_critical_section.try_read_unlock());
  }
  // A check() is required before acting on [node] by taking the lock.
  if (UNODB_DETAIL_UNLIKELY(!parent_critical_section.check())) {
    // LCOV_EXCL_START
    spin_wait_loop_body();
    return false;
    // LCOV_EXCL_STOP
  }

  // Empty key_view sorts before all keys — go to first (fwd) or end (rev).
  if constexpr (std::is_same_v<Key, key_view>) {
    if (UNODB_DETAIL_UNLIKELY(search_key.size() == 0)) {
      return fwd ? try_left_most_traversal(node, parent_critical_section)
                 : UNODB_DETAIL_LIKELY(
                       parent_critical_section.try_read_unlock());
    }
  }

  const auto k = search_key;
  auto remaining_key{k};
  while (true) {
    UNODB_DETAIL_ASSERT(node != nullptr);
    // Lock version chaining (node and parent)
    auto node_critical_section = node_ptr_lock(node).try_read_lock();
    if (UNODB_DETAIL_UNLIKELY(node_critical_section.must_restart()))
      return false;  // LCOV_EXCL_LINE
    // Required, although the parent was checked before the loop: on the
    // first iteration the parent is the root pointer, and the path that
    // descends to a child checks only the node before the move below, so
    // this is the only root-pointer check after the node lock.  Without it
    // a seek can descend from a root that a prefix split pushed down
    // (spec/tla/OLCSeekRoot.tla, Stage 18).
    if (UNODB_DETAIL_UNLIKELY(!parent_critical_section.check())) return false;
    // Note: We DO NOT unlock the parent_critical_section here.  It is
    // done below along all code paths.
    const auto node_type = node.type();
    if (node_type == node_type::LEAF) {
      if (UNODB_DETAIL_UNLIKELY(
              !parent_critical_section.try_read_unlock()))  // unlock parent
        return false;                                       // LCOV_EXCL_LINE
      const auto* const leaf{node.template ptr<leaf_type*>()};
      push_leaf(node, node_critical_section);
      int cmp_{0};
      if constexpr (art_policy::full_key_in_inode_path) {
        cmp_ = unodb::detail::compare(keybuf_.get_key_view(), k.get_key_view());
      } else if constexpr (art_policy::has_heap) {
        // LCOV_EXCL_START — Heap mode has no leaf nodes; this branch is
        // unreachable at runtime but must compile for type correctness.
        const auto value_id = art_policy::unpack_value(node);
        key_encoder key_buf;
        const auto kv = db_.heap_.heap.extract_key(value_id, key_buf);
        cmp_ = unodb::detail::compare(kv, k.get_key_view());
        // LCOV_EXCL_STOP
      } else {
        cmp_ = leaf->cmp(k);
      }
      if (UNODB_DETAIL_UNLIKELY(!node_critical_section.try_read_unlock()))
        return false;  // LCOV_EXCL_LINE
      if (cmp_ == 0) {
        match = true;
        return true;  // done
      }
      if (fwd) {  // GTE semantics
        // if search_key < leaf, use leaf, else next().
        return (cmp_ < 0) ? true : try_next();
      }
      // LTE semantics: if search_key > leaf, use leaf, else prior().
      return (cmp_ > 0) ? true : try_prior();
    }
    UNODB_DETAIL_ASSERT(node_type != node_type::LEAF);
    auto* const inode{node.template ptr<inode_type*>()};  // some internal node.
    detail::sync(detail::sync_in_seek_before_prefix_load);
    const auto [key_prefix, key_prefix_length, shared_length] =
        match_key_prefix(*inode, remaining_key);
    // The key matches this node's prefix up to the key's end, or a dispatch
    // byte used it up, so it is a proper prefix of every key under this node:
    // the left-most leaf is GTE, its predecessor LTE.  An I4 collapse that
    // lengthened the prefix, or a prefix split that shortened it, after this
    // seek checked the parent also gets here, with a key that need not be a
    // prefix of this node's keys.  Both move the parent's version, so the
    // traversal's parent check then restarts the seek.
    if (UNODB_DETAIL_UNLIKELY(
            key_matches_prefix_to_end(remaining_key, shared_length))) {
      if (fwd) {
        return unlock_and_return(
            node_critical_section,
            try_left_most_traversal(node, parent_critical_section));
      }
      return unlock_and_return(
                 node_critical_section,
                 try_left_most_traversal(node, parent_critical_section)) &&
             try_prior();
    }
    if (shared_length < key_prefix_length) {
      // We have visited an internal node whose prefix is longer than
      // the bytes in the key that we need to match.  To figure out
      // whether the search key would be located before or after the
      // current internal node, we need to compare the respective key
      // spans lexicographically.  Since we have [shared_length] bytes
      // in common, we know that the next byte will tell us the
      // relative ordering of the key vs the prefix. So now we compare
      // prefix and key and the first byte where they differ.
      const auto cmp_ = static_cast<int>(remaining_key[shared_length]) -
                        static_cast<int>(key_prefix[shared_length]);
      UNODB_DETAIL_ASSERT(cmp_ != 0);
      if (fwd) {
        if (cmp_ < 0) {
          // FWD and the search key is ordered before this node.  We
          // want the left-most leaf under the node.
          return unlock_and_return(
              node_critical_section,
              try_left_most_traversal(node, parent_critical_section));
        }
        // FWD and the search key is ordered after this node.  Right
        // most descent and then next().
        return unlock_and_return(
                   node_critical_section,
                   try_right_most_traversal(node, parent_critical_section)) &&
               try_next();
      }
      // reverse traversal
      if (cmp_ < 0) {
        // REV and the search key is ordered before this node.  We
        // want the preceding key.
        return unlock_and_return(
                   node_critical_section,
                   try_left_most_traversal(node, parent_critical_section)) &&
               try_prior();
      }
      // REV and the search key is ordered after this node.
      return unlock_and_return(
          node_critical_section,
          try_right_most_traversal(node, parent_critical_section));
    }
    remaining_key.shift_right(key_prefix_length);
    const auto res = inode->find_child(node_type, remaining_key[0]);
    if (res.second == nullptr) {
      // We are on a key byte during the descent that is not mapped by
      // the current node.  Where we go next depends on whether we are
      // doing forward or reverse traversal.
      if (fwd) {
        // FWD: Take the next child_index that is mapped in the data
        // and then do a left-most descent to land on the key that is
        // the immediate successor of the desired key in the data.
        //
        // Note: We are probing with a key byte which does not appear
        // in our list of keys (this was verified above) so this will
        // always be the index the first entry whose key byte is
        // greater-than the probe value and [false] if there is no
        // such entry.
        //
        // Note: [node] has not been pushed onto the stack yet!
        auto nxt = inode->gte_key_byte(node_type, remaining_key[0]);
        if (!nxt) {
          // Pop entries off the stack until we find one with a
          // right-sibling of the path we took to this node and then
          // do a left-most descent under that right-sibling. If there
          // is no such parent, we will wind up with an empty stack
          // (aka the end() iterator) and return that state.
          if (UNODB_DETAIL_UNLIKELY(
                  !parent_critical_section.try_read_unlock()))  // unlock parent
            return false;  // LCOV_EXCL_LINE
          if (UNODB_DETAIL_UNLIKELY(
                  !node_critical_section.try_read_unlock()))  // unlock node
            return false;                                     // LCOV_EXCL_LINE
          // Note: The current node (where gte_key_byte failed) was
          // never pushed, so the stack top is already the first
          // ancestor to check for a right-sibling.
          while (!empty()) {
            const auto& centry = top();
            const auto cnode{centry.node};  // a possible parent from the stack.
            auto c_critical_section(
                node_ptr_lock(cnode).rehydrate_read_lock(centry.version));
            if (UNODB_DETAIL_UNLIKELY(!c_critical_section.check()))
              return false;  // LCOV_EXCL_LINE
            auto* const icnode{cnode.template ptr<inode_type*>()};
            const auto cnxt = icnode->next(
                cnode.type(), centry.child_index);  // right-sibling.
            if (cnxt) {
              const auto& e2 = cnxt.value();
              auto nchild = icnode->get_child(cnode.type(), e2.child_index);
              if (UNODB_DETAIL_UNLIKELY(
                      !c_critical_section.check()))  // before using [nchild]
                return false;                        // LCOV_EXCL_LINE
              pop();
              push(e2, c_critical_section);  // push sibling
              if constexpr (art_policy::can_eliminate_leaf) {
                if (icnode->is_value_in_slot(cnode.type(), e2.child_index)) {
                  push_leaf(nchild, c_critical_section);
                  return UNODB_DETAIL_LIKELY(
                      c_critical_section.try_read_unlock());
                }
              }
              return try_left_most_traversal(nchild, c_critical_section);
            }
            pop();
            if (UNODB_DETAIL_UNLIKELY(!c_critical_section.try_read_unlock()))
              return false;  // LCOV_EXCL_LINE
          }
          return true;  // stack is empty (aka end()).
        }
        const auto& tmp = nxt.value();  // unwrap.
        const auto child_index = tmp.child_index;
        const auto child =
            inode->get_child(node_type, child_index);  // get child
        if (UNODB_DETAIL_UNLIKELY(
                !node_critical_section.check()))  // before using [child]
          return false;                           // LCOV_EXCL_LINE
        if (UNODB_DETAIL_UNLIKELY(
                !parent_critical_section.try_read_unlock()))  // unlock parent
          return false;                                       // LCOV_EXCL_LINE
        // push the path we took
        push(node, tmp.key_byte, child_index, tmp.prefix,
             node_critical_section);
        if constexpr (art_policy::can_eliminate_leaf) {
          if (inode->is_value_in_slot(node_type, child_index)) {
            push_leaf(child, node_critical_section);
            return UNODB_DETAIL_LIKELY(node_critical_section.try_read_unlock());
          }
        }
        return try_left_most_traversal(child, node_critical_section);
      }
      // REV: Take the prior child_index that is mapped and then do
      // a right-most descent to land on the key that is the
      // immediate predecessor of the desired key in the data.
      auto nxt = inode->lte_key_byte(node_type, remaining_key[0]);
      if (!nxt) {
        // Pop off the current entry until we find one with a
        // left-sibling and then do a right-most descent under that
        // left-sibling.  In the extreme case there is no such
        // previous entry and we will wind up with an empty stack.
        if (UNODB_DETAIL_UNLIKELY(
                !parent_critical_section.try_read_unlock()))  // unlock parent
          return false;                                       // LCOV_EXCL_LINE
        if (UNODB_DETAIL_UNLIKELY(
                !node_critical_section.try_read_unlock()))  // unlock node
          return false;                                     // LCOV_EXCL_LINE
        // Note: The current node (where lte_key_byte failed) was
        // never pushed, so the stack top is already the first
        // ancestor to check for a left-sibling.
        while (!empty()) {
          const auto& centry = top();
          const auto cnode{centry.node};  // a possible parent from stack
          auto c_critical_section(
              node_ptr_lock(cnode).rehydrate_read_lock(centry.version));
          if (UNODB_DETAIL_UNLIKELY(!c_critical_section.check()))
            return false;  // LCOV_EXCL_LINE
          auto* const icnode{cnode.template ptr<inode_type*>()};
          const auto cnxt =
              icnode->prior(cnode.type(), centry.child_index);  // left-sibling.
          if (cnxt) {
            const auto& e2 = cnxt.value();
            auto nchild = icnode->get_child(cnode.type(), e2.child_index);
            if (UNODB_DETAIL_UNLIKELY(
                    !c_critical_section.check()))  // before using [nchild]
              return false;                        // LCOV_EXCL_LINE
            pop();
            push(e2, c_critical_section);  // push sibling
            if constexpr (art_policy::can_eliminate_leaf) {
              if (icnode->is_value_in_slot(cnode.type(), e2.child_index)) {
                push_leaf(nchild, c_critical_section);
                return UNODB_DETAIL_LIKELY(
                    c_critical_section.try_read_unlock());
              }
            }
            return try_right_most_traversal(nchild, c_critical_section);
          }
          pop();
          if (UNODB_DETAIL_UNLIKELY(!c_critical_section.try_read_unlock()))
            return false;  // LCOV_EXCL_LINE
        }
        return true;  // stack is empty (aka end()).
      }
      const auto& tmp = nxt.value();  // unwrap.
      const auto child_index = tmp.child_index;
      const auto child =
          inode->get_child(node_type, child_index);  // get the child
      if (UNODB_DETAIL_UNLIKELY(
              !node_critical_section.check()))  // before using [child]
        return false;                           // LCOV_EXCL_LINE
      if (UNODB_DETAIL_UNLIKELY(
              !parent_critical_section.try_read_unlock()))  // unlock parent
        return false;                                       // LCOV_EXCL_LINE
      // push the path we took
      push(node, tmp.key_byte, child_index, tmp.prefix, node_critical_section);
      if constexpr (art_policy::can_eliminate_leaf) {
        if (inode->is_value_in_slot(node_type, child_index)) {
          push_leaf(child, node_critical_section);
          return UNODB_DETAIL_LIKELY(node_critical_section.try_read_unlock());
        }
      }
      return try_right_most_traversal(child, node_critical_section);
    }
    // Simple case. There is a child for the current key byte.
    const auto child_index{res.first};
    const auto* const child{res.second};
    push(node, remaining_key[0], child_index, key_prefix,
         node_critical_section);
    if constexpr (art_policy::can_eliminate_leaf) {
      if (inode->is_value_in_slot(node_type, child_index)) {
        // Value-in-slot: child is a packed value, not a subtree pointer.
        node = *child;
        if (UNODB_DETAIL_UNLIKELY(!node_critical_section.check()))
          return false;  // LCOV_EXCL_LINE
        if (UNODB_DETAIL_UNLIKELY(
                !parent_critical_section.try_read_unlock()))  // unlock parent
          return false;                                       // LCOV_EXCL_LINE
        push_leaf(node, node_critical_section);
        if (UNODB_DETAIL_UNLIKELY(
                !node_critical_section.try_read_unlock()))  // unlock node
          return false;                                     // LCOV_EXCL_LINE
        if (remaining_key.size() <= 1) {
          match = true;
          return true;
        }
        // VIS key is a strict prefix of search key (VIS < search).
        return fwd ? try_next() : true;
      }
    }
    node = *child;
    remaining_key.shift_right(1);
    // check node before using [child] and before we std::move() the RCS.
    if (UNODB_DETAIL_UNLIKELY(!node_critical_section.check()))
      return false;  // LCOV_EXCL_LINE
    // Move RCS (will check invariant at top of loop)
    parent_critical_section = std::move(node_critical_section);
  }  // while ( true )
  UNODB_DETAIL_CANNOT_HAPPEN();
}

template <typename Key, typename Value, typename HeapTag>
bool olc_db<Key, Value, HeapTag>::iterator::try_left_most_traversal(
    detail::olc_node_ptr node,
    optimistic_lock::read_critical_section& parent_critical_section) {
  // A check() is required before acting on [node] by taking the lock.
  if (UNODB_DETAIL_UNLIKELY(!parent_critical_section.check())) {
    spin_wait_loop_body();
    return {};
  }
  while (true) {
    UNODB_DETAIL_ASSERT(node != nullptr);
    // Lock version chaining (node and parent)
    auto node_critical_section = node_ptr_lock(node).try_read_lock();
    if (UNODB_DETAIL_UNLIKELY(node_critical_section.must_restart()))
      return false;  // LCOV_EXCL_LINE
    if (UNODB_DETAIL_UNLIKELY(!parent_critical_section.try_read_unlock()))
      return false;  // LCOV_EXCL_LINE
    detail::sync(detail::sync_in_scan_after_parent_unlock);
    const auto node_type = node.type();
    if (node_type == node_type::LEAF) {
      push_leaf(node, node_critical_section);
      return UNODB_DETAIL_LIKELY(node_critical_section.try_read_unlock());
    }
    // recursive descent.
    auto* const inode{node.ptr<inode_type*>()};
    const auto t =
        inode->begin(node_type);  // first child of current internal node
    if (UNODB_DETAIL_UNLIKELY(!node_critical_section.check())) return false;
    push(t, node_critical_section);
    detail::sync(detail::sync_before_descent_child_loads);
    if constexpr (art_policy::can_eliminate_leaf) {
      if (inode->is_value_in_slot(node_type, t.child_index)) {
        node = inode->get_child(node_type, t.child_index);
        if (UNODB_DETAIL_UNLIKELY(!node_critical_section.check())) return false;
        push_leaf(node, node_critical_section);
        return UNODB_DETAIL_LIKELY(node_critical_section.try_read_unlock());
      }
    }
    node = inode->get_child(node_type, t.child_index);          // get child
    if (UNODB_DETAIL_UNLIKELY(!node_critical_section.check()))  // before using
      return false;
    // Move RCS (will check invariant at top of loop)
    parent_critical_section = std::move(node_critical_section);
  }
  UNODB_DETAIL_CANNOT_HAPPEN();
}

template <typename Key, typename Value, typename HeapTag>
bool olc_db<Key, Value, HeapTag>::iterator::try_right_most_traversal(
    detail::olc_node_ptr node,
    optimistic_lock::read_critical_section& parent_critical_section) {
  // A check() is required before acting on [node] by taking the lock.
  if (UNODB_DETAIL_UNLIKELY(!parent_critical_section.check())) {
    // LCOV_EXCL_START
    spin_wait_loop_body();
    return {};
    // LCOV_EXCL_STOP
  }
  while (true) {
    UNODB_DETAIL_ASSERT(node != nullptr);
    // Lock version chaining (node and parent)
    auto node_critical_section = node_ptr_lock(node).try_read_lock();
    if (UNODB_DETAIL_UNLIKELY(node_critical_section.must_restart()))
      return false;  // LCOV_EXCL_LINE
    if (UNODB_DETAIL_UNLIKELY(!parent_critical_section.try_read_unlock()))
      return false;  // LCOV_EXCL_LINE
    detail::sync(detail::sync_in_scan_after_parent_unlock);
    const auto node_type = node.type();
    if (node_type == node_type::LEAF) {
      push_leaf(node, node_critical_section);
      return UNODB_DETAIL_LIKELY(node_critical_section.try_read_unlock());
    }
    // recursive descent.
    auto* const inode{node.ptr<inode_type*>()};
    const auto t =
        inode->last(node_type);  // last child of current internal node
    if (UNODB_DETAIL_UNLIKELY(!node_critical_section.check())) return false;
    push(t, node_critical_section);
    detail::sync(detail::sync_before_descent_child_loads);
    if constexpr (art_policy::can_eliminate_leaf) {
      if (inode->is_value_in_slot(node_type, t.child_index)) {
        node = inode->get_child(node_type, t.child_index);
        if (UNODB_DETAIL_UNLIKELY(!node_critical_section.check())) return false;
        push_leaf(node, node_critical_section);
        return UNODB_DETAIL_LIKELY(node_critical_section.try_read_unlock());
      }
    }
    node = inode->get_child(node_type, t.child_index);          // get child
    if (UNODB_DETAIL_UNLIKELY(!node_critical_section.check()))  // before using
      return false;
    // Move RCS (will check invariant at top of loop)
    parent_critical_section = std::move(node_critical_section);
  }
  UNODB_DETAIL_CANNOT_HAPPEN();
}

UNODB_DETAIL_DISABLE_GCC_WARNING("-Wsuggest-attribute=pure")
template <typename Key, typename Value, typename HeapTag>
typename olc_db<Key, Value, HeapTag>::iterator::get_key_result
olc_db<Key, Value, HeapTag>::iterator::get_key() const
    noexcept(!art_policy::has_heap) {
  UNODB_DETAIL_ASSERT(valid());  // by contract
  if constexpr (art_policy::full_key_in_inode_path) {
    return transient_key_view{keybuf_.get_key_view()};
  } else if constexpr (art_policy::has_heap) {
    // Heap mode: recover full key from the heap.
    const auto& node = stack_.top().node;
    const auto value_id = art_policy::unpack_value(node);
    const auto kv = db_.heap_.heap.extract_key(value_id, get_key_buf_);
    return transient_key_view{kv};
  } else {
    const auto& e = stack_.top();
    const auto& node = e.node;
    UNODB_DETAIL_ASSERT(node.type() == node_type::LEAF);
    const auto* const leaf{node.template ptr<leaf_type*>()};
    return leaf->get_key_view();
  }
}
UNODB_DETAIL_RESTORE_GCC_WARNINGS()

template <typename Key, typename Value, typename HeapTag>
auto olc_db<Key, Value, HeapTag>::iterator::get_val() const noexcept
    -> std::conditional_t<std::is_same_v<Value, unodb::value_view>,
                          unodb::value_view, value_type> {
  // Note: If the iterator is on a leaf, we return the value for
  // that leaf regardless of whether the leaf has been deleted.
  // This is part of the design semantics for the OLC ART scan.
  UNODB_DETAIL_ASSERT(valid());  // by contract
  const auto& e = stack_.top();
  const auto& node = e.node;
  if constexpr (art_policy::can_eliminate_leaf) {
    if (e.is_packed_value) {
      return art_policy::unpack_value(node);
    }
    UNODB_DETAIL_CANNOT_HAPPEN();  // LCOV_EXCL_LINE
  } else {
    UNODB_DETAIL_ASSERT(node.type() == node_type::LEAF);      // On a leaf.
    const auto* const leaf{node.template ptr<leaf_type*>()};  // current leaf.
    if constexpr (std::is_same_v<Value, unodb::value_view>)
      return leaf->get_value_view();
    else
      return leaf->template get_value<Value>();
  }
}

UNODB_DETAIL_DISABLE_GCC_WARNING("-Wsuggest-attribute=pure")
template <typename Key, typename Value, typename HeapTag>
UNODB_DETAIL_DISABLE_MSVC_WARNING(26440)
int olc_db<Key, Value, HeapTag>::iterator::cmp(const art_key_type& akey) const
    noexcept(!art_policy::has_heap) {
  UNODB_DETAIL_ASSERT(!stack_.empty());
  if constexpr (art_policy::full_key_in_inode_path) {
    return unodb::detail::compare(keybuf_.get_key_view(), akey.get_key_view());
  } else if constexpr (art_policy::has_heap) {
    // Heap mode: recover full key into get_key_buf_ so get_key() can
    // reuse it without a redundant extract_key call.
    const auto& node = stack_.top().node;
    const auto value_id = art_policy::unpack_value(node);
    const auto kv = db_.heap_.heap.extract_key(value_id, get_key_buf_);
    return unodb::detail::compare(kv, akey.get_key_view());
  } else {
    const auto& node = stack_.top().node;
    UNODB_DETAIL_ASSERT(node.type() == node_type::LEAF);
    const auto* const leaf{node.template ptr<leaf_type*>()};
    return unodb::detail::compare(leaf->get_key_view(), akey.get_key_view());
  }
}
UNODB_DETAIL_RESTORE_MSVC_WARNINGS()
UNODB_DETAIL_RESTORE_GCC_WARNINGS()

///
/// OLC scan implementation
///

#ifdef UNODB_DETAIL_WITH_STATS

UNODB_DETAIL_DISABLE_GCC_WARNING("-Wsuggest-attribute=cold")

template <typename Key, typename Value, typename HeapTag>
void olc_db<Key, Value, HeapTag>::increase_memory_use(
    std::size_t delta) noexcept {
  UNODB_DETAIL_ASSERT(delta > 0);

  current_memory_use.fetch_add(delta, std::memory_order_relaxed);
}

UNODB_DETAIL_RESTORE_GCC_WARNINGS()

template <typename Key, typename Value, typename HeapTag>
void olc_db<Key, Value, HeapTag>::decrease_memory_use(
    std::size_t delta) noexcept {
  UNODB_DETAIL_ASSERT(delta > 0);
  UNODB_DETAIL_ASSERT(delta <=
                      current_memory_use.load(std::memory_order_relaxed));

  current_memory_use.fetch_sub(delta, std::memory_order_relaxed);
}

template <typename Key, typename Value, typename HeapTag>
template <class INode>
constexpr void olc_db<Key, Value, HeapTag>::increment_inode_count() noexcept {
  static_assert(
      detail::olc_inode_defs<Key, Value, HeapTag>::template is_inode<INode>());

  node_counts[as_i<INode::type>].fetch_add(1, std::memory_order_relaxed);
  increase_memory_use(sizeof(INode));
}

template <typename Key, typename Value, typename HeapTag>
template <class INode>
constexpr void olc_db<Key, Value, HeapTag>::decrement_inode_count() noexcept {
  static_assert(
      detail::olc_inode_defs<Key, Value, HeapTag>::template is_inode<INode>());

  const auto old_inode_count UNODB_DETAIL_USED_IN_DEBUG =
      node_counts[as_i<INode::type>].fetch_sub(1, std::memory_order_relaxed);
  UNODB_DETAIL_ASSERT(old_inode_count > 0);

  decrease_memory_use(sizeof(INode));
}

template <typename Key, typename Value, typename HeapTag>
template <node_type NodeType>
constexpr void olc_db<Key, Value, HeapTag>::account_growing_inode() noexcept {
  static_assert(NodeType != node_type::LEAF);

  // NOLINTNEXTLINE(google-readability-casting)
  growing_inode_counts[internal_as_i<NodeType>].fetch_add(
      1, std::memory_order_relaxed);
}

template <typename Key, typename Value, typename HeapTag>
template <node_type NodeType>
constexpr void olc_db<Key, Value, HeapTag>::account_shrinking_inode() noexcept {
  static_assert(NodeType != node_type::LEAF);

  shrinking_inode_counts[internal_as_i<NodeType>].fetch_add(
      1, std::memory_order_relaxed);
}

#endif  // UNODB_DETAIL_WITH_STATS

template <typename Key, typename Value, typename HeapTag>
void olc_db<Key, Value, HeapTag>::dump(std::ostream& os) const {
#ifdef UNODB_DETAIL_WITH_STATS
  os << "olc_db dump, current memory use = " << get_current_memory_use()
     << '\n';
#else
  os << "olc_db dump\n";
#endif  // UNODB_DETAIL_WITH_STATS
  art_policy::dump_node(os, root.load());
}

// LCOV_EXCL_START
template <typename Key, typename Value, typename HeapTag>
void olc_db<Key, Value, HeapTag>::dump() const {
  dump(std::cerr);
}
// LCOV_EXCL_STOP

template <typename Key, typename Value, typename HeapTag>
UNODB_DETAIL_DISABLE_MSVC_WARNING(26440)
void olc_db<Key, Value, HeapTag>::collapse_i4(
    detail::olc_node_ptr i4_node, std::uint8_t del_ci,
    in_critical_section<detail::olc_node_ptr>* slot,
    optimistic_lock::write_guard& guard,
    [[maybe_unused]] const optimistic_lock::write_guard& remaining_guard) {
  auto* const i4{i4_node.template ptr<inode_4*>()};
  UNODB_DETAIL_ASSERT(i4->can_collapse(del_ci));
  i4->remove_child_entry(del_ci);
  const auto rem_iter = i4->begin();
  const auto rem = i4->get_child(0);
  UNODB_DETAIL_ASSERT(rem.type() != node_type::LEAF);
  UNODB_DETAIL_ASSERT(remaining_guard.guards(node_ptr_lock(rem)));
  rem.template ptr<inode_type*>()->get_key_prefix().prepend(
      i4->get_key_prefix(), rem_iter.key_byte);
  if (slot != nullptr)
    *slot = rem;
  else
    root = rem;
  guard.unlock_and_obsolete();
  {
    const auto r{
        art_policy::template make_db_inode_reclaimable_ptr<inode_4>(i4, *this)};
  }
#ifdef UNODB_DETAIL_WITH_STATS
  account_shrinking_inode<node_type::I4>();
#endif
}
UNODB_DETAIL_RESTORE_MSVC_WARNINGS()

template <typename Key, typename Value, typename HeapTag>
bool olc_db<Key, Value, HeapTag>::try_write_lock_i4_survivor(
    inode_4& i4, std::uint8_t child_to_delete,
    optimistic_lock::write_guard& guard) noexcept {
  UNODB_DETAIL_ASSERT(lock(i4).is_write_locked());
  UNODB_DETAIL_ASSERT(i4.is_min_size());
  const std::uint8_t child_to_leave =
      inode_4::other_child_index(child_to_delete);
  if constexpr (art_policy::can_eliminate_leaf) {
    UNODB_DETAIL_ASSERT(!i4.is_value_in_slot(child_to_leave));
  }
  const auto child{i4.get_child(child_to_leave)};
  if (child.type() == node_type::LEAF) return true;
  auto critical_section = node_ptr_lock(child).try_read_lock_no_wait();
  if (UNODB_DETAIL_UNLIKELY(critical_section.must_restart())) return false;
  guard = optimistic_lock::write_guard{std::move(critical_section)};
  return !guard.must_restart();
}

template <typename Key, typename Value, typename HeapTag>
typename olc_db<Key, Value, HeapTag>::try_update_result_type
olc_db<Key, Value, HeapTag>::try_chain_cut(
    detail::olc_node_ptr chain_bottom, detail::olc_node_ptr leaf_ptr,
    optimistic_lock::write_guard parent_guard,
    optimistic_lock::write_guard chain_bottom_guard,
    optimistic_lock::write_guard leaf_guard, remove_stack_type& stk,
    std::size_t stk_n) {
  [[maybe_unused]] const auto* const leaf =
      [&]() noexcept -> const detail::olc_leaf_type<Key, Value>* {
    if constexpr (art_policy::can_eliminate_leaf)
      return nullptr;
    else
      return leaf_ptr.template ptr<detail::olc_leaf_type<Key, Value>*>();
  }();
  // Atomic Chain Cut — remove leaf under a single-child chain I4.
  // Parameters are self-documenting; chain_bottom is NOT on the stack.
  //
  // Stack entry semantics (same as iterator):
  //   stk[i].key_byte = dispatch byte used FROM stk[i] to stk[i+1]
  // ============================================================

  // --- Identify chain_top ---
  std::size_t chain_top = stk_n;  // = no chain on stack
  if (stk_n > 0) {
    const auto& top_e = stk[stk_n - 1];
    if (top_e.node.type() == node_type::I4 &&
        top_e.node.template ptr<inode_type*>()->get_children_count() == 1) {
      chain_top = stk_n - 1;
      while (chain_top > 0) {
        const auto& e = stk[chain_top - 1];
        if (e.node.type() != node_type::I4) break;
        if (e.node.template ptr<inode_type*>()->get_children_count() != 1)
          break;
        --chain_top;
      }
    }
  }

  // --- Step 2: Lock the chain bottom-up ---
  boost::container::small_vector<optimistic_lock::write_guard, 16> chain_guards;
  std::size_t cut_level = stk_n;
  optimistic_lock::write_guard cpp_guard;

  if (stk_n > 0 && chain_top < stk_n) {
    chain_guards.push_back(std::move(parent_guard));
    cut_level = stk_n - 1;
    detail::sync(detail::sync_between_chain_locks);

    for (std::size_t i = stk_n - 2; i + 1 > chain_top && i < stk_n; --i) {
      const auto& entry = stk[i];
      // A node whose version moved since the downward pass fails the upgrade.
      // It and the chain nodes above it are left to Step 3, which checks that
      // each still leads to the node below it before locking it.
      optimistic_lock::write_guard wg{
          node_ptr_lock(entry.node).rehydrate_read_lock(entry.version)};
      if (UNODB_DETAIL_UNLIKELY(wg.must_restart())) break;
      chain_guards.push_back(std::move(wg));
      cut_level = i;
    }
  } else {
    // No chain: the leaf's parent is the cut-point parent.
    cpp_guard = std::move(parent_guard);
  }

  detail::sync(detail::sync_after_chain_locked);

  // Write-lock the root pointer if it still points to stk[0].  The descent
  // read that link only at stk[0]'s descent version, which a prefix split of
  // stk[0] moves without obsoleting it, while it installs a new root above.
  const auto lock_root_pointer_to_stk0 =
      [this, &stk]() noexcept -> optimistic_lock::write_guard {
    auto rcs = root_pointer_lock.try_read_lock();
    if (UNODB_DETAIL_UNLIKELY(rcs.must_restart())) return {};
    // The upgrade below fails if the root pointer was written since this read.
    if (UNODB_DETAIL_UNLIKELY(root.load() != stk[0].node)) return {};
    return optimistic_lock::write_guard{std::move(rcs)};
  };

  // --- Step 3: Acquire the cut_point_parent ---
  if (chain_top < stk_n) {
    for (;;) {
      if (cut_level == 0) {
        cpp_guard = lock_root_pointer_to_stk0();
        if (UNODB_DETAIL_UNLIKELY(cpp_guard.must_restart())) return {};
        break;
      }
      const auto& pe = stk[cut_level - 1];
      auto rcs = node_ptr_lock(pe.node).rehydrate_read_lock(pe.version);
      if (!rcs.check()) {
        rcs = node_ptr_lock(pe.node).try_read_lock();
        if (UNODB_DETAIL_UNLIKELY(rcs.must_restart())) return {};
      }
      auto* const pi{pe.node.template ptr<inode_type*>()};
      const auto ptype = pe.node.type();
      const auto pcount = pi->get_children_count();
      const auto [pci, pcp]{pi->find_child(ptype, stk[cut_level - 1].key_byte)};
      if (UNODB_DETAIL_UNLIKELY(!rcs.check())) continue;
      if (pcp == nullptr || pcp->load() != stk[cut_level].node)
        return {};  // Child gone, restart.

      // Case B: pe is a one-child I4 that still leads to stk[cut_level]: a
      // chain node that Step 2 did not lock, whether or not its version moved,
      // or a node that a concurrent remove left with one child.  Extend the
      // chain by locking it.
      if (ptype == node_type::I4 && pcount == 1) {
        optimistic_lock::write_guard wg{std::move(rcs)};
        if (UNODB_DETAIL_UNLIKELY(wg.must_restart())) continue;
        chain_guards.push_back(std::move(wg));
        --cut_level;
        continue;
      }
      cpp_guard = optimistic_lock::write_guard{std::move(rcs)};
      if (UNODB_DETAIL_UNLIKELY(cpp_guard.must_restart())) continue;
      break;
    }
  }

  // --- Step 4.1: Pre-acquire survivor and grandparent if CPP is replaced ---
  const bool cpp_is_root =
      (cut_level == 0) || (chain_top >= stk_n && stk_n == 0);
  const std::size_t cpp_idx = cpp_is_root ? 0 : (cut_level - 1);

  // The chain's child index in the cut-point parent, looked up under
  // cpp_guard: a concurrent insert or remove there may have shifted it since
  // the downward pass.  A root cut does not use it.
  const std::uint8_t del_ci = [&]() noexcept -> std::uint8_t {
    if (cpp_is_root) return 0;
    const auto& cpe = stk[cpp_idx];
    const auto [ci, child] = cpe.node.template ptr<inode_type*>()->find_child(
        cpe.node.type(), cpe.key_byte);
    // cpp_guard locks the version under which that node's link was checked,
    // so the key byte still leads to it.
    UNODB_DETAIL_ASSERT(child != nullptr);
    UNODB_DETAIL_ASSERT(
        child->load() ==
        (cut_level < stk_n ? stk[cut_level].node : chain_bottom));
    return ci;
  }();

  // Whether Step 4.2 replaces the cut-point parent in its own parent, after a
  // shrink or an I4 collapse, instead of just removing the chain's entry.
  bool replaces_cpp = false;
  optimistic_lock::write_guard gp_guard;
  optimistic_lock::write_guard remaining_guard;

  if (!cpp_is_root) {
    const auto& cpe = stk[cpp_idx];
    UNODB_DETAIL_DISABLE_MSVC_WARNING(26462)
    auto* const cpi{cpe.node.template ptr<inode_type*>()};
    UNODB_DETAIL_RESTORE_MSVC_WARNINGS()
    const auto cpt = cpe.node.type();
    const auto cpc = cpi->get_children_count();

    const bool needs_shrink =
        (cpt == node_type::I4 && cpc <= 2) ||
        (cpt == node_type::I16 &&
         cpc == detail::basic_inode_16<art_policy>::min_size) ||
        (cpt == node_type::I48 &&
         cpc == detail::basic_inode_48<art_policy>::min_size) ||
        (cpt == node_type::I256 &&
         cpc == detail::basic_inode_256<art_policy>::min_size);
    const bool cut_point_i4_collapses =
        needs_shrink && cpt == node_type::I4 &&
        cpe.node.template ptr<inode_4*>()->can_collapse(del_ci);

    // An I4 collapse prepends the I4's prefix to a remaining inode's prefix,
    // so lock that inode before the point of no return.  Lock it before the
    // grandparent: a chain cut whose chain top it is waits in Step 3 for the
    // cut-point parent and rereads it at its current version, but checks the
    // grandparent in Step 4.1 against its descent, so this cut's restart must
    // not move the grandparent.  A chain cut that has it as its own cut-point
    // parent and replaces it restarts regardless, as this cut's lock on the
    // cut-point parent has already moved that cut's grandparent.
    //
    // Every Step 4.1 restart releases the survivor, then the chain,
    // chain_bottom included, before the cut-point parent, which cpp_guard's
    // destructor releases, so that a chain-top holder, once it gets the
    // cut-point parent, finds this cut's chain top unlocked.
    const auto release_chain_and_restart =
        [&remaining_guard, &chain_guards,
         &chain_bottom_guard]() noexcept -> try_update_result_type {
      remaining_guard = {};
      chain_guards.clear();
      chain_bottom_guard.unlock();
      return {};
    };
    if (cut_point_i4_collapses &&
        UNODB_DETAIL_UNLIKELY(!try_write_lock_i4_survivor(
            *cpe.node.template ptr<inode_4*>(), del_ci, remaining_guard)))
      return release_chain_and_restart();

    // Only a replacement writes the grandparent's slot, or the root.
    replaces_cpp =
        needs_shrink && (cpt != node_type::I4 || cut_point_i4_collapses);
    if (replaces_cpp) {
      if (cpp_idx >= 1) {
        const auto& gpe = stk[cpp_idx - 1];
        auto gp_rcs = node_ptr_lock(gpe.node).rehydrate_read_lock(gpe.version);
        if (UNODB_DETAIL_UNLIKELY(!gp_rcs.check()))
          return release_chain_and_restart();
        gp_guard = optimistic_lock::write_guard{std::move(gp_rcs)};
        if (UNODB_DETAIL_UNLIKELY(gp_guard.must_restart()))
          return release_chain_and_restart();
      } else {
        gp_guard = lock_root_pointer_to_stk0();
        if (UNODB_DETAIL_UNLIKELY(gp_guard.must_restart()))
          return release_chain_and_restart();
      }
    }
  }

  // A replacement writes the grandparent's slot or the root, so it must hold
  // that lock, whichever node type the cut-point parent has.
  UNODB_DETAIL_ASSERT(!replaces_cpp ||
                      gp_guard.guards(cpp_idx >= 1
                                          ? node_ptr_lock(stk[cpp_idx - 1].node)
                                          : root_pointer_lock));

  // --- Step 4.2: Point of no return — cut and shrink ---
  if (cpp_is_root) {
    root = detail::olc_node_ptr{nullptr};
  } else {
    const auto& cpe = stk[cpp_idx];
    auto* const cpi{cpe.node.template ptr<inode_type*>()};
    const auto cpt = cpe.node.type();

    if (!replaces_cpp) {
      cpi->remove_child_entry(cpt, del_ci);
    } else if (cpt == node_type::I4) {
      auto* slot = (cpp_idx >= 1) ? cpe.slot : nullptr;
      collapse_i4(cpe.node, del_ci, slot, cpp_guard, remaining_guard);
    } else {
      // I16/I48/I256 shrink via shrink constructors.
      UNODB_DETAIL_DISABLE_MSVC_WARNING(26815)
      detail::olc_node_ptr replacement{};
      if (cpt == node_type::I16) {
        auto* const src = cpe.node.template ptr<inode_16*>();
        auto s{inode_4::create(*this, *src)};
        s->init(*this, *src, cpp_guard, del_ci, chain_bottom_guard);
        replacement = detail::olc_node_ptr{s.release(), node_type::I4};
      } else if (cpt == node_type::I48) {
        auto* const src = cpe.node.template ptr<inode_48*>();
        auto s{inode_16::create(*this, *src)};
        s->init(*this, *src, cpp_guard, del_ci, chain_bottom_guard);
        replacement = detail::olc_node_ptr{s.release(), node_type::I16};
      } else {
        UNODB_DETAIL_ASSERT(cpt == node_type::I256);
        auto* const src = cpe.node.template ptr<inode_256*>();
        auto s{inode_48::create(*this, *src)};
        s->init(*this, *src, cpp_guard, del_ci, chain_bottom_guard);
        replacement = detail::olc_node_ptr{s.release(), node_type::I48};
      }
      UNODB_DETAIL_RESTORE_MSVC_WARNINGS()
      if (cpp_idx >= 1)
        *cpe.slot = replacement;
      else
        root = replacement;
#ifdef UNODB_DETAIL_WITH_STATS
      if (cpt == node_type::I16)
        account_shrinking_inode<node_type::I16>();
      else if (cpt == node_type::I48)
        account_shrinking_inode<node_type::I48>();
      else
        account_shrinking_inode<node_type::I256>();
#endif
    }
  }

  // --- Step 4.4: Reclaim leaf and chain nodes ---
  if constexpr (!art_policy::can_eliminate_leaf) {
    leaf_guard.unlock_and_obsolete();
    auto* const mutable_leaf{
        leaf_ptr.template ptr<detail::olc_leaf_type<Key, Value>*>()};
    const auto r{art_policy::reclaim_leaf_on_scope_exit(mutable_leaf, *this)};
  }

  // chain_bottom_guard may have been consumed by init() in the shrink path.
  // must_restart() returns true when the guard is inactive (no lock).
  if (!chain_bottom_guard.must_restart()) {
    chain_bottom_guard.unlock_and_obsolete();
  }
  UNODB_DETAIL_DISABLE_MSVC_WARNING(26815) {
    const auto r{art_policy::template make_db_inode_reclaimable_ptr<inode_4>(
        chain_bottom.template ptr<inode_4*>(), *this)};
  }
#ifdef UNODB_DETAIL_WITH_STATS
  account_shrinking_inode<node_type::I4>();
#endif

  for (std::size_t gi = 0; gi < chain_guards.size(); ++gi) {
    const std::size_t si = (stk_n - 1) - gi;
    chain_guards[gi].unlock_and_obsolete();
    {
      const auto r{art_policy::template make_db_inode_reclaimable_ptr<inode_4>(
          stk[si].node.template ptr<inode_4*>(), *this)};
    }
#ifdef UNODB_DETAIL_WITH_STATS
    account_shrinking_inode<node_type::I4>();
#endif
  }
  UNODB_DETAIL_RESTORE_MSVC_WARNINGS()

  return true;
}
}  // namespace unodb

// ─── olc_db::bulk_load ───────────────────────────────────────────────────────

namespace unodb {

template <typename Key, typename Value, typename HeapTag>
template <typename Fork, typename RandomIt>
void olc_db<Key, Value, HeapTag>::bulk_load(Fork&& fork, std::size_t max_tasks,
                                            RandomIt first, RandomIt last) {
  UNODB_DETAIL_QSBR_ASSERT(
      qsbr_state::single_thread_mode(qsbr::instance().get_state()));

  if (!empty()) {
    throw std::invalid_argument("bulk_load requires empty tree");
  }
  if (first == last) return;
  try {
    detail::bulk_load_impl(*this, std::forward<Fork>(fork), max_tasks, first,
                           last);
  } catch (...) {
    clear();
    throw;
  }
}

}  // namespace unodb

#include "art_bulk_load_detail.hpp"

#endif  // UNODB_DETAIL_OLC_ART_HPP
