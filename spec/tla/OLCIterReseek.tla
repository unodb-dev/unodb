---------------------------- MODULE OLCIterReseek -------------------------
\* Stage 15: an OLC iterator's next() re-seeking after a failed step.
\*
\* For key_view keys without a heap, the iterator's current key is its own
\* keybuf_.  try_next() pops and pushes keybuf_ bytes as it walks to the next
\* entry, before checks that can still fail: it pops the bytes of every level
\* it leaves, pushes the next child's dispatch byte, and the left-most descent
\* below pushes each level's bytes (olc_art.hpp, iterator::try_next() and
\* try_left_most_traversal()).  Every push follows a check() of the read it
\* pushes (push() is called only after one), so a pushed byte was valid
\* when pushed; a later check of the same step can still fail and leave it
\* outdated.  next() then
\* re-seeks to "the current key" and steps again.  Before "Re-seek a failed
\* OLC scan step to a copy of the current key" that key was a view of
\* keybuf_, so it re-sought to whatever the failed step left there.  With
\* SaveCopy it re-seeks to a copy saved before the step (save_reseek_key()).
\*
\* Tree: keys are two bytes.  The root dispatches on byte 1 to one inner node
\* per byte-1 value, which dispatches on byte 2 to a leaf.  Stable keys are
\* present throughout.  One writer inserts or removes one volatile key V once.
\* It write-locks V's inner node, or the root if V is the only key with its
\* first byte, since then the root gains or loses a child.
\*
\* One next() (or, with Fwd = FALSE, prior()) from cur0.  Its step, for
\* next():
\*   inner: read the next byte after cur's in cur's inner node, check the
\*          node.  Found: push it, check again (get_child), done.  Not found:
\*          pop to the root, and check the node again (try_read_unlock).
\*   root:  read the root's next first byte, check, push it, then descend
\*          left-most: read-lock that inner node, read its smallest byte,
\*          push it, check, done.
\* A failed check sends next() to re-seek: the first key >= the re-seek key.
\* If that key is the re-seek key itself, next() steps again from it,
\* otherwise it returns it.  The re-seek itself is atomic here: try_seek's
\* own descent is covered by Stage 13.
\*
\* Safety, for the key e that the call returns (END at the end), with
\* "after" in the scan's direction:
\*   Monotonic:     e is after cur0
\*   NoSkipStable:  e is not after any stable key that is after cur0
\*
\* The re-seek is atomic here, so this model does not show that the pre-fix
\* view aliased keybuf_ while try_seek() cleared and refilled it
\* (invalidate()); either way the re-seek key was not the current key.
\* Key prefixes inside inodes are abstracted away: each level pushes one
\* byte, as a dispatch byte with an empty prefix would.  Fwd = FALSE models
\* prior(): try_prior() and try_right_most_traversal() make the same
\* keybuf_ edits before the same checks, with inode->prior() for next() and
\* last() for begin(), and prior() re-seeks with fwd = false.
\*
\* Not modeled, as lifetime defects rather than orderings: heap mode, whose
\* re-seek key was extracted into a key_encoder that died before the re-seek
\* read it, and a step that grows keybuf_ past its buffer, which left the
\* old view pointing into freed memory.  test_art_concurrency.cpp's
\* OLCIteratorStepRestart and OLCIteratorStepRestartHeap tests (17e3adbb)
\* drive those steps deterministically, and the ASan build runs them.
\*
\* OLCIterReseek.cfg and OLCIterReseek_Prior.cfg pass with SaveCopy.
\* OLCIterReseek_BugDemo.cfg and OLCIterReseek_Prior_BugDemo.cfg drop
\* it: next() SHOULD violate Monotonic, and prior() NoSkipStable.

EXTENDS Integers, Sequences, FiniteSets

CONSTANTS
    SaveCopy,   \* re-seek to a copy of the current key
    MaxWrites,  \* how many times the writer toggles V
    Fwd         \* TRUE: next(); FALSE: prior()

\* V = <<0, 1>> shares an inner node with <<0, 0>> and <<0, 2>>; V = <<2, 0>>
\* shares one with <<2, 1>>; V = <<1, 0>> is the only key with its
\* first byte, so its insert or remove writes the root.
Bytes == {0, 1, 2}
Stable == {<<0, 0>>, <<0, 2>>, <<2, 1>>}
Volatile == {<<0, 1>>, <<1, 0>>, <<2, 0>>}

NONE == -1
ROOT == -2   \* w_node value for the root
\* end(): after every key for next(), before every key for prior().
END == IF Fwd THEN <<3>> ELSE <<-2>>

VARIABLES
    present,    \* set of present keys
    rver,       \* root version
    nver,       \* [Bytes -> version] of each inner node
    V,          \* the volatile key
    wpc,        \* "idle" | "write" | "unlock" | "done"
    w_count,    \* writes so far
    w_node,     \* ROOT or the first byte of V's inner node

    cur0,       \* where next() started
    cur,        \* the key the step starts from
    ipc,
    it_rv,      \* root version the iterator's stack holds
    it_nv,      \* cur's inner node version the stack holds
    lm_v,       \* version of the inner node the left-most descent locked
    rb,         \* byte the step read
    nb1,        \* next first byte the step read at the root
    keybuf,     \* keybuf_
    saved,      \* the copy save_reseek_key() made
    e           \* the key next() returned

vars == <<present, rver, nver, V, wpc, w_count, w_node, cur0, cur, ipc, it_rv, it_nv,
          lm_v, rb, nb1, keybuf, saved, e>>
wv == <<present, rver, nver, V, wpc, w_count, w_node>>

Even(v) == v % 2 = 0

\* Lexicographic order; a one-byte prefix sorts before its extensions.
Lt(x, y) ==
    \/ x[1] < y[1]
    \/ x[1] = y[1] /\ Len(x) < Len(y)
    \/ x[1] = y[1] /\ Len(x) = 2 /\ Len(y) = 2 /\ x[2] < y[2]

Min(S) == CHOOSE k \in S : \A j \in S : ~Lt(j, k)
Max(S) == CHOOSE k \in S : \A j \in S : ~Lt(k, j)

\* "x comes after y" in the scan's direction.
After(x, y) == IF Fwd THEN Lt(y, x) ELSE Lt(x, y)

Pick(S) == IF Fwd THEN CHOOSE x \in S : \A y \in S : x <= y
           ELSE CHOOSE x \in S : \A y \in S : x >= y

InNode(a) == {k \in present : k[1] = a}
\* inode->next() / prior(): the next child's byte in the scan's direction.
NextByte(a, b) ==
    LET S == {k[2] : k \in {j \in InNode(a) : IF Fwd THEN j[2] > b ELSE j[2] < b}}
    IN IF S = {} THEN NONE ELSE Pick(S)
NextFirst(a) ==
    LET S == {k[1] : k \in {j \in present : IF Fwd THEN j[1] > a ELSE j[1] < a}}
    IN IF S = {} THEN NONE ELSE Pick(S)
\* begin() for the left-most descent, last() for the right-most.
MinByte(a) == Pick({k[2] : k \in InNode(a)})

-----------------------------------------------------------------------------
Init ==
    /\ V \in Volatile
    /\ present \in {Stable, Stable \cup {V}}
    /\ rver = 0 /\ nver = [a \in Bytes |-> 0]
    /\ wpc = "idle" /\ w_count = 0
    /\ w_node = IF \E k \in Stable : k[1] = V[1] THEN V[1] ELSE ROOT
    /\ cur0 \in Stable /\ cur = cur0
    /\ ipc = "save" /\ it_rv = 0 /\ it_nv = 0 /\ lm_v = 0
    /\ rb = NONE /\ nb1 = NONE
    /\ keybuf = cur0 /\ saved = cur0 /\ e = <<-1>>

-----------------------------------------------------------------------------
\* WRITER: lock, toggle V, unlock.

WLock ==
    /\ wpc = "idle" /\ w_count < MaxWrites
    /\ IF w_node = ROOT THEN rver' = rver + 1 /\ UNCHANGED nver
       ELSE nver' = [nver EXCEPT ![w_node] = @ + 1] /\ UNCHANGED rver
    /\ wpc' = "write"
    /\ UNCHANGED <<present, V, w_count, w_node>>

WWrite ==
    /\ wpc = "write"
    /\ present' = IF V \in present THEN present \ {V} ELSE present \cup {V}
    /\ wpc' = "unlock"
    /\ UNCHANGED <<rver, nver, V, w_count, w_node>>

WUnlock ==
    /\ wpc = "unlock"
    /\ IF w_node = ROOT THEN rver' = rver + 1 /\ UNCHANGED nver
       ELSE nver' = [nver EXCEPT ![w_node] = @ + 1] /\ UNCHANGED rver
    /\ w_count' = w_count + 1
    /\ wpc' = IF w_count' < MaxWrites THEN "idle" ELSE "done"
    /\ UNCHANGED <<present, V, w_node>>

Writer == (WLock \/ WWrite \/ WUnlock) /\ UNCHANGED <<cur0, cur, ipc, it_rv,
              it_nv, lm_v, rb, nb1, keybuf, saved, e>>

-----------------------------------------------------------------------------
\* ITERATOR

Fail == ipc' = "reseek"

ISave ==
    /\ ipc = "save"
    /\ saved' = keybuf
    /\ ipc' = "inner_read"
    /\ UNCHANGED <<cur0, cur, it_rv, it_nv, lm_v, rb, nb1, keybuf, e>>

\* inode->next() on cur's inner node, rehydrated at the stack's version.
IInnerRead ==
    /\ ipc = "inner_read"
    /\ rb' = NextByte(cur[1], cur[2])
    /\ ipc' = "inner_check"
    /\ UNCHANGED <<cur0, cur, it_rv, it_nv, lm_v, nb1, keybuf, saved, e>>

\* check(); then pop() and either push(e2) or, with no next child, pop to
\* the root.
IInnerCheck ==
    /\ ipc = "inner_check"
    /\ IF nver[cur[1]] # it_nv
       THEN Fail /\ UNCHANGED keybuf
       ELSE IF rb = NONE
       THEN keybuf' = <<cur[1]>> /\ ipc' = "inner_unlock"
       ELSE keybuf' = <<cur[1], rb>> /\ ipc' = "inner_check2"
    /\ UNCHANGED <<cur0, cur, it_rv, it_nv, lm_v, rb, nb1, saved, e>>

\* No next child: after pop(), try_read_unlock() checks the node again.  A
\* failure re-seeks, with keybuf_ already popped to the root's byte.
IInnerUnlock ==
    /\ ipc = "inner_unlock"
    /\ IF nver[cur[1]] # it_nv THEN Fail ELSE ipc' = "root_read"
    /\ UNCHANGED <<cur0, cur, it_rv, it_nv, lm_v, rb, nb1, keybuf, saved, e>>

\* get_child()'s check(), push_leaf and the unlock check: done.
IInnerCheck2 ==
    /\ ipc = "inner_check2"
    /\ IF nver[cur[1]] # it_nv THEN Fail /\ UNCHANGED e
       ELSE e' = <<cur[1], rb>> /\ ipc' = "done"
    /\ UNCHANGED <<cur0, cur, it_rv, it_nv, lm_v, rb, nb1, keybuf, saved>>

\* At the root: rehydrate it, read its next child, check.  None: pop the
\* root, and the stack is empty (end()).  Else pop and push(e2).
IRootRead ==
    /\ ipc = "root_read"
    /\ nb1' = NextFirst(cur[1])
    /\ ipc' = "root_check"
    /\ UNCHANGED <<cur0, cur, it_rv, it_nv, lm_v, rb, keybuf, saved, e>>

IRootCheck ==
    /\ ipc = "root_check"
    /\ IF rver # it_rv THEN Fail /\ UNCHANGED <<keybuf, e>>
       ELSE IF nb1 = NONE
       THEN e' = END /\ keybuf' = <<>> /\ ipc' = "done"
       ELSE keybuf' = <<nb1>> /\ ipc' = "root_check2" /\ UNCHANGED e
    /\ UNCHANGED <<cur0, cur, it_rv, it_nv, lm_v, rb, nb1, saved>>

\* get_child()'s check() at the root.
IRootCheck2 ==
    /\ ipc = "root_check2"
    /\ IF rver # it_rv THEN Fail ELSE ipc' = "lm_lock"
    /\ UNCHANGED <<cur0, cur, it_rv, it_nv, lm_v, rb, nb1, keybuf, saved, e>>

\* try_left_most_traversal() (right-most for prior()): read-lock the inner node (waits while it is
\* locked), then try_read_unlock() the root.
ILmLock ==
    /\ ipc = "lm_lock"
    /\ Even(nver[nb1])
    /\ lm_v' = nver[nb1]
    /\ ipc' = IF rver # it_rv THEN "reseek" ELSE "lm_read"
    /\ UNCHANGED <<cur0, cur, it_rv, it_nv, rb, nb1, keybuf, saved, e>>

\* begin(), then check().  An inner node that a remove emptied fails it.
ILmRead ==
    /\ ipc = "lm_read"
    /\ rb' = IF InNode(nb1) = {} THEN NONE ELSE MinByte(nb1)
    /\ ipc' = "lm_check"
    /\ UNCHANGED <<cur0, cur, it_rv, it_nv, lm_v, nb1, keybuf, saved, e>>

ILmCheck ==
    /\ ipc = "lm_check"
    /\ IF nver[nb1] # lm_v \/ rb = NONE
       THEN Fail /\ UNCHANGED keybuf
       ELSE keybuf' = <<nb1, rb>> /\ ipc' = "lm_check2"
    /\ UNCHANGED <<cur0, cur, it_rv, it_nv, lm_v, rb, nb1, saved, e>>

\* push(t), then get_child()'s check(), push_leaf and the unlock check.
ILmCheck2 ==
    /\ ipc = "lm_check2"
    /\ IF nver[nb1] # lm_v THEN Fail /\ UNCHANGED e
       ELSE e' = <<nb1, rb>> /\ ipc' = "done"
    /\ UNCHANGED <<cur0, cur, it_rv, it_nv, lm_v, rb, nb1, keybuf, saved>>

\* try_seek(akey, match, true): waits out the writer, then finds the first
\* key >= akey (fwd) or the last key <= akey (prior).  A match steps again
\* from it, from a fresh stack.
IReseek ==
    /\ ipc = "reseek"
    /\ wpc \in {"idle", "done"}   \* try_seek retries until no write is in flight
    /\ LET akey == IF SaveCopy THEN saved ELSE keybuf
           ge == {k \in present : ~After(akey, k)}
       IN IF ge = {} THEN e' = END /\ ipc' = "done"
                          /\ UNCHANGED <<cur, it_rv, it_nv, keybuf, saved>>
          ELSE LET f == IF Fwd THEN Min(ge) ELSE Max(ge) IN
               IF f = akey
               THEN /\ cur' = f /\ keybuf' = f /\ saved' = f
                    /\ it_rv' = rver /\ it_nv' = nver[f[1]]
                    /\ ipc' = "inner_read" /\ UNCHANGED e
               ELSE /\ e' = f /\ ipc' = "done"
                    /\ UNCHANGED <<cur, it_rv, it_nv, keybuf, saved>>
    /\ UNCHANGED <<cur0, lm_v, rb, nb1>>

\* Both finished.  A next() that finished first waits for the writer.
IDone == ipc = "done" /\ wpc = "done" /\ UNCHANGED vars

\* A next() that finished while the writer can still run: let it run.

Iterator ==
    (ISave \/ IInnerRead \/ IInnerCheck \/ IInnerUnlock \/ IInnerCheck2 \/ IRootRead
     \/ IRootCheck \/ IRootCheck2 \/ ILmLock \/ ILmRead \/ ILmCheck
     \/ ILmCheck2 \/ IReseek)
    /\ UNCHANGED wv

Next == Writer \/ Iterator \/ IDone

Spec == Init /\ [][Next]_vars

-----------------------------------------------------------------------------
\* SAFETY

\* Reachability guard, which OLCIterReseek_Reach.cfg must violate: a step
\* fails and next() re-seeks.
ReachReseek == ipc # "reseek"

Monotonic == ipc = "done" => (e = END \/ After(e, cur0))

NoSkipStable ==
    ipc = "done" =>
        \A s \in Stable : After(s, cur0) => (e # END /\ ~After(e, s))

=============================================================================
