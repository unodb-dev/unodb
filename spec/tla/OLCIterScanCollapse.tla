------------------------ MODULE OLCIterScanCollapse ------------------------
\* Stage 17: a whole forward scan while a remove changes an inode on the
\* scan's stack.
\*
\* Tree: Root -> [A, B], A -> [L1, L2, L3], B -> [L4, L5]; keys L1 < ... < L5.
\* One remove deletes Victim, in one of the two shapes of
\* olc_db::remove_or_choose_subtree (olc_art.hpp):
\*   in place: the parent P stays live.  The remove read-unlocks Root,
\*      write-locks P (and, with leaf nodes, the victim's leaf, which it
\*      obsoletes), and basic_inode_4::remove() shifts P's later slots down.
\*      This is the path for a non-min-size P (A), and for every P with
\*      packed values: a min-size I4 of packed values is not collapsed
\*      ("don't collapse for now (D3)", the packed-value arm).
\*   collapse: with leaf nodes, a victim in the min-size I4 B.  The remove
\*      write-locks Root, then B, then the leaf (top-down, each an upgrade
\*      of the descent's read lock), obsoletes B and the leaf, and points
\*      Root's slot for B at the survivor (leave_last_child).  This is the
\*      fixed-width-key and keyed-leaf case: for key_view keys with keyless
\*      leaves (can_eliminate_key_in_leaf_v) the I4 is not collapsed either.
\* An obsoleted node is reclaimed only after the scan's QSBR epoch, so a
\* stale read of B still sees its old slots.
\*
\* Packed = TRUE models can_eliminate_leaf: each value is packed in its
\* parent's slot and has no lock, so only the inode's checks protect a
\* step.  Packed = FALSE: each key is a leaf node with its own lock.
\*
\* The scan starts positioned on L1 (begin() returned it).  Each next()
\* runs iterator::try_next() and, from a dispatch byte, the left-most
\* descent try_left_most_traversal(), with their checks:
\*   step:  the top entry: a packed value is popped unchecked; a leaf node
\*          is rehydrated and checked, popped and try_read_unlock()ed; an
\*          inode is rehydrated at its stack version and checked;
\*   inode: inode->next(ci) [read], check() [C2]; none: pop,
\*          try_read_unlock, go up; else replace the entry with the next
\*          child index, get_child() [read], check() [C3]; a packed value:
\*          push_leaf and try_read_unlock [C4], done; else descend from it;
\*   descent: check() the parent once [CP1]; then per level read-lock the
\*          child (spins while write-locked, restarts if obsolete),
\*          try_read_unlock() the parent [CP2]; a leaf node: try_read_unlock
\*          [CL], done; an inode: begin(), check() [CI], push, get_child(),
\*          check(), and the child is the next level's.
\* Merged steps: checks at one version with nothing read between them that
\* can change (C3 and C4: is_value_in_slot is a read between them, but a
\* slot's kind never changes here; a pop and its unlock check) are one
\* step, since a failure discards the stack either way.
\* A failed check re-seeks: next() calls try_seek() to the key it saved
\* before the step (Stage 15), steps again from it if it is still present,
\* else returns its successor.  The re-seek is atomic, at a moment with no
\* write lock held: try_seek's own descent is Stage 13's seek reader.
\*
\* Drop removes one check group (the bug demonstrations): "c2" is C2 and
\* the unlock check of the no-next pop that follows it; "c3" is C3 and the
\* merged C4 unlock after a packed value's push_leaf.  A skipped key needs
\* both checks of a group gone, so the demos do not isolate C2 or C3 alone.
\*
\* Safety, for the keys the scan returns in order (visited):
\*   Ordered:   strictly increasing, so no key twice
\*   NotStale:  each next() returns a key present when the call began
\*   Complete:  at the end, every key the remove never deleted was returned
\*
\* OLCIterScanCollapse.cfg (packed values) and OLCIterScanCollapse_Leaf.cfg
\* (leaf nodes) pass.  OLCIterScanCollapse_BugDemo.cfg (drop the C2 group,
\* packed values), _Leaf_BugDemo.cfg (drop the C2 group, leaf nodes) and
\* _BugDemo_C3.cfg (drop the C3 group, packed values) SHOULD violate
\* Complete: a stale slot count or child sends the scan past a key.  Each
\* *_Reach.cfg SHOULD violate its guard: a C2 restart after a shift
\* (_Reach, _Leaf_Reach; in B, _ShiftB_Reach) and, with leaf nodes, a restart with the
\* collapsed B on the stack (_Collapse_Reach).
\*
\* Not exercised: dropping CP1, CP2 or CI alone violates nothing here: one
\* writer, whose collapse an obsolete-node restart catches, and which never
\* changes a node under a descent.  Not modeled: prior() and
\* try_right_most_traversal() (the same checks in mirror image), a second
\* writer (an insert, or a re-add of the victim), a collapse of the root,
\* and the I16-to-I4 shrink.

EXTENDS Integers, Sequences

CONSTANTS
    Packed,  \* values packed in slots (no leaf locks)
    Drop,    \* "none", "c2" or "c3"
    MaxNext  \* bound on next() calls

OBSOLETE == -1
NOLOCK == -2           \* stack version of a packed value

Keys == <<"L1", "L2", "L3", "L4", "L5">>
Leaves == {"L1", "L2", "L3", "L4", "L5"}
Inodes == {"Root", "A", "B"}
Nodes == Inodes \cup Leaves
Idx(k) == CHOOSE i \in 1..5 : Keys[i] = k
ParentOf(k) == IF k \in {"L1", "L2", "L3"} THEN "A" ELSE "B"
Sibling(k) == IF k = "L4" THEN "L5" ELSE "L4"   \* in B

VARIABLES
    ver,      \* [Nodes -> version]: even unlocked, odd locked, OBSOLETE
    slot,     \* Root's two slots: "A", and "B" or B's survivor
    kids,     \* [{"A","B"} -> physical slots]; a remove shifts later ones down
    cnt,      \* [{"A","B"} -> child count]
    victim,   \* the key the remove deletes
    gone,     \* the remove has committed
    wpc,      \* "lock_root" | "lock_p" | "lock_leaf" | "commit" | "done"

    stack,    \* <<[n, ci, v]>>: the iterator's stack, root first
    ipc,
    rb,       \* the next child index the step read
    ch,       \* the child the step read
    par,      \* [n, v]: the descent's parent
    cv,       \* the version the descent read-locked the child at
    visited,  \* keys returned, in order
    present0, \* keys present when the current next() began
    calls,
    stale,    \* a next() returned a key absent when it began
    why       \* the step whose check sent the scan to re-seek (s), and
              \* whether the remove had committed at that moment (g)

vars == <<ver, slot, kids, cnt, victim, gone, wpc, stack, ipc, rb, ch, par,
          cv, visited, present0, calls, stale, why>>
wvars == <<ver, slot, kids, cnt, victim, gone, wpc>>
ivars == <<stack, ipc, rb, ch, par, cv, visited, present0, calls, stale, why>>

Even(v) == v >= 0 /\ v % 2 = 0
Present == IF gone THEN Leaves \ {victim} ELSE Leaves
Collapse == ~Packed /\ ParentOf(victim) = "B"

\* Reading an inode's slots: Root's and the live ones are current; an
\* obsolete B keeps its old slots.
Kids(n) == IF n = "Root" THEN slot ELSE kids[n]
Count(n) == IF n = "Root" THEN 2 ELSE cnt[n]
NextIdx(n, ci) == IF ci < Count(n) THEN ci + 1 ELSE 0
Pos(s, k) == CHOOSE i \in 1..Len(s) : s[i] = k

Entry(n, ci, v) == [n |-> n, ci |-> ci, v |-> v]
LeafEntry(k) == Entry(k, 0, IF Packed THEN NOLOCK ELSE ver[k])

\* The stack try_seek builds for key k in the current tree.
PathTo(k) ==
    LET r == IF ParentOf(k) = "A" THEN 1 ELSE 2
        p == slot[r]
    IN IF p \in Leaves
       THEN <<Entry("Root", r, ver["Root"]), LeafEntry(k)>>
       ELSE <<Entry("Root", r, ver["Root"]),
              Entry(p, Pos(SubSeq(Kids(p), 1, Count(p)), k), ver[p]),
              LeafEntry(k)>>

Top == stack[Len(stack)]
Pop == SubSeq(stack, 1, Len(stack) - 1)

-----------------------------------------------------------------------------
Init ==
    /\ ver = [n \in Nodes |-> 0]
    /\ slot = <<"A", "B">>
    /\ kids = [n \in {"A", "B"} |->
                 IF n = "A" THEN <<"L1", "L2", "L3">> ELSE <<"L4", "L5">>]
    /\ cnt = [n \in {"A", "B"} |-> IF n = "A" THEN 3 ELSE 2]
    /\ victim \in Leaves
    /\ gone = FALSE
    /\ wpc = "lock_root"
    /\ stack = <<Entry("Root", 1, 0), Entry("A", 1, 0),
                 Entry("L1", 0, IF Packed THEN NOLOCK ELSE 0)>>
    /\ ipc = "step" /\ rb = 0 /\ ch = "L1"
    /\ par = [n |-> "Root", v |-> 0] /\ cv = 0
    /\ visited = <<"L1">> /\ present0 = Leaves /\ calls = 1
    /\ stale = FALSE /\ why = [s |-> "none", g |-> FALSE]

-----------------------------------------------------------------------------
\* WRITER

WLock(n, next) ==
    /\ Even(ver[n])
    /\ ver' = [ver EXCEPT ![n] = @ + 1]
    /\ wpc' = next

WLockRoot == wpc = "lock_root"
             /\ (IF Collapse THEN WLock("Root", "lock_p")
                 ELSE wpc' = "lock_p" /\ UNCHANGED ver)
             /\ UNCHANGED <<slot, kids, cnt, victim, gone>>
WLockP == wpc = "lock_p"
          /\ WLock(ParentOf(victim), IF Packed THEN "commit" ELSE "lock_leaf")
          /\ UNCHANGED <<slot, kids, cnt, victim, gone>>
WLockLeaf == wpc = "lock_leaf" /\ WLock(victim, "commit")
             /\ UNCHANGED <<slot, kids, cnt, victim, gone>>

WCommit ==
    /\ wpc = "commit"
    /\ LET p == ParentOf(victim) IN
       IF Collapse
       THEN /\ slot' = [slot EXCEPT ![2] = Sibling(victim)]
            /\ ver' = [n \in Nodes |->
                         IF n \in {"B", victim} THEN OBSOLETE
                         ELSE IF n = "Root" THEN ver[n] + 1 ELSE ver[n]]
            /\ UNCHANGED <<kids, cnt>>
       ELSE LET i == Pos(kids[p], victim)
                n0 == Len(kids[p])
            IN /\ kids' = [kids EXCEPT ![p] =
                             [j \in 1..n0 |-> IF j >= i /\ j < n0
                                              THEN kids[p][j + 1]
                                              ELSE kids[p][j]]]
               /\ cnt' = [cnt EXCEPT ![p] = @ - 1]
               /\ ver' = [n \in Nodes |->
                            IF n = victim /\ ~Packed THEN OBSOLETE
                            ELSE IF n = p THEN ver[n] + 1 ELSE ver[n]]
               /\ UNCHANGED slot
    /\ gone' = TRUE /\ wpc' = "done"
    /\ UNCHANGED victim

Writer == (WLockRoot \/ WLockP \/ WLockLeaf \/ WCommit) /\ UNCHANGED ivars

-----------------------------------------------------------------------------
\* ITERATOR

Reseek(w) == ipc' = "reseek" /\ why' = [s |-> w, g |-> gone]

Valid(n, v) == ver[n] = v
Checked(c, n, v) == Drop = c \/ Valid(n, v)

\* Return key k from this next(); the following next() starts.
Deliver(k) ==
    /\ visited' = Append(visited, k)
    /\ stale' = (stale \/ k \notin present0)
    /\ present0' = Present
    /\ calls' = calls + 1
    /\ ipc' = IF calls + 1 > MaxNext THEN "done" ELSE "step"

Keep == UNCHANGED <<visited, present0, calls, stale>>

IStep ==
    /\ ipc = "step"
    /\ IF stack = <<>>
       THEN ipc' = "done" /\ UNCHANGED <<stack, why>>
       ELSE IF Top.n \in Leaves
       THEN IF ~Packed /\ ~Valid(Top.n, Top.v)
            THEN Reseek("step") /\ UNCHANGED stack
            ELSE stack' = Pop /\ ipc' = "step" /\ UNCHANGED why
       ELSE IF ~Valid(Top.n, Top.v)       \* rehydrate_read_lock + check()
       THEN Reseek("step") /\ UNCHANGED stack
       ELSE ipc' = "read_next" /\ UNCHANGED <<stack, why>>
    /\ Keep /\ UNCHANGED <<rb, ch, par, cv>>

IReadNext ==
    /\ ipc = "read_next"
    /\ rb' = NextIdx(Top.n, Top.ci)
    /\ ipc' = "c2"
    /\ Keep /\ UNCHANGED <<stack, ch, par, cv, why>>

IC2 ==
    /\ ipc = "c2"
    /\ IF ~Checked("c2", Top.n, Top.v) THEN Reseek("c2") /\ UNCHANGED stack
       ELSE IF rb = 0 THEN stack' = Pop /\ ipc' = "step" /\ UNCHANGED why
       ELSE stack' = [stack EXCEPT ![Len(stack)].ci = rb] /\ ipc' = "get_child"
            /\ UNCHANGED why
    /\ Keep /\ UNCHANGED <<rb, ch, par, cv>>

IGetChild ==
    /\ ipc = "get_child"
    /\ ch' = Kids(Top.n)[Top.ci]
    /\ ipc' = "c3"
    /\ Keep /\ UNCHANGED <<stack, rb, par, cv, why>>

\* C3, then for a packed value push_leaf and try_read_unlock [C4].
IC3 ==
    /\ ipc = "c3"
    /\ IF ~Checked("c3", Top.n, Top.v)
       THEN Reseek("c3") /\ Keep /\ UNCHANGED <<stack, par>>
       ELSE IF Packed /\ ch \in Leaves
       THEN stack' = Append(stack, LeafEntry(ch)) /\ Deliver(ch)
            /\ UNCHANGED <<par, why>>
       ELSE par' = [n |-> Top.n, v |-> Top.v] /\ ipc' = "lm_pcheck"
            /\ Keep /\ UNCHANGED <<stack, why>>
    /\ UNCHANGED <<rb, ch, cv>>

\* try_left_most_traversal's entry check of the parent [CP1].
ILmParentCheck ==
    /\ ipc = "lm_pcheck"
    /\ IF Valid(par.n, par.v) THEN ipc' = "lm_lock" /\ UNCHANGED why
       ELSE Reseek("lm_pcheck")
    /\ Keep /\ UNCHANGED <<stack, rb, ch, par, cv>>

ILmLock ==
    /\ ipc = "lm_lock"
    /\ IF ver[ch] = OBSOLETE THEN Reseek("lm_lock") /\ UNCHANGED cv
       ELSE /\ Even(ver[ch])               \* try_read_lock spins
            /\ cv' = ver[ch] /\ ipc' = "lm_punlock" /\ UNCHANGED why
    /\ Keep /\ UNCHANGED <<stack, rb, ch, par>>

\* try_read_unlock() the parent [CP2].  A leaf node: its unlock [CL],
\* done.  An inode: begin(), check [CI], push, get_child(), check; a packed
\* value is returned, a leaf node is the next level (no second CP1).
ILmParentUnlock ==
    /\ ipc = "lm_punlock"
    /\ IF ~Valid(par.n, par.v)
       THEN Reseek("lm_punlock") /\ Keep /\ UNCHANGED <<stack, ch, par>>
       ELSE IF ch \in Leaves
       THEN IF ~Valid(ch, cv)
            THEN Reseek("lm_leaf") /\ Keep /\ UNCHANGED <<stack, ch, par>>
            ELSE stack' = Append(stack, Entry(ch, 0, cv)) /\ Deliver(ch)
                 /\ UNCHANGED <<ch, par, why>>
       ELSE LET c == Kids(ch)[1] IN
            IF ~Valid(ch, cv)
            THEN Reseek("lm_inode") /\ Keep /\ UNCHANGED <<stack, ch, par>>
            ELSE IF Packed
            THEN stack' = Append(Append(stack, Entry(ch, 1, cv)), LeafEntry(c))
                 /\ Deliver(c) /\ UNCHANGED <<ch, par, why>>
            ELSE /\ stack' = Append(stack, Entry(ch, 1, cv))
                 /\ par' = [n |-> ch, v |-> cv] /\ ch' = c
                 /\ ipc' = "lm_lock"
                 /\ Keep /\ UNCHANGED why
    /\ UNCHANGED <<rb, cv>>

\* next(): try_seek() to the saved key (the last one returned), atomically,
\* with no write lock held.  Present: step again from it.  Absent: its
\* successor is the result.
IReseek ==
    /\ ipc = "reseek"
    /\ \A n \in Nodes : ver[n] = OBSOLETE \/ Even(ver[n])
    /\ LET k == visited[Len(visited)]
           after == {j \in Present : Idx(j) > Idx(k)}
       IN IF k \in Present
          THEN stack' = PathTo(k) /\ ipc' = "step" /\ Keep
          ELSE IF after = {}
          THEN stack' = <<>> /\ ipc' = "done" /\ Keep
          ELSE LET f == CHOOSE j \in after : \A x \in after : Idx(x) >= Idx(j) IN
               stack' = PathTo(f) /\ Deliver(f)
    /\ UNCHANGED <<rb, ch, par, cv, why>>

Iterator ==
    (IStep \/ IReadNext \/ IC2 \/ IGetChild \/ IC3 \/ ILmParentCheck
     \/ ILmLock \/ ILmParentUnlock \/ IReseek) /\ UNCHANGED wvars

Terminated == ipc = "done" /\ wpc = "done" /\ UNCHANGED vars

Next == Writer \/ Iterator \/ Terminated
Spec == Init /\ [][Next]_vars

-----------------------------------------------------------------------------
\* SAFETY

Ordered == \A i \in 1..(Len(visited) - 1) : Idx(visited[i]) < Idx(visited[i + 1])

NotStale == ~stale

Complete ==
    (ipc = "done" /\ wpc = "done") =>
        \A k \in Leaves \ {victim} : \E i \in 1..Len(visited) : visited[i] = k

\* Reachability guards.  Each counts a restart only if the remove had
\* committed when the check failed (why.g), not a later commit.
\* A C2 restart after a shift of the node it checks:
ReachShiftRestart ==
    ~(ipc = "reseek" /\ why.s = "c2" /\ why.g /\ ~Collapse)

\* With leaf nodes, a restart with the collapsed B on the stack or as the
\* descent's child:
ReachCollapseRestart ==
    ~(ipc = "reseek" /\ why.g /\ Collapse
      /\ ((\E i \in 1..Len(stack) : stack[i].n = "B")
          \/ (ch = "B" /\ why.s = "lm_lock")))

\* With packed values, a C2 restart after a shift of the min-size I4 B,
\* which the D3 arm removes from in place:
ReachShiftBRestart ==
    ~(ipc = "reseek" /\ why.s = "c2" /\ why.g /\ ParentOf(victim) = "B")

=============================================================================
