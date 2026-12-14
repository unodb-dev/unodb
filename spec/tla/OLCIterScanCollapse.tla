------------------------ MODULE OLCIterScanCollapse ------------------------
\* Stage 17: a whole forward scan while a remove collapses an I4 the scan's
\* stack holds.
\*
\* Tree: Root -> [A, B], A -> [L1, L2, L3], B -> [L4, L5]; keys L1 < ... < L5.
\* One remove deletes Victim.  In B, a two-child I4, it collapses B:
\* olc_db::remove_or_choose_subtree's I4 arm (olc_art.hpp) write-locks Root,
\* then B, then the victim's leaf (top-down, each an upgrade of the
\* descent's read lock), points Root's slot for B at the survivor
\* (leave_last_child), and obsoletes B and the leaf.  In A, which has three
\* children, it removes in place: A is write-locked and basic_inode_4's
\* remove shifts A's later slots down by one, and A stays live at a new
\* version.  An obsoleted node is reclaimed only after the scan's QSBR
\* epoch, so a stale read of B still sees its old children.
\*
\* Packed models olc_db<key_view, uint64_t>-style trees (can_eliminate_leaf):
\* each key's value is packed in its parent's slot and has no lock, so only
\* the checks of the inode on the stack protect a step.  With Packed = FALSE
\* each key is a leaf node with its own lock, and the remove obsoletes it.
\*
\* The scan starts positioned on L1 (begin() already returned it).  Each
\* next() runs iterator::try_next() and, from a dispatch byte, the
\* left-most descent try_left_most_traversal(), with the checks they make:
\*   step:  rehydrate the top entry at its stack version and check() it
\*          (a leaf node: check, pop, try_read_unlock; a packed value: pop);
\*   inode: read inode->next(ci); check() [C2]; none: pop, try_read_unlock,
\*          go up; else replace the entry with the next child index, read
\*          get_child(); check() [C3]; a packed value: push_leaf and
\*          try_read_unlock [C4], done; else descend left-most from it;
\*   descent: check() the parent [CP], read-lock the child (spins while it
\*          is write-locked, restarts if it is obsolete), try_read_unlock()
\*          the parent [CP], then a leaf node: try_read_unlock [CL], done;
\*          an inode: begin(), check(), get_child(), check(), and again.
\* Merged steps: a check, a pop and an unlock check of the same version
\* with no read between them are one step, since a restart discards the
\* stack.  A failed check re-seeks: next() calls try_seek() to the key it
\* saved before the step (Stage 15) and steps again from it if it is
\* still there, else returns its successor.  The re-seek is atomic here,
\* at a moment with no write lock held: try_seek's own descent is Stage
\* 13's seek reader.  Forward scans only: try_prior() and
\* try_right_most_traversal() make the same checks in mirror image.
\*
\* StepChecks = FALSE drops C2, C3, C4 and the parent checks, so a step
\* trusts what it read from the inode on its stack.
\*
\* Safety, for the keys the scan returns in order (visited):
\*   Ordered:       strictly increasing, so no key twice
\*   NotStale:      each next() returns a key present when the call began
\*   Complete:      at the end, every key the remove never deleted was
\*                  returned
\*
\* OLCIterScanCollapse.cfg (packed values) and OLCIterScanCollapse_Leaf.cfg
\* (leaf nodes) pass.  OLCIterScanCollapse_BugDemo.cfg drops StepChecks
\* with packed values and SHOULD violate NotStale or Ordered.  Each
\* *_Reach.cfg SHOULD violate ReachCollapseRestart: the scan restarts
\* while its stack holds the collapsed I4.

EXTENDS Integers, Sequences

CONSTANTS
    Packed,      \* values packed in slots (no leaf locks)
    StepChecks,  \* the inode checks of try_next and the descent
    MaxNext      \* bound on next() calls

OBSOLETE == -1
NOLOCK == -2           \* stack version of a packed value
NONE == "none"

Keys == <<"L1", "L2", "L3", "L4", "L5">>
Leaves == {"L1", "L2", "L3", "L4", "L5"}
Inodes == {"Root", "A", "B"}
Nodes == Inodes \cup Leaves
Idx(k) == CHOOSE i \in 1..5 : Keys[i] = k
ParentOf(k) == IF k \in {"L1", "L2", "L3"} THEN "A" ELSE "B"
Sibling(k) == IF k = "L4" THEN "L5" ELSE "L4"   \* in B only

VARIABLES
    ver,       \* [Nodes -> version]: even unlocked, odd locked, OBSOLETE
    slot,      \* Root's two slots: "A", and "B" or B's survivor
    aslots,    \* A's three physical slots; a remove shifts the later ones down
    acount,    \* A's child count
    victim,    \* the key the remove deletes
    gone,      \* the remove has committed
    wpc,       \* "lock_root" | "lock_p" | "lock_leaf" | "commit" | "done"

    stack,     \* <<[n, ci, v]>>: the iterator's stack, root first
    ipc,
    rb,        \* the next child index the step read
    ch,        \* the child the step read
    par,       \* [n, v]: the descent's parent
    cv,        \* the version the descent read-locked the child at
    visited,   \* keys returned, in order
    present0,  \* keys present when the current next() began
    calls,
    stale      \* a next() returned a key absent when it began

vars == <<ver, slot, aslots, acount, victim, gone, wpc, stack, ipc, rb, ch, par, cv,
          visited, present0, calls, stale>>
wvars == <<ver, slot, aslots, acount, victim, gone, wpc>>
ivars == <<stack, ipc, rb, ch, par, cv, visited, present0, calls, stale>>

Even(v) == v >= 0 /\ v % 2 = 0
Present == IF gone THEN Leaves \ {victim} ELSE Leaves
Lockable(n) == ~(Packed /\ n \in Leaves)

\* What a read of an inode's slots returns: Root's are current, A's and B's
\* never change (an obsolete one keeps its old children).
Kids(n) == CASE n = "Root" -> slot
             [] n = "A"    -> aslots
             [] n = "B"    -> <<"L4", "L5">>
Count(n) == CASE n = "Root" -> 2 [] n = "A" -> acount [] n = "B" -> 2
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
    /\ aslots = <<"L1", "L2", "L3">> /\ acount = 3
    /\ victim \in Leaves
    /\ gone = FALSE
    /\ wpc = "lock_root"
    /\ stack = <<Entry("Root", 1, 0), Entry("A", 1, 0),
                 Entry("L1", 0, IF Packed THEN NOLOCK ELSE 0)>>
    /\ ipc = "step" /\ rb = 0 /\ ch = "L1"
    /\ par = [n |-> NONE, v |-> 0] /\ cv = 0
    /\ visited = <<"L1">> /\ present0 = Leaves /\ calls = 1
    /\ stale = FALSE

-----------------------------------------------------------------------------
\* WRITER.  A victim in B (a two-child I4) collapses B: the remove
\* write-locks Root, B, and the leaf (top-down upgrades), links the
\* survivor in Root's slot (leave_last_child) and obsoletes B and the leaf.
\* A victim in A (three children, not minimum size) is removed in place:
\* remove_or_choose_subtree write-locks A and the leaf, and
\* basic_inode_4::remove() shifts A's later slots down by one; A stays live
\* at a new version.

WLock(n, next) ==
    /\ Even(ver[n])
    /\ ver' = [ver EXCEPT ![n] = @ + 1]
    /\ wpc' = next

Collapse == ParentOf(victim) = "B"

WLockRoot == wpc = "lock_root"
             /\ (IF Collapse THEN WLock("Root", "lock_p")
                 ELSE wpc' = "lock_p" /\ UNCHANGED ver)
             /\ UNCHANGED <<slot, aslots, acount, victim, gone>>
WLockP == wpc = "lock_p"
          /\ WLock(ParentOf(victim), IF Packed THEN "commit" ELSE "lock_leaf")
          /\ UNCHANGED <<slot, aslots, acount, victim, gone>>
WLockLeaf == wpc = "lock_leaf" /\ WLock(victim, "commit")
             /\ UNCHANGED <<slot, aslots, acount, victim, gone>>

WCommit ==
    /\ wpc = "commit"
    /\ IF Collapse
       THEN /\ slot' = [slot EXCEPT ![2] = Sibling(victim)]
            /\ ver' = [n \in Nodes |->
                         IF n = "B" \/ (n = victim /\ ~Packed) THEN OBSOLETE
                         ELSE IF n = "Root" THEN ver[n] + 1 ELSE ver[n]]
            /\ UNCHANGED <<aslots, acount>>
       ELSE /\ LET i == Pos(aslots, victim) IN
               aslots' = [j \in 1..3 |-> IF j >= i /\ j < 3 THEN aslots[j + 1]
                                         ELSE aslots[j]]
            /\ acount' = 2
            /\ ver' = [n \in Nodes |->
                         IF n = victim /\ ~Packed THEN OBSOLETE
                         ELSE IF n = "A" THEN ver[n] + 1 ELSE ver[n]]
            /\ UNCHANGED slot
    /\ gone' = TRUE /\ wpc' = "done"
    /\ UNCHANGED victim

Writer == (WLockRoot \/ WLockP \/ WLockLeaf \/ WCommit) /\ UNCHANGED ivars

-----------------------------------------------------------------------------
\* ITERATOR

Reseek == ipc' = "reseek"

Valid(n, v) == ver[n] = v
\* A check the bug demonstration drops.
StepValid(n, v) == ~StepChecks \/ Valid(n, v)

\* Return key k from this next(); the following next() starts.
Deliver(k) ==
    /\ visited' = Append(visited, k)
    /\ stale' = (stale \/ k \notin present0)
    /\ present0' = Present
    /\ calls' = calls + 1
    /\ ipc' = IF calls + 1 > MaxNext THEN "done" ELSE "step"

IStep ==
    /\ ipc = "step"
    /\ IF stack = <<>>
       THEN ipc' = "done" /\ UNCHANGED <<stack, visited, present0, calls, stale>>
       ELSE IF Top.n \in Leaves
       THEN IF ~Packed /\ ~Valid(Top.n, Top.v)
            THEN Reseek /\ UNCHANGED <<stack, visited, present0, calls, stale>>
            ELSE stack' = Pop /\ ipc' = "step"
                 /\ UNCHANGED <<visited, present0, calls, stale>>
       ELSE IF ~Valid(Top.n, Top.v)       \* rehydrate_read_lock + check()
       THEN Reseek /\ UNCHANGED <<stack, visited, present0, calls, stale>>
       ELSE ipc' = "read_next" /\ UNCHANGED <<stack, visited, present0, calls, stale>>
    /\ UNCHANGED <<rb, ch, par, cv>>

IReadNext ==
    /\ ipc = "read_next"
    /\ rb' = NextIdx(Top.n, Top.ci)
    /\ ipc' = "c2"
    /\ UNCHANGED <<stack, ch, par, cv, visited, present0, calls, stale>>

IC2 ==
    /\ ipc = "c2"
    /\ IF ~StepValid(Top.n, Top.v) THEN Reseek /\ UNCHANGED stack
       ELSE IF rb = 0 THEN stack' = Pop /\ ipc' = "step"
       ELSE stack' = [stack EXCEPT ![Len(stack)].ci = rb] /\ ipc' = "get_child"
    /\ UNCHANGED <<rb, ch, par, cv, visited, present0, calls, stale>>

IGetChild ==
    /\ ipc = "get_child"
    /\ ch' = Kids(Top.n)[Top.ci]
    /\ ipc' = "c3"
    /\ UNCHANGED <<stack, rb, par, cv, visited, present0, calls, stale>>

\* C3, then for a packed value push_leaf and try_read_unlock (C4, merged:
\* no read between them).
IC3 ==
    /\ ipc = "c3"
    /\ IF ~StepValid(Top.n, Top.v)
       THEN Reseek /\ UNCHANGED <<stack, par, visited, present0, calls, stale>>
       ELSE IF Packed /\ ch \in Leaves
       THEN stack' = Append(stack, LeafEntry(ch)) /\ Deliver(ch)
            /\ UNCHANGED par
       ELSE par' = [n |-> Top.n, v |-> Top.v] /\ ipc' = "lm_pcheck"
            /\ UNCHANGED <<stack, visited, present0, calls, stale>>
    /\ UNCHANGED <<rb, ch, cv>>

\* try_left_most_traversal: check the parent, read-lock the child.
ILmParentCheck ==
    /\ ipc = "lm_pcheck"
    /\ ipc' = IF StepValid(par.n, par.v) THEN "lm_lock" ELSE "reseek"
    /\ UNCHANGED <<stack, rb, ch, par, cv, visited, present0, calls, stale>>

ILmLock ==
    /\ ipc = "lm_lock"
    /\ IF ver[ch] = OBSOLETE THEN ipc' = "reseek" /\ UNCHANGED cv
       ELSE /\ Even(ver[ch])               \* try_read_lock spins
            /\ cv' = ver[ch] /\ ipc' = "lm_punlock"
    /\ UNCHANGED <<stack, rb, ch, par, visited, present0, calls, stale>>

\* try_read_unlock() the parent.  Then a leaf node: its unlock check,
\* done.  An inode: push(begin()), get_child() and its check; a packed
\* value is returned, a leaf node is descended to with this inode as the
\* parent.
ILmParentUnlock ==
    /\ ipc = "lm_punlock"
    /\ IF ~StepValid(par.n, par.v)
       THEN Reseek /\ UNCHANGED <<stack, ch, par, visited, present0, calls, stale>>
       ELSE IF ch \in Leaves
       THEN IF ~Valid(ch, cv)
            THEN Reseek /\ UNCHANGED <<stack, ch, par, visited, present0, calls, stale>>
            ELSE stack' = Append(stack, Entry(ch, 0, cv)) /\ Deliver(ch)
                 /\ UNCHANGED <<ch, par>>
       ELSE LET c == Kids(ch)[1] IN
            IF ~StepValid(ch, cv)
            THEN Reseek /\ UNCHANGED <<stack, ch, par, visited, present0, calls, stale>>
            ELSE IF Packed
            THEN stack' = Append(Append(stack, Entry(ch, 1, cv)), LeafEntry(c))
                 /\ Deliver(c) /\ UNCHANGED <<ch, par>>
            ELSE /\ stack' = Append(stack, Entry(ch, 1, cv))
                 /\ par' = [n |-> ch, v |-> cv] /\ ch' = c
                 /\ ipc' = "lm_pcheck"
                 /\ UNCHANGED <<visited, present0, calls, stale>>
    /\ UNCHANGED <<rb, cv>>

\* next(): try_seek() to the saved key (the last one returned), atomically
\* and with no write lock held.  Present: step again from it.  Absent: its
\* successor is the result.
IReseek ==
    /\ ipc = "reseek"
    /\ \A n \in Nodes : ver[n] = OBSOLETE \/ Even(ver[n])
    /\ LET k == visited[Len(visited)]
           after == {j \in Present : Idx(j) > Idx(k)}
       IN IF k \in Present
          THEN stack' = PathTo(k) /\ ipc' = "step"
               /\ UNCHANGED <<visited, present0, calls, stale>>
          ELSE IF after = {}
          THEN stack' = <<>> /\ ipc' = "done"
               /\ UNCHANGED <<visited, present0, calls, stale>>
          ELSE LET f == CHOOSE j \in after : \A x \in after : Idx(x) >= Idx(j) IN
               stack' = PathTo(f) /\ Deliver(f)
    /\ UNCHANGED <<rb, ch, par, cv>>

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

\* Reachability guard: the scan re-seeks while its stack holds the I4 the
\* remove collapsed.
ReachCollapseRestart ==
    ~(ipc = "reseek" /\ gone /\ Collapse
      /\ \E i \in 1..Len(stack) : stack[i].n = "B")

\* Reachability guard: the scan re-seeks because a remove shifted A's slots
\* under its stack entry for A.
ReachShiftRestart ==
    ~(ipc = "reseek" /\ gone /\ ~Collapse
      /\ \E i \in 1..Len(stack) : stack[i].n = "A")

=============================================================================
