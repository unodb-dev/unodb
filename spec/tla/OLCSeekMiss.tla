----------------------------- MODULE OLCSeekMiss -----------------------------
\* Stage 19: try_seek's walk back up the stack after a seek miss.
\*
\* olc_db::iterator::try_seek() (olc_art.hpp) descends from the root.  At
\* each inode it read-locks the node, pushes (node, key byte, version) when
\* a child exists for the search key byte, and moves down.  When there is
\* no child for the byte, gte_key_byte() (forward) or lte_key_byte()
\* (reverse) picks the next mapped byte of the same node:
\*   found:   push (node, that byte) and do a left-most (right-most)
\*            descent of that child;
\*   missing: the "seek miss".  Unlock (validate) the node, which was NOT
\*            pushed, then walk the stack: rehydrate the top entry at its
\*            pushed version and check() it; take next() (prior()) after
\*            the entry's byte; on a sibling, replace the top entry and
\*            descend to the extreme leaf; otherwise pop and go on.  An
\*            empty stack is end().
\* Bug #850 (fixed by a0f312c5) popped one entry before the walk, so the
\* walk started at the grandparent and skipped the parent's right siblings.
\*
\* The tree has three inode levels over key bytes {0, 1}; keys are 3 bytes
\* (leaves at the last level), and search bytes range over {0, 1, 2} so a
\* seek can miss on either side.  An inode exists while a key lies under
\* it.  Each node visit (lock, read, validate) is one step; writers
\* interleave between visits, as hand-over-hand coupling allows.
\*
\* Writer steps (at most MaxW):
\*   Toggle(k): insert or remove key k.  The leaf-level inode is written,
\*     and each ancestor whose child set changes (a node created or
\*     removed) is written too: its version moves.
\*   Restructure(p): grow, shrink or replace inode p in place of the old
\*     one: p's version and its parent's move; the key set does not.
\*
\* Safety (Seek is GTE forward, LTE reverse):
\*   NoLostStableKey: a seek that returns never skips a key that was
\*     present in every state from the seek's start until it returned.
\*   ResultWasPresent: a returned key was present at some point.
\*   SeqCorrect: with no writer step during the seek, the result is the
\*     true GTE (LTE) of the search key, or end().
\* A seek that fails a check restarts (Stage 15 covers the re-seek).
\*
\* The descent's own validation (parent check after each child lock) is
\* omitted: the model allows every path the code allows and more, which is
\* sound for these safety properties (Stages 13, 14 and 18 cover the
\* descent).  A node is named by its key prefix and each visit reads the
\* current key set atomically, so a read here is never torn.
\*
\* OLCSeekMiss.cfg (forward, 42981 distinct states) and OLCSeekMiss_Rev.cfg
\* (31277) pass.  OLCSeekMiss_BugDemo.cfg and _Rev_BugDemo.cfg put back
\* the #850 extra pop() and SHOULD violate SeqCorrect.
\* OLCSeekMiss_BugDemo_NoWalkCheck.cfg drops all of the walk's validation
\* (both check() calls and the pop's try_read_unlock(), one check here) and
\* SHOULD violate ValidatedReads: the walk acts on a node written or
\* replaced since it was pushed.  In the code such a read of next(),
\* prior() or get_child() can be torn (an I4/I16 insert or remove shifts
\* its arrays) or come from an obsolete copy, and lose a key.  Here reads
\* are atomic and fresh, so that consequence cannot show, and
\* NoLostStableKey holding in _BugDemo_NoWalkCheck is NOT evidence that the
\* check is unneeded.  With the check, ValidatedReads holds by construction;
\* it states the property that _BugDemo_NoWalkCheck breaks.
\* OLCSeekMiss_Reach.cfg SHOULD violate ReachWalkWithWriter: a walk pops an
\* entry, passes its checks and returns a key while a writer ran during the
\* walk.  OLCSeekMiss_Restart_Reach.cfg SHOULD violate ReachWalkRestart: an
\* ancestor check in the walk fails.

EXTENDS Integers, Sequences, FiniteSets

CONSTANTS
    Fwd,       \* TRUE: forward seek (GTE); FALSE: reverse (LTE)
    ExtraPop,  \* TRUE: the #850 bug, pop() before the walk
    WalkCheck, \* FALSE: the walk skips the ancestor check() (bug demo)
    MaxW       \* bound on writer steps

Bytes == {0, 1}
SBytes == {0, 1, 2}
Depth == 3
AllKeys == {<<a, b, c>> : a \in Bytes, b \in Bytes, c \in Bytes}
Inodes == {<<>>} \cup {<<a>> : a \in Bytes} \cup {<<a, b>> : a, b \in Bytes}
\* The #850 shape: a miss at a parent's right-most (left-most) child,
\* where the parent has a sibling under the grandparent.
InitKeys == {<<0, 0, 0>>, <<0, 0, 1>>, <<0, 1, 0>>, <<1, 0, 0>>, <<1, 1, 1>>}
SearchKeys == {<<a, b, c>> : a \in SBytes, b \in SBytes, c \in SBytes}

END == <<-1>>      \* end(); a sequence so it compares with keys
RESTART == <<-2>>  \* a failed check: the seek restarts

Enc(k) == k[1] * 9 + k[2] * 3 + k[3]
\* Seek order: forward wants the least key >= s; reverse the greatest <= s.
Before(a, b) == IF Fwd THEN Enc(a) < Enc(b) ELSE Enc(a) > Enc(b)
NotBefore(a, b) == ~Before(a, b)

Child(p, b) == Append(p, b)
Prefix(k, n) == SubSeq(k, 1, n)
Mapped(ks, p, b) == \E k \in ks : Prefix(k, Len(p) + 1) = Child(p, b)
Slots(ks, p) == {b \in Bytes : Mapped(ks, p, b)}
\* Next mapped byte strictly after b in seek order, or -1.
After(ks, p, b) ==
    LET c == {x \in Slots(ks, p) : IF Fwd THEN x > b ELSE x < b}
    IN IF c = {} THEN -1
       ELSE CHOOSE x \in c : \A y \in c : IF Fwd THEN x <= y ELSE x >= y
\* Extreme mapped byte (left-most forward, right-most reverse), or -1.
First(ks, p) == After(ks, p, IF Fwd THEN -1 ELSE 2)

SeekResult(ks, s) ==
    LET c == {k \in ks : NotBefore(k, s)}
    IN IF c = {} THEN END
       ELSE CHOOSE k \in c : \A j \in c : NotBefore(j, k)

VARIABLES
    keys,     \* present keys
    ver,      \* inode -> version
    wcount,   \* writer steps so far
    s,        \* search key
    pc,       \* "seek" | "walk" | "lm" | "done"
    cur,      \* inode being visited ("seek", "lm")
    stk,      \* stack of [node, byte, ver]
    result,   \* key, END or RESTART
    stable,   \* keys present in every state since the seek started
    ever,     \* keys present in some state since the seek started
    wseek,    \* a writer step happened during this seek
    popped,   \* the walk popped at least one entry
    wrestart, \* an ancestor check in the walk failed
    stale,    \* the walk acted on an entry whose version had moved
    wwalk     \* a writer step happened while the reader was in the walk

vars == <<keys, ver, wcount, s, pc, cur, stk, result, stable, ever, wseek,
          popped, wrestart, stale, wwalk>>

Init ==
    /\ keys = InitKeys
    /\ ver = [p \in Inodes |-> 0]
    /\ wcount = 0
    /\ s \in SearchKeys
    /\ pc = "seek"
    /\ cur = <<>>
    /\ stk = <<>>
    /\ result = END
    /\ stable = InitKeys
    /\ ever = InitKeys
    /\ wseek = FALSE
    /\ popped = FALSE
    /\ wrestart = FALSE
    /\ stale = FALSE
    /\ wwalk = FALSE

Entry(p, b) == [node |-> p, byte |-> b, v |-> ver[p]]
Top == stk[Len(stk)]
Pop(q) == SubSeq(q, 1, Len(q) - 1)

Restart == /\ pc' = "done" /\ result' = RESTART
           /\ UNCHANGED <<cur, stk>>

\* Visit inode cur: lock, read the slot for the search byte, validate.
SeekStep ==
    /\ pc = "seek"
    /\ LET b == s[Len(cur) + 1]
           nx == After(keys, cur, b)
       IN
       IF b \in Slots(keys, cur) THEN
         IF Len(cur) = Depth - 1
         THEN /\ pc' = "done" /\ result' = Child(cur, b)
              /\ stk' = Append(stk, Entry(cur, b)) /\ UNCHANGED cur
         ELSE /\ stk' = Append(stk, Entry(cur, b)) /\ cur' = Child(cur, b)
              /\ UNCHANGED <<pc, result>>
       ELSE IF nx # -1 THEN
         \* push (node, next byte), then the extreme descent of that child
         IF Len(cur) = Depth - 1
         THEN /\ pc' = "done" /\ result' = Child(cur, nx)
              /\ stk' = Append(stk, Entry(cur, nx)) /\ UNCHANGED cur
         ELSE /\ stk' = Append(stk, Entry(cur, nx)) /\ cur' = Child(cur, nx)
              /\ pc' = "lm" /\ UNCHANGED result
       ELSE
         \* seek miss: cur is validated by its unlock and NOT pushed
         /\ pc' = "walk"
         /\ stk' = IF ExtraPop /\ stk # <<>> THEN Pop(stk) ELSE stk
         /\ UNCHANGED <<cur, result>>
    /\ UNCHANGED <<popped, wrestart, stale>>

\* One ancestor: rehydrate at its pushed version, check, look right (left).
WalkStep ==
    /\ pc = "walk"
    /\ IF stk = <<>>
       THEN /\ pc' = "done" /\ result' = END
            /\ UNCHANGED <<cur, stk, popped, wrestart, stale>>
       ELSE LET e == Top IN
            IF WalkCheck /\ ver[e.node] # e.v
            THEN /\ Restart /\ wrestart' = TRUE /\ UNCHANGED <<popped, stale>>
            ELSE /\ stale' = (stale \/ ver[e.node] # e.v)
                 /\ LET nx == After(keys, e.node, e.byte) IN
                    IF nx = -1
                    THEN /\ stk' = Pop(stk) /\ popped' = TRUE
                         /\ UNCHANGED <<pc, cur, result, wrestart>>
                    ELSE /\ stk' = Append(Pop(stk), [e EXCEPT !.byte = nx])
                         /\ IF Len(e.node) = Depth - 1
                            THEN /\ pc' = "done" /\ result' = Child(e.node, nx)
                                 /\ UNCHANGED cur
                            ELSE /\ pc' = "lm" /\ cur' = Child(e.node, nx)
                                 /\ UNCHANGED result
                         /\ UNCHANGED <<popped, wrestart>>

\* Left-most (right-most) descent: check the parent entry, lock cur, take
\* its extreme child.
LmStep ==
    /\ pc = "lm"
    /\ IF ver[Top.node] # Top.v \/ First(keys, cur) = -1
       THEN Restart
       ELSE LET j == First(keys, cur) IN
            /\ stk' = Append(stk, Entry(cur, j))
            /\ IF Len(cur) = Depth - 1
               THEN /\ pc' = "done" /\ result' = Child(cur, j)
                    /\ UNCHANGED cur
               ELSE /\ cur' = Child(cur, j) /\ UNCHANGED <<pc, result>>
    /\ UNCHANGED <<popped, wrestart, stale>>

Reader == (SeekStep \/ WalkStep \/ LmStep)
          /\ UNCHANGED <<keys, ver, wcount, s, stable, ever, wseek, wwalk>>

Bump(ps) == [p \in Inodes |-> IF p \in ps THEN ver[p] + 1 ELSE ver[p]]

WAfter(nk) ==
    /\ keys' = nk
    /\ wcount' = wcount + 1
    /\ stable' = IF pc = "done" THEN stable ELSE stable \cap nk
    /\ ever' = IF pc = "done" THEN ever ELSE ever \cup nk
    /\ wseek' = (wseek \/ pc # "done")
    /\ wwalk' = (wwalk \/ pc = "walk")

Toggle(k) ==
    LET nk == IF k \in keys THEN keys \ {k} ELSE keys \cup {k}
        changed == {p \in Inodes :
                      /\ p = Prefix(k, Len(p))
                      /\ Slots(keys, p) # Slots(nk, p)}
    IN /\ ver' = Bump(changed)
       /\ WAfter(nk)

Restructure(p) ==
    /\ p # <<>>
    /\ \E k \in keys : Prefix(k, Len(p)) = p
    /\ ver' = Bump({p, Prefix(p, Len(p) - 1)})
    /\ WAfter(keys)

Writer ==
    /\ wcount < MaxW
    /\ (\E k \in AllKeys : Toggle(k)) \/ (\E p \in Inodes : Restructure(p))
    /\ UNCHANGED <<s, pc, cur, stk, result, popped, wrestart, stale>>

\* The seek is over and the writers are out of steps.
Finished == pc = "done" /\ wcount = MaxW /\ UNCHANGED vars

Next == Reader \/ Writer \/ Finished

Spec == Init /\ [][Next]_vars

TypeOK ==
    /\ keys \subseteq AllKeys
    /\ pc \in {"seek", "walk", "lm", "done"}
    /\ Len(stk) <= Depth

Returned == pc = "done" /\ result # RESTART

NoLostStableKey ==
    Returned =>
        \A k \in stable :
            ~(NotBefore(k, s) /\ (result = END \/ Before(k, result)))

ResultWasPresent ==
    (Returned /\ result # END) => result \in ever /\ NotBefore(result, s)

\* The seek starts in the initial state, so with no writer step during it
\* the seek saw InitKeys.
SeqCorrect == (Returned /\ ~wseek) => result = SeekResult(InitKeys, s)

\* The walk acts only on validated reads.  A moved version means the node
\* was written in place or replaced (obsolete, later freed); acting on it is
\* the use of an unvalidated read that OLC forbids.  Walk entries only; the
\* left-most descent checks its parent entry (LmStep).
ValidatedReads == ~stale

\* Reachability guards: each SHOULD be violated.
ReachWalkWithWriter == ~(Returned /\ popped /\ wwalk /\ result # END)
ReachWalkRestart == ~wrestart
=============================================================================
