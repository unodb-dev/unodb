----------------------- MODULE OLCCollapseSurvivorLock ----------------------
\* Stage 16: two chain cuts that share an I4 cut-point parent, and the lock
\* on the inode an I4 collapse leaves.
\*
\* When try_chain_cut (olc_art.hpp) removes one child of a two-child I4 X
\* and collapses X, it prepends X's prefix to the surviving child, so Step
\* 4.1 write-locks that survivor first (try_write_lock_i4_survivor, commit
\* "Lock the surviving child when an OLC I4 collapses").  The code fixes
\* three rules there, each in its comment above release_chain_and_restart:
\*   NoWait: the survivor is locked with try_read_lock_no_wait(), and a cut
\*      that cannot get it restarts.  The survivor can be the chain top of
\*      another cut that holds it and waits in Step 3 for X; waiting for it
\*      would deadlock.
\*   SurvivorFirst: the survivor is locked before the grandparent G.  That
\*      other cut checks G in Step 4.1 at its descent version, so a restart
\*      of this cut must not move G.
\*   ChainFirst: a Step 4.1 restart releases the survivor, then the chain and
\*      chain bottom, and only then X, so that the other cut, once it gets X,
\*      finds this cut's chain unlocked.
\*
\* Tree: G -> X; X has two children, CA and CB.  Cut A removes the key under
\* CA: CA is its chain bottom (a one-child I4 over A's leaf), and X is its
\* cut-point parent, which try_remove_key_view upgraded as its parent_guard.
\* Cut B removes the key under CB2: CB -> CB2 -> leaf, CB2 is its chain
\* bottom and CB, its parent_guard, is the chain top, so B's Step 3 re-reads
\* X and, while X is write-locked, waits (try_read_lock spins).  Both leaves
\* are already write-locked, abstractly.  A cut that completes collapses X:
\* it obsoletes X and its own chain and links the survivor in G's slot.  The
\* other cut then restarts from a fresh descent of the collapsed tree, which
\* no longer shares a cut-point parent, and is modeled as finishing.
\*
\* Versions are abstracted to "unchanged since this cut's descent" flags: a
\* lock release moves a node's version for everyone.  A collapse obsoletes X
\* and the collapsing cut's chain; the model frees them instead, which no
\* behavior can observe: the other cut cannot be waiting for X in Step 3
\* then (NoCollapseUnderWaiter), and its fresh descent leaves the model.
\*
\* With GIsRoot, X is the root and G stands for the root pointer, which has
\* no descent version: lock_root_pointer_to_stk0() read-locks it fresh and
\* checks that it still points to X.  So a restart that moves it fails no
\* other cut's check, and SurvivorFirst is not needed there
\* (OLCCollapseSurvivorLock_RootGrandparentFirst.cfg checks that).
\*
\* Not modeled: the third case in the Step 4.1 comment, a cut whose
\* cut-point parent is this cut's survivor and which replaces it, whose
\* grandparent check this cut's lock on X fails anyway; more than two cuts;
\* chains other than these; an insert racing the cuts.
\*
\* Safety:
\*   no deadlock (CHECK_DEADLOCK; both cuts finishing is the only end state)
\*   ChainTopFreeForHolder: a cut that holds X never finds the other cut
\*      still holding its chain after that cut restarted (ChainFirst)
\*   NoSpuriousGrandparentRestart: no Step 4.1 grandparent check fails
\*      (SurvivorFirst)
\* Liveness, under strong fairness for each cut: a cut whose next step is
\* enabled infinitely often takes it.  Strong, not weak, because B's Step 3
\* is enabled only while X is free, which A's restarts make intermittent; a
\* spinning try_read_lock retries often enough to see such windows.
\*   BothFinish: both removes finish
\*
\* ChainTopFreeForHolder and NoSpuriousGrandparentRestart flag the first
\* wasted restart that dropping ChainFirst or SurvivorFirst causes.  The
\* harm is that such restarts can repeat forever: the two cuts restart each
\* other in a cycle, and BothFinish fails even under strong fairness.
\*
\* OLCCollapseSurvivorLock.cfg and OLCCollapseSurvivorLock_Root.cfg pass with
\* all three rules.  Each OLCCollapseSurvivorLock_BugDemo_*.cfg drops one
\* rule and SHOULD fail: _Wait deadlocks, and _ReleaseCppFirst and
\* _GrandparentFirst violate BothFinish.

EXTENDS Naturals

CONSTANTS NoWait, SurvivorFirst, ChainFirst,
          GIsRoot   \* G is the root pointer: X is the root

Nodes == {"G", "X", "CA", "CB", "CB2"}
Cuts == {"A", "B"}

VARIABLES
    owner,      \* [Nodes -> {"none", "A", "B"}] write-lock holder
    ok,         \* [Cuts -> [Nodes -> BOOLEAN]] version unchanged since descent
    pc,         \* [Cuts -> pc]
    collapsed,  \* "none", "A" or "B": the cut that collapsed X
    gpFailed,   \* a Step 4.1 grandparent check failed
    xTakenAfterRestart  \* B took X while A held a chain lock after A restarted

vars == <<owner, ok, pc, collapsed, gpFailed, xTakenAfterRestart>>

Free(n) == owner[n] = "none"

\* Release the nodes S held by c: unlock moves each one's version.
Release(c, S) ==
    /\ owner' = [n \in Nodes |-> IF n \in S /\ owner[n] = c THEN "none"
                                 ELSE owner[n]]
    /\ ok' = [d \in Cuts |-> [n \in Nodes |->
                IF n \in S /\ owner[n] = c THEN FALSE ELSE ok[d][n]]]

\* Upgrade c's descent read lock on n: fails if n moved or is write-locked.
CanUpgrade(c, n) == ok[c][n] /\ Free(n)
Take(c, n) == owner' = [owner EXCEPT ![n] = c]

ChainOf(c) == IF c = "A" THEN {"CA"} ELSE {"CB", "CB2"}
Survivor(c) == IF c = "A" THEN "CB" ELSE "CA"

-----------------------------------------------------------------------------
Init ==
    /\ owner = [n \in Nodes |-> "none"]
    /\ ok = [c \in Cuts |-> [n \in Nodes |-> TRUE]]
    /\ pc = [c \in Cuts |-> "descend"]
    /\ collapsed = "none"
    /\ gpFailed = FALSE
    /\ xTakenAfterRestart = FALSE

\* A fresh descent: every node's current version.  After the other cut
\* collapsed X, the remove proceeds in a tree with no shared cut-point parent.
Descend(c) ==
    /\ pc[c] = "descend"
    /\ IF collapsed # "none"
       THEN pc' = [pc EXCEPT ![c] = "done"] /\ UNCHANGED ok
       ELSE /\ ok' = [ok EXCEPT ![c] = [n \in Nodes |-> TRUE]]
            /\ pc' = [pc EXCEPT ![c] = IF c = "A" THEN "up_x" ELSE "up_cb"]
    /\ UNCHANGED <<owner, collapsed, gpFailed, xTakenAfterRestart>>

\* try_remove_key_view's upgrades, top-down: A upgrades X (its parent_guard)
\* then CA; B upgrades CB (its parent_guard) then CB2.  A failed upgrade
\* restarts the remove, releasing what it holds.
UpFirst(c) ==
    LET n == IF c = "A" THEN "X" ELSE "CB" IN
    /\ pc[c] = IF c = "A" THEN "up_x" ELSE "up_cb"
    /\ IF CanUpgrade(c, n)
       THEN Take(c, n) /\ pc' = [pc EXCEPT ![c] =
                              IF c = "A" THEN "up_ca" ELSE "up_cb2"]
            /\ UNCHANGED ok
       ELSE pc' = [pc EXCEPT ![c] = "descend"] /\ UNCHANGED <<owner, ok>>
    /\ UNCHANGED <<collapsed, gpFailed, xTakenAfterRestart>>

UpSecond(c) ==
    LET n == IF c = "A" THEN "CA" ELSE "CB2"
        held == IF c = "A" THEN {"X"} ELSE {"CB"} IN
    /\ pc[c] = IF c = "A" THEN "up_ca" ELSE "up_cb2"
    /\ IF CanUpgrade(c, n)
       THEN Take(c, n) /\ UNCHANGED ok
            /\ pc' = [pc EXCEPT ![c] = IF c = "A" THEN "survivor" ELSE "step3"]
       ELSE Release(c, held) /\ pc' = [pc EXCEPT ![c] = "descend"]
    /\ UNCHANGED <<collapsed, gpFailed, xTakenAfterRestart>>

\* B's Step 3: re-read X at its current version, waiting while it is
\* write-locked, and upgrade it as the cut-point parent.
BStep3 ==
    /\ pc["B"] = "step3"
    /\ Free("X")
    /\ Take("B", "X")
    /\ xTakenAfterRestart' = (xTakenAfterRestart \/ owner["CA"] = "A")
    /\ pc' = [pc EXCEPT !["B"] = "survivor"]
    /\ UNCHANGED <<ok, collapsed, gpFailed>>

\* Step 4.1 restart: release in the code's order.  With ChainFirst the
\* survivor and the chain go first, then X (and G, if held) in a later step;
\* without it, X goes first.
StartRestart(c) ==
    IF ChainFirst
    THEN /\ Release(c, {Survivor(c)} \cup ChainOf(c))
         /\ pc' = [pc EXCEPT ![c] = "release_cpp"]
    ELSE /\ Release(c, {"X", "G"})
         /\ pc' = [pc EXCEPT ![c] = "release_chain"]

ReleaseCpp(c) ==
    /\ pc[c] = "release_cpp"
    /\ Release(c, {"X", "G"})
    /\ pc' = [pc EXCEPT ![c] = "descend"]
    /\ UNCHANGED <<collapsed, gpFailed, xTakenAfterRestart>>

ReleaseChain(c) ==
    /\ pc[c] = "release_chain"
    /\ Release(c, {Survivor(c)} \cup ChainOf(c))
    /\ pc' = [pc EXCEPT ![c] = "descend"]
    /\ UNCHANGED <<collapsed, gpFailed, xTakenAfterRestart>>

\* Step 4.1, survivor: with NoWait, try_read_lock_no_wait() and restart if
\* it is locked; otherwise wait for it.
LockSurvivor(c) ==
    /\ pc[c] = "survivor"
    /\ IF ~SurvivorFirst /\ owner["G"] # c
       THEN pc' = [pc EXCEPT ![c] = "gp"]
            /\ UNCHANGED <<owner, ok, gpFailed>>
       ELSE IF Free(Survivor(c))
       THEN Take(c, Survivor(c)) /\ UNCHANGED <<ok, gpFailed>>
            /\ pc' = [pc EXCEPT ![c] = IF SurvivorFirst THEN "gp" ELSE "cut"]
       ELSE IF NoWait
       THEN StartRestart(c) /\ UNCHANGED gpFailed
       ELSE FALSE   \* wait: not enabled until the survivor is free
    /\ UNCHANGED <<collapsed, xTakenAfterRestart>>

\* Step 4.1, grandparent: upgrade G at the descent version, or for the root
\* pointer, lock it fresh (waiting) while it still points to X.
LockGrandparent(c) ==
    /\ pc[c] = "gp"
    /\ GIsRoot => Free("G")
    /\ IF IF GIsRoot THEN collapsed = "none" ELSE CanUpgrade(c, "G")
       THEN Take(c, "G") /\ UNCHANGED <<ok, gpFailed>>
            /\ pc' = [pc EXCEPT ![c] = IF SurvivorFirst THEN "cut" ELSE "survivor"]
       ELSE /\ gpFailed' = TRUE
            /\ StartRestart(c)
    /\ UNCHANGED <<collapsed, xTakenAfterRestart>>

\* Step 4.2: remove the chain's entry, collapse X into the survivor, link
\* the survivor in G, and release everything (obsoleting X and the chain).
Cut(c) ==
    /\ pc[c] = "cut"
    /\ collapsed' = c
    /\ Release(c, Nodes)
    /\ pc' = [pc EXCEPT ![c] = "done"]
    /\ UNCHANGED <<gpFailed, xTakenAfterRestart>>

Terminated ==
    /\ \A c \in Cuts : pc[c] = "done"
    /\ UNCHANGED vars

CutNext(c) ==
    \/ Descend(c) \/ UpFirst(c) \/ UpSecond(c) \/ LockSurvivor(c)
    \/ LockGrandparent(c) \/ ReleaseCpp(c) \/ ReleaseChain(c) \/ Cut(c)
    \/ (c = "B" /\ BStep3)

Next == (\E c \in Cuts : CutNext(c)) \/ Terminated

Spec == Init /\ [][Next]_vars
FairSpec == Spec /\ \A c \in Cuts : SF_vars(CutNext(c))

-----------------------------------------------------------------------------
\* The cut holding X never finds the other cut's chain still locked by it.
ChainTopFreeForHolder == ~xTakenAfterRestart

NoSpuriousGrandparentRestart == ~gpFailed

\* No cut collapses X while the other waits for X in Step 3.
NoCollapseUnderWaiter == pc["B"] = "step3" => collapsed = "none"

BothFinish == <>(\A c \in Cuts : pc[c] = "done")

\* Reachability guard, which OLCCollapseSurvivorLock_Reach.cfg must violate:
\* A finds the survivor held by B and restarts with no wait.
ReachNoWaitRestart == ~(pc["A"] = "release_cpp" /\ owner["CB"] = "B")

=============================================================================
