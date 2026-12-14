---------------------------- MODULE OLCSeekRoot ----------------------------
\* Stage 18: try_seek's handshake between the root pointer and the root node.
\*
\* olc_db::iterator::try_seek() (olc_art.hpp) starts:
\*   1. read-lock root_pointer_lock (spins while it is write-locked);
\*   2. node = root.load(); null: try_read_unlock() the root pointer, end();
\*   3. check() the root pointer before acting on node            [RP1];
\*   4. read-lock node (spins while write-locked, restarts if obsolete);
\*   5. check() the root pointer again                             [RP2];
\*   then it reads node under its lock and unlocks the root pointer later.
\* The code marks RP2 "Should be redundant.  Checked before entering the
\* while() loop and at the bottom of the while() loop."  This stage checks
\* whether it is.
\*
\* Tree: the root pointer points to R.  One writer changes the root once,
\* holding root_pointer_lock:
\*   "split":    an insert whose key diverges inside R's prefix (Stage 14's
\*               split_root): write-lock the root pointer and R, install a
\*               new I4 N with children R and the new key, cut R's prefix,
\*               unlock.  R stays live, at a new version.
\*   "collapse": a remove that leaves R, an I4, with one child C: lock the
\*               root pointer and R, point the root at C, obsolete R.
\*   "empty":    a remove of the last key: root = nullptr.
\*
\* Safety, ActsOnRoot: when the seek acts on what it read below node,
\* node is the root.  A seek that acts on R after a split would compare
\* R's cut prefix at depth 0 (Stage 13's stale-depth reads) and miss the
\* split's new key.
\*
\* OLCSeekRoot.cfg passes with every check.  OLCSeekRoot_NoRP2.cfg drops
\* RP2 and still passes: RP3 catches every root change RP2 would, so the
\* code's TODO is right that RP2 is redundant.  OLCSeekRoot_BugDemo.cfg
\* drops RP2 and RP3 and SHOULD violate ActsOnRoot: a split between RP1
\* and the node lock leaves R live, so its read lock succeeds.
\* OLCSeekRoot_Reach.cfg and OLCSeekRoot_NoRP2_Reach.cfg SHOULD violate
\* their guards: RP2, or with RP2 dropped RP3, restarts that seek.  A
\* collapse or an emptied tree is caught at the node lock (R is obsolete).

EXTENDS Integers

CONSTANTS
    RP2,       \* check the root pointer again after locking the node
    RP3,       \* check it before acting on what the descent read
    Kinds      \* subset of {"split", "collapse", "empty"}

OBSOLETE == -1
NULL == "null"

VARIABLES
    rp_ver,    \* root_pointer_lock version
    root,      \* "R", "N", "C" or NULL
    ver,       \* [{"R","N","C"} -> version]
    kind,      \* the writer's change
    wpc,       \* "idle" | "locked" | "done"

    ipc,
    i_rp,      \* the root pointer version the seek read-locked
    node,      \* the node it loaded
    root_at_lock, \* the root when it read-locked node
    act_ok,    \* when the seek acted, node was the root
    restarts,
    rp2_hit,   \* RP2 sent the seek to restart
    rp3_hit    \* RP3 sent the seek to restart

vars == <<rp_ver, root, ver, kind, wpc, ipc, i_rp, node, root_at_lock, act_ok,
          restarts, rp2_hit, rp3_hit>>
wvars == <<rp_ver, root, ver, kind, wpc>>
ivars == <<ipc, i_rp, node, root_at_lock, act_ok, restarts, rp2_hit, rp3_hit>>

Even(v) == v >= 0 /\ v % 2 = 0
NodeIds == {"R", "N", "C"}

Init ==
    /\ rp_ver = 0 /\ root = "R" /\ ver = [n \in NodeIds |-> 0]
    /\ kind \in Kinds /\ wpc = "idle"
    /\ ipc = "lock_rp" /\ i_rp = 0 /\ node = NULL /\ root_at_lock = NULL /\ act_ok = TRUE
    /\ restarts = 0 /\ rp2_hit = FALSE /\ rp3_hit = FALSE

-----------------------------------------------------------------------------
\* WRITER: lock the root pointer and R, change the root, unlock.

WLock ==
    /\ wpc = "idle" /\ Even(rp_ver) /\ Even(ver["R"])
    /\ rp_ver' = rp_ver + 1
    /\ ver' = [ver EXCEPT !["R"] = @ + 1]
    /\ wpc' = "locked"
    /\ UNCHANGED <<root, kind>>

WChange ==
    /\ wpc = "locked"
    /\ CASE kind = "split" ->
              /\ root' = "N"
              /\ ver' = [ver EXCEPT !["R"] = @ + 1]   \* unlock: R stays live
         [] kind = "collapse" ->
              /\ root' = "C"
              /\ ver' = [ver EXCEPT !["R"] = OBSOLETE]
         [] kind = "empty" ->
              /\ root' = NULL
              /\ ver' = [ver EXCEPT !["R"] = OBSOLETE]
    /\ rp_ver' = rp_ver + 1
    /\ wpc' = "done"
    /\ UNCHANGED kind

Writer == (WLock \/ WChange) /\ UNCHANGED ivars

-----------------------------------------------------------------------------
\* SEEK

Restart ==
    /\ ipc' = "lock_rp" /\ restarts' = restarts + 1
    /\ UNCHANGED <<i_rp, node, root_at_lock>>

SLockRP ==
    /\ ipc = "lock_rp" /\ Even(rp_ver)
    /\ i_rp' = rp_ver /\ ipc' = "load"
    /\ UNCHANGED <<node, root_at_lock, restarts, rp2_hit, rp3_hit>>

SLoad ==
    /\ ipc = "load"
    /\ node' = root
    /\ ipc' = IF root = NULL THEN "end" ELSE "rp1"
    /\ UNCHANGED <<i_rp, root_at_lock, restarts, rp2_hit, rp3_hit>>

\* The null path's try_read_unlock(): a failed one restarts.
SEnd ==
    /\ ipc = "end"
    /\ IF rp_ver = i_rp THEN ipc' = "done" /\ UNCHANGED <<i_rp, node, root_at_lock, restarts>>
       ELSE Restart
    /\ UNCHANGED <<rp2_hit, rp3_hit>>

SRP1 ==
    /\ ipc = "rp1"
    /\ IF rp_ver = i_rp THEN ipc' = "lock_node" /\ UNCHANGED <<i_rp, node, root_at_lock, restarts>>
       ELSE Restart
    /\ UNCHANGED <<rp2_hit, rp3_hit>>

\* try_read_lock(): spins while write-locked, restarts if obsolete.
SLockNode ==
    /\ ipc = "lock_node"
    /\ IF ver[node] = OBSOLETE
       THEN Restart
       ELSE /\ Even(ver[node])
            /\ root_at_lock' = root
            /\ ipc' = IF RP2 THEN "rp2" ELSE "descend"
            /\ UNCHANGED <<i_rp, node, restarts>>
    /\ UNCHANGED <<rp2_hit, rp3_hit>>

SRP2 ==
    /\ ipc = "rp2"
    /\ IF rp_ver = i_rp
       THEN ipc' = "descend" /\ UNCHANGED <<i_rp, node, root_at_lock, restarts, rp2_hit>>
       ELSE Restart /\ rp2_hit' = TRUE
    /\ UNCHANGED rp3_hit

\* The descent reads node (Stage 13's seek reader covers it) and, before
\* it acts on what it read, checks the root pointer again [RP3]: every
\* path does, as try_read_unlock() of the root pointer (the leaf and the
\* match paths) or as the entry check of try_left_most_traversal() and
\* try_right_most_traversal() (the other paths).
SDescend ==
    /\ ipc = "descend"
    /\ IF ~RP3 \/ rp_ver = i_rp
       THEN /\ ipc' = "acted" /\ act_ok' = (node = root)
            /\ UNCHANGED <<i_rp, node, root_at_lock, restarts, rp3_hit>>
       ELSE Restart /\ rp3_hit' = TRUE /\ UNCHANGED act_ok
    /\ UNCHANGED rp2_hit

SActed == ipc = "acted" /\ ipc' = "done"
          /\ UNCHANGED <<i_rp, node, root_at_lock, restarts, rp2_hit, rp3_hit>>

Seek ==
    (SLockRP \/ SLoad \/ SEnd \/ SRP1 \/ SLockNode \/ SRP2 \/ SDescend
     \/ SActed)
    /\ UNCHANGED wvars
    /\ (ipc = "descend" \/ UNCHANGED act_ok)

Terminated == ipc = "done" /\ wpc = "done" /\ UNCHANGED vars

Next == Writer \/ Seek \/ Terminated
Spec == Init /\ [][Next]_vars

-----------------------------------------------------------------------------
\* SAFETY

\* The seek acts only on what it read from the current root.
ActsOnRoot == act_ok

\* Reachability guard, which OLCSeekRoot_Reach.cfg must violate.
ReachRP2Restart == ~rp2_hit
ReachRP3Restart == ~rp3_hit

=============================================================================
