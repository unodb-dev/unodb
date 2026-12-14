---------------------------- MODULE OLCSeekRoot ----------------------------
\* Stage 18: try_seek's handshake between the root pointer and the root node.
\*
\* olc_db::iterator::try_seek() (olc_art.hpp) starts:
\*   1. read-lock root_pointer_lock (spins while it is write-locked);
\*   2. node = root.load(); null: try_read_unlock() the root pointer, end();
\*   3. check() the root pointer before acting on node            [RP1];
\*   4. read-lock node (spins while write-locked, restarts if obsolete);
\*   5. check() the root pointer again                             [RP2];
\*   6. read the node (its prefix, a child) and leave the first level by
\*      one of two kinds of path:
\*      "exit": every path that returns or hands over to a traversal (the
\*         leaf, prefix mismatch or key end, next/prior key byte, a packed
\*         value) first try_read_unlock()s the root pointer or calls
\*         try_left_most/right_most_traversal(), whose entry check() is of
\*         the root pointer: a root-pointer check after the read [RX];
\*      "down": a child for the key byte: push, check() the NODE, and
\*         parent_critical_section = std::move(node_critical_section).
\*         The move-assign releases the old (root-pointer) section only in
\*         debug builds and ignores the result, so the root pointer is never
\*         checked again, and the descent goes on using what it read.
\* The code marks RP2 "Should be redundant.  Checked before entering the
\* while() loop and at the bottom of the while() loop."  The check at the
\* bottom is of the node, not of the root pointer, so on the "down" path
\* RP2 is the only root-pointer check after the node is locked.
\*
\* Writer, one change of the root under root_pointer_lock:
\*   "split":    an insert whose key diverges inside the root's prefix
\*               (Stage 14's split_root): write-lock the root pointer and R,
\*               install a new I4 N above R, cut R's prefix, unlock.  R stays
\*               live, at a new version.
\*   "grow":     an insert into a full root: R is replaced by a larger node
\*               and obsoleted.
\*   "collapse": a remove that leaves the I4 root with one child, or a chain
\*               cut whose cut-point parent is the root: under the root
\*               pointer lock (try_chain_cut's lock_root_pointer_to_stk0),
\*               collapse_i4 with no slot sets root and obsoletes R, or the
\*               cut sets root = nullptr or a shrunk replacement and
\*               obsoletes the chain.  R is obsoleted in each.
\*   "empty":    a remove of the last key: root = nullptr, R obsoleted.
\* With RootIsLeaf the root is a leaf and "split" is an insert into a
\* one-key tree: a new I4 above the leaf, which stays live.  A leaf root has
\* only the "exit" path (the leaf path's try_read_unlock).
\*
\* Only the first loop iteration, where the parent is the root pointer, is
\* modeled; below it the parent is an inode (Stages 13 and 14).  The
\* empty-key_view shortcut skips the node lock and hands over to
\* try_left_most_traversal(), whose entry check covers it.
\*
\* Safety, ActsOnRoot: a node the seek acts on (returns from, or descends
\* from on the "down" path) was the root when the seek read-locked it.
\* It is a property at the node lock: a change of the root after the lock
\* moves the node's own version, which the descent's node checks catch
\* (not modeled here; Stage 13).  A node that was already
\* pushed down by a split when it was locked is live, so its own checks
\* pass, and the descent reads its cut prefix at depth 0: Stage 13's
\* stale-depth read, which misses the split's new key.
\*
\* OLCSeekRoot.cfg (416 distinct states) and OLCSeekRoot_Leaf.cfg (217)
\* pass.  OLCSeekRoot_BugDemo.cfg
\* drops RP2, as the TODO proposes, and SHOULD violate ActsOnRoot: a split
\* between RP1 and the node lock leaves R live, its read lock succeeds, and
\* the "down" path uses it.  OLCSeekRoot_Leaf_NoRP2.cfg drops RP2 for a leaf
\* root and passes (168): there RX is enough.  OLCSeekRoot_Reach.cfg SHOULD
\* violate ReachRP2Restart: RP2 restarts that seek.  A grow, a collapse or
\* an emptied tree is caught at the node lock (R is obsolete).

EXTENDS Integers

CONSTANTS
    RP2,         \* check the root pointer again after locking the node
    RootIsLeaf,  \* the root is a leaf: only the "exit" path
    Kinds        \* subset of {"split", "grow", "collapse", "empty"}

OBSOLETE == -1
NULL == "null"
NodeIds == {"R", "N"}

VARIABLES
    rp_ver,   \* root_pointer_lock version
    root,     \* "R", "N" (whatever replaced R) or NULL
    ver,      \* [NodeIds -> version]
    kind,     \* the writer's change
    wpc,      \* "idle" | "locked" | "done"

    ipc,
    i_rp,     \* the root pointer version the seek read-locked
    node,     \* the node it loaded
    path,     \* "exit" or "down"
    at_lock,  \* the root when the seek read-locked node
    act_ok,   \* every act so far used the current root
    rp2_hit   \* RP2 sent the seek to restart

vars == <<rp_ver, root, ver, kind, wpc, ipc, i_rp, node, path, at_lock, act_ok,
          rp2_hit>>
wvars == <<rp_ver, root, ver, kind, wpc>>
ivars == <<ipc, i_rp, node, path, at_lock, act_ok, rp2_hit>>

Even(v) == v >= 0 /\ v % 2 = 0

Init ==
    /\ rp_ver = 0 /\ root = "R" /\ ver = [n \in NodeIds |-> 0]
    /\ kind \in Kinds /\ wpc = "idle"
    /\ ipc = "lock_rp" /\ i_rp = 0 /\ node = NULL
    /\ path \in (IF RootIsLeaf THEN {"exit"} ELSE {"exit", "down"})
    /\ at_lock = NULL /\ act_ok = TRUE /\ rp2_hit = FALSE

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
    /\ root' = IF kind = "empty" THEN NULL ELSE "N"
    /\ ver' = [ver EXCEPT !["R"] = IF kind = "split" THEN @ + 1 ELSE OBSOLETE]
    /\ rp_ver' = rp_ver + 1
    /\ wpc' = "done"
    /\ UNCHANGED kind

Writer == (WLock \/ WChange) /\ UNCHANGED ivars

-----------------------------------------------------------------------------
\* SEEK.  A restart starts over at step 1 and may take either path.

Restart(hit) ==
    /\ ipc' = "lock_rp"
    /\ path' \in (IF RootIsLeaf THEN {"exit"} ELSE {"exit", "down"})
    /\ rp2_hit' = (rp2_hit \/ hit)
    /\ UNCHANGED <<i_rp, node, at_lock, act_ok>>

SLockRP ==
    /\ ipc = "lock_rp" /\ Even(rp_ver)
    /\ i_rp' = rp_ver /\ ipc' = "load"
    /\ UNCHANGED <<node, path, at_lock, act_ok, rp2_hit>>

SLoad ==
    /\ ipc = "load"
    /\ node' = root
    /\ ipc' = IF root = NULL THEN "end" ELSE "rp1"
    /\ UNCHANGED <<i_rp, path, at_lock, act_ok, rp2_hit>>

\* The null path's try_read_unlock(): a failed one restarts.
SEnd ==
    /\ ipc = "end"
    /\ IF rp_ver = i_rp THEN ipc' = "done" /\ UNCHANGED <<i_rp, node, path, at_lock, act_ok, rp2_hit>>
       ELSE Restart(FALSE)

SRP1 ==
    /\ ipc = "rp1"
    /\ IF rp_ver = i_rp THEN ipc' = "lock_node" /\ UNCHANGED <<i_rp, node, path, at_lock, act_ok, rp2_hit>>
       ELSE Restart(FALSE)

\* try_read_lock(): spins while write-locked, restarts if obsolete.
SLockNode ==
    /\ ipc = "lock_node"
    /\ IF ver[node] = OBSOLETE
       THEN Restart(FALSE)
       ELSE /\ Even(ver[node])
            /\ ipc' = IF RP2 THEN "rp2" ELSE "read"
            /\ at_lock' = root
            /\ UNCHANGED <<i_rp, node, path, act_ok, rp2_hit>>

SRP2 ==
    /\ ipc = "rp2"
    /\ IF rp_ver = i_rp
       THEN ipc' = "read" /\ UNCHANGED <<i_rp, node, path, at_lock, act_ok, rp2_hit>>
       ELSE Restart(TRUE)

\* Read the node (prefix, child) under its own lock; nothing here restarts
\* on a root change, since node itself is unchanged.
SRead ==
    /\ ipc = "read"
    /\ ipc' = IF path = "exit" THEN "rx" ELSE "act"
    /\ UNCHANGED <<i_rp, node, path, at_lock, act_ok, rp2_hit>>

\* "exit": the root-pointer check or unlock before acting.
SRX ==
    /\ ipc = "rx"
    /\ IF rp_ver = i_rp
       THEN ipc' = "act" /\ UNCHANGED <<i_rp, node, path, at_lock, act_ok, rp2_hit>>
       ELSE Restart(FALSE)

\* Act on what was read: return, or (path "down") descend with it.
SAct ==
    /\ ipc = "act"
    /\ act_ok' = (act_ok /\ node = at_lock)
    /\ ipc' = "done"
    /\ UNCHANGED <<i_rp, node, path, at_lock, rp2_hit>>

Seek ==
    (SLockRP \/ SLoad \/ SEnd \/ SRP1 \/ SLockNode \/ SRP2 \/ SRead \/ SRX
     \/ SAct) /\ UNCHANGED wvars

Terminated == ipc = "done" /\ wpc = "done" /\ UNCHANGED vars

Next == Writer \/ Seek \/ Terminated
Spec == Init /\ [][Next]_vars

-----------------------------------------------------------------------------
\* SAFETY

ActsOnRoot == act_ok

\* Reachability guard, which OLCSeekRoot_Reach.cfg must violate.
ReachRP2Restart == ~rp2_hit

=============================================================================
