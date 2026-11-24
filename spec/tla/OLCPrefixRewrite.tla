--------------------------- MODULE OLCPrefixRewrite -----------------------
\* Stage 13: an OLC descent against an in-place rewrite of an inode's key
\* prefix.
\*
\* Two writers rewrite the key prefix word of an inode S that stays live, so
\* the descent's read lock on S is not obsoleted.  Each writer in Writers
\* runs once, concurrently with the other and with the descent, or never:
\*   "collapse": a remove leaves S as the only child of its parent I4 P.  It
\*      write-locks P's parent G and P, prepends P's prefix and dispatch byte
\*      to S's prefix (the prefix gets longer), links S in G where P was, and
\*      obsoletes P.  olc_db::collapse_i4() and olc_inode_4::leave_last_child().
\*      With SurvivorLock it also write-locks S, without waiting
\*      (try_write_lock_i4_survivor() and try_read_lock_no_wait(), "Lock the
\*      surviving child when an OLC I4 collapses"): if the split holds S, the
\*      collapse restarts, releasing P and G.  Before that commit it did not
\*      lock S.  It runs only while P is still S's parent: after a split,
\*      P's only child is the split's new I4, not S.
\*   "split": an insert whose key diverges inside S's prefix.  It write-locks
\*      S's current parent (P, or G after a collapse) and S, puts a new I4 Z
\*      between them and cuts S's prefix (the prefix gets shorter).
\*      try_insert / try_upsert, the "shared_prefix_length <
\*      key_prefix_length" arms.
\*   "touch": an insert into S itself, which leaves its prefix alone: it
\*      write-locks S only (add_or_choose_subtree's non-full add).  It is the
\*      writer that can hold S while a collapse holds P, so it is what makes
\*      the collapse's no-wait restart reachable.
\*
\* The descent reached S through S's parent at that time, which it read at
\* an unlocked version; the prefix word S had then is the one correct at
\* the descent's depth (r_expect), since every rewrite write-locks S's
\* parent.  A restart reads S's parent and that word again, after waiting
\* for the parent's write lock.  ReaderKind orders its steps
\* as one of the code's descents does:
\*   "get":    read-lock S, then validate P (try_get; and the descent of
\*             try_remove_key_view through a non-chain parent, whose
\*             remove_or_choose_subtree read-locks the child before it
\*             unlocks the parent)
\*   "upsert": validate P, then read-lock S (try_upsert: the
\*             sync_in_upsert_before_node_lock point comes after the parent's
\*             check).  With ParentRecheck it validates P again before it uses
\*             what it read at S ("Check the parent before an OLC upsert's
\*             value-in-slot lambda", and must_restart_on_key_ending_in_prefix()).
\*             The model gates the recheck on the match path only (see
\*             below); in the code the other arms upgrade P's read lock,
\*             which validates it.  try_insert orders its steps the same way.
\*   "remove_chain": validate P, then read-lock S, as try_remove_key_view
\*             does when S is the first chain node of a run: P's last check
\*             is remove_or_choose_subtree's, or the root pointer's, before
\*             S is read-locked.  With HandOverCheck it validates P again
\*             when it hands P's read lock over to S, before it acts on what
\*             it read at S ("Check a chain run's parent before the key_view
\*             remove descends past it"); before that commit it dropped P's
\*             read lock unchecked, and only S was validated from then on.
\* Then it reads S's prefix length and bytes: in one load with SingleLoad
\* (match_key_prefix(), "Read each OLC descent's key prefix in one load"), or
\* in two before it.
\*
\* A descent at the old depth that reads a rewritten prefix compares the
\* wrong bytes.  The comparison can mismatch (the descent would report the
\* key absent), match the wrong bytes (it would go on at the wrong depth), or,
\* for a "long" prefix only, match up to the key's end, since the key is
\* shorter than the lengthened prefix.  Without KeyEndCheck
\* (key_matches_prefix_to_end(), "Check for a key that ends inside an OLC
\* inode's key prefix") the last case then indexes the key past its end.
\*
\* The key is stored below S or, with KeyIsPrefix, absent: a strict prefix
\* of the keys below S that ends inside S's correct prefix.  That second
\* case is dc47727e's sequential trigger, a get, remove or scan_from() of
\* such a key with no writer at all ("none"); an insert or upsert of it is
\* a caller error that the code asserts on, so it is not modeled for them.
\* With KeyEndCheck the descent reports the key absent there; without it
\* the descent indexes the key past its end.
\*
\* Before the fixes, the descents already validated P on the paths that
\* report a miss or split (a mismatch, and a key that ends in the prefix):
\* try_remove_key_view's mismatch arm unlocks P with a check, and the
\* insert and upsert split arms upgrade P's read lock.  ParentRecheck and
\* HandOverCheck gate only the paths that act on a match.
\*
\* The bytes compared are abstract: which word was read, and which outcome
\* the comparison had, not the bytes themselves.  A word is the number of
\* collapses and splits applied to S's prefix; a word with more collapses
\* than splits relative to the correct one is longer, so only it can make a
\* stored key end inside the prefix.
\*
\* Safety:
\*   NoTornPrefix:       the length and bytes compared come from one word
\*   NoKeyOverrun:       the descent never indexes the key past its end
\*   NoStaleDepthResult: a descent that finishes used the prefix word that is
\*                       correct at its depth
\*
\*   "seek":   the iterator's try_seek: read-lock S, then check the parent
\*             (the check at the top of its loop).  On a mismatch or a key
\*             that ends in the prefix it acts by calling
\*             try_left_most_traversal() or try_right_most_traversal() with
\*             the parent's read lock, whose first step checks the parent;
\*             on a match it descends, and the next level checks S.
\*
\* try_upsert_erase's key_view descent acts on a match
\* only after comparing S's version with the one its lambda saw, then
\* re-descends through try_remove_key_view, so a stale match there can only
\* restart.  The iterator's traversals push prefixes, not compare them;
\* Stage 15 covers their keybuf_ edits.  The collapse inside try_chain_cut
\* is this stage's collapse writer; Stage 16 covers its locking against
\* another cut.
\*
\* OLCPrefixRewrite.cfg (get), OLCPrefixRewrite_Upsert.cfg (upsert),
\* OLCPrefixRewrite_RemoveChain.cfg (remove_chain), OLCPrefixRewrite_Seek.cfg,
\* OLCPrefixRewrite_SeekAbsentPrefixKey.cfg and
\* OLCPrefixRewrite_AbsentPrefixKey.cfg pass with every fix.  Each of the eight
\* OLCPrefixRewrite_BugDemo_*.cfg drops one fix and SHOULD violate the
\* invariant it names, and each *_Reach.cfg SHOULD violate its guard.
\* The passing configurations run all three writers, so they cover a
\* collapse racing a split, and the collapse's no-wait restart when the
\* touch holds S (the split always holds P first, so it cannot cause that
\* restart).  MaxRetries bounds the writers' restarts: past it a writer gives
\* up, which only removes behaviors.

EXTENDS Integers

CONSTANTS
    ReaderKind,     \* "get", "upsert", "remove_chain" or "seek"
    Writers,        \* subset of {"collapse", "split", "touch"}; {"none"}
                    \* for no writer
    SurvivorLock,   \* collapse write-locks S, without waiting
    SingleLoad,     \* prefix length and bytes from one load
    KeyEndCheck,    \* check for a key that ends inside the prefix
    ParentRecheck,  \* upsert validates P again before using S's contents
    HandOverCheck,  \* remove_chain validates P when it hands P's lock to S
    KeyIsPrefix,    \* the key is absent: a strict prefix of keys below S
    MaxRetries      \* bound on the collapse's restarts

OBSOLETE == -1
Parents == {"G", "P", "Z"}   \* S's possible parents: P, G after a collapse,
                             \* Z after a split
WKinds == {"collapse", "split", "touch"}

VARIABLES
    ver,        \* [Parents -> version]: even unlocked, odd locked, OBSOLETE
    s_ver,      \* S's version
    par,        \* S's current parent
    word,       \* S's prefix: [collapses |-> n, splits |-> m] applied
    wpc,        \* [WKinds -> pc]
    w_held,     \* [WKinds -> set of nodes it holds], "S" among them
    w_retries,  \* writer restarts so far
    w_v,        \* [WKinds -> [node -> version]] read by the writer's descent
    nowait_hit, \* the collapse restarted because S was write-locked

    rpc,        \* reader pc
    r_par,      \* the parent the descent read S through
    r_p_ver,    \* that parent's version when the descent read it
    r_s_ver,    \* S's version at the descent's read lock of S
    r_len_w,    \* word the prefix length was loaded from
    r_bytes_w,  \* word the prefix bytes were loaded from
    r_expect,   \* the word that is correct at the descent's depth
    r_outcome   \* "match" | "mismatch" | "wrong_match" | "key_end"

vars == <<ver, s_ver, par, word, wpc, w_held, w_retries, w_v, nowait_hit,
          rpc, r_par,
          r_p_ver, r_s_ver, r_len_w, r_bytes_w, r_expect, r_outcome>>

wvars == <<wpc, w_held, w_retries, w_v, nowait_hit>>
rvars == <<rpc, r_par, r_p_ver, r_s_ver, r_len_w, r_bytes_w, r_expect,
           r_outcome>>

Even(v) == v >= 0 /\ v % 2 = 0
Orig == [collapses |-> 0, splits |-> 0]
Len(w) == w.collapses - w.splits

Active == Writers \ {"none"}

-----------------------------------------------------------------------------
Init ==
    /\ ver = [n \in Parents |-> 0] /\ s_ver = 0 /\ par = "P" /\ word = Orig
    /\ wpc = [k \in WKinds |-> IF k \in Active THEN "idle" ELSE "done"]
    /\ w_held = [k \in WKinds |-> {}]
    /\ w_retries = 0
    /\ w_v = [k \in WKinds |-> [n \in Parents \cup {"S"} |-> 0]]
    /\ nowait_hit = FALSE
    \* The descent has read-locked P, S's parent, and found S's slot in it.
    /\ rpc = "at_p" /\ r_par = "P" /\ r_p_ver = 0 /\ r_s_ver = 0
    /\ r_len_w = Orig /\ r_bytes_w = Orig /\ r_expect = Orig
    /\ r_outcome = "match"

-----------------------------------------------------------------------------
\* WRITERS.  Each writer descends, reading versions, and then takes its write
\* locks by upgrading those reads, top-down: an upgrade fails if the node's
\* version moved since the descent, and the writer restarts, releasing what
\* it holds (which moves those versions).  The descent waits out write locks.

Vers == Parents \cup {"S"}
VerOf(n) == IF n = "S" THEN s_ver ELSE ver[n]

\* Release what writer k holds, which moves each version.
ReleaseAll(k) ==
    /\ ver' = [n \in Parents |-> IF n \in w_held[k] THEN ver[n] + 1 ELSE ver[n]]
    /\ s_ver' = IF "S" \in w_held[k] THEN s_ver + 1 ELSE s_ver
    /\ w_held' = [w_held EXCEPT ![k] = {}]

\* Past MaxRetries, the model bound, a writer that would restart gives up:
\* it releases what it holds and leaves the model.
Restart(k) ==
    /\ ReleaseAll(k)
    /\ IF w_retries < MaxRetries
       THEN /\ w_retries' = w_retries + 1
            /\ wpc' = [wpc EXCEPT ![k] = "idle"]
       ELSE /\ UNCHANGED w_retries
            /\ wpc' = [wpc EXCEPT ![k] = "done"]

\* Upgrade k's read of n at its descent version, or restart.
Upgrade(k, n, next) ==
    IF VerOf(n) = w_v[k][n]
    THEN /\ IF n = "S" THEN s_ver' = s_ver + 1 /\ UNCHANGED ver
            ELSE ver' = [ver EXCEPT ![n] = @ + 1] /\ UNCHANGED s_ver
         /\ w_held' = [w_held EXCEPT ![k] = @ \cup {n}]
         /\ wpc' = [wpc EXCEPT ![k] = next]
         /\ UNCHANGED w_retries
    ELSE Restart(k)

\* The collapse's descent: G, then P, then S.  If S is no longer P's only
\* child (a split put Z there), the remove that causes the collapse is not
\* a rewrite of S's prefix any more, and it leaves this model.
CDescend ==
    /\ wpc["collapse"] = "idle"
    /\ IF par # "P"
       THEN /\ wpc' = [wpc EXCEPT !["collapse"] = "done"]
            /\ UNCHANGED w_v
       ELSE /\ Even(ver["G"]) /\ Even(ver["P"]) /\ Even(s_ver)
            /\ w_v' = [w_v EXCEPT !["collapse"] = [n \in Vers |-> VerOf(n)]]
            /\ wpc' = [wpc EXCEPT !["collapse"] = "lock_g"]
    /\ UNCHANGED <<ver, s_ver, par, word, w_held, w_retries>> /\ UNCHANGED <<nowait_hit>> /\ UNCHANGED rvars

CLockG ==
    /\ wpc["collapse"] = "lock_g"
    /\ Upgrade("collapse", "G", "lock_p")
    /\ UNCHANGED <<par, word, w_v>> /\ UNCHANGED <<nowait_hit>> /\ UNCHANGED rvars

CLockP ==
    /\ wpc["collapse"] = "lock_p"
    /\ Upgrade("collapse", "P", IF SurvivorLock THEN "lock_s" ELSE "rewrite")
    /\ UNCHANGED <<par, word, w_v>> /\ UNCHANGED <<nowait_hit>> /\ UNCHANGED rvars

\* try_read_lock_no_wait() on S, then the upgrade: if S is write-locked or
\* moved, the collapse restarts at once.
CLockS ==
    /\ wpc["collapse"] = "lock_s"
    /\ IF Even(s_ver)
       THEN Upgrade("collapse", "S", "rewrite") /\ UNCHANGED nowait_hit
       ELSE Restart("collapse") /\ nowait_hit' = TRUE
    /\ UNCHANGED <<par, word, w_v>> /\ UNCHANGED rvars

\* Prepend P's prefix to S's.
CRewrite ==
    /\ wpc["collapse"] = "rewrite"
    /\ word' = [word EXCEPT !.collapses = @ + 1]
    /\ wpc' = [wpc EXCEPT !["collapse"] = "unlock"]
    /\ UNCHANGED <<ver, s_ver, par, w_held, w_retries, w_v>> /\ UNCHANGED <<nowait_hit>> /\ UNCHANGED rvars

\* Link S in G, obsolete P, unlock.
CUnlock ==
    /\ wpc["collapse"] = "unlock"
    /\ par' = "G"
    /\ ver' = [ver EXCEPT !["P"] = OBSOLETE, !["G"] = @ + 1]
    /\ s_ver' = IF "S" \in w_held["collapse"] THEN s_ver + 1 ELSE s_ver
    /\ w_held' = [w_held EXCEPT !["collapse"] = {}]
    /\ wpc' = [wpc EXCEPT !["collapse"] = "done"]
    /\ UNCHANGED <<word, w_retries, w_v>> /\ UNCHANGED <<nowait_hit>> /\ UNCHANGED rvars

\* The split's descent: S's current parent, then S.  NONE marks the nodes
\* it did not read.
NOREAD == -2

SDescend ==
    /\ wpc["split"] = "idle"
    /\ par # "Z"
    /\ Even(ver[par]) /\ Even(s_ver)
    /\ w_v' = [w_v EXCEPT !["split"] = [n \in Vers |->
                  IF n = "S" THEN s_ver ELSE IF n = par THEN ver[n] ELSE NOREAD]]
    /\ wpc' = [wpc EXCEPT !["split"] = "lock_parent"]
    /\ UNCHANGED <<ver, s_ver, par, word, w_held, w_retries>> /\ UNCHANGED <<nowait_hit>> /\ UNCHANGED rvars

SLockParent ==
    /\ wpc["split"] = "lock_parent"
    /\ Upgrade("split", CHOOSE m \in Parents : w_v["split"][m] # NOREAD,
               "lock_s")
    /\ UNCHANGED <<par, word, w_v>> /\ UNCHANGED <<nowait_hit>> /\ UNCHANGED rvars

SLockS ==
    /\ wpc["split"] = "lock_s"
    /\ Upgrade("split", "S", "rewrite")
    /\ UNCHANGED <<par, word, w_v>> /\ UNCHANGED <<nowait_hit>> /\ UNCHANGED rvars

\* Put Z between S's parent and S, and cut S's prefix.
SRewrite ==
    /\ wpc["split"] = "rewrite"
    /\ word' = [word EXCEPT !.splits = @ + 1]
    /\ wpc' = [wpc EXCEPT !["split"] = "unlock"]
    /\ UNCHANGED <<ver, s_ver, par, w_held, w_retries, w_v>> /\ UNCHANGED <<nowait_hit>> /\ UNCHANGED rvars

SUnlock ==
    /\ wpc["split"] = "unlock"
    /\ par' = "Z"
    /\ ReleaseAll("split")
    /\ wpc' = [wpc EXCEPT !["split"] = "done"]
    /\ UNCHANGED <<word, w_retries, w_v>> /\ UNCHANGED <<nowait_hit>> /\ UNCHANGED rvars

\* The touch: read S, upgrade it, insert into it, unlock.
TDescend ==
    /\ wpc["touch"] = "idle"
    /\ Even(s_ver)
    /\ w_v' = [w_v EXCEPT !["touch"] = [n \in Vers |->
                  IF n = "S" THEN s_ver ELSE NOREAD]]
    /\ wpc' = [wpc EXCEPT !["touch"] = "lock_s"]
    /\ UNCHANGED <<ver, s_ver, par, word, w_held, w_retries, nowait_hit>>
    /\ UNCHANGED rvars

TLockS ==
    /\ wpc["touch"] = "lock_s"
    /\ Upgrade("touch", "S", "unlock")
    /\ UNCHANGED <<par, word, w_v, nowait_hit>> /\ UNCHANGED rvars

TUnlock ==
    /\ wpc["touch"] = "unlock"
    /\ ReleaseAll("touch")
    /\ wpc' = [wpc EXCEPT !["touch"] = "done"]
    /\ UNCHANGED <<par, word, w_retries, w_v, nowait_hit>> /\ UNCHANGED rvars

Writer ==
    \/ TDescend \/ TLockS \/ TUnlock
    \/ CDescend \/ CLockG \/ CLockP \/ CLockS \/ CRewrite \/ CUnlock
    \/ SDescend \/ SLockParent \/ SLockS \/ SRewrite \/ SUnlock

-----------------------------------------------------------------------------
\* READER

\* Read-lock S: try_read_lock() spins while S is write-locked.
LockS(next) ==
    /\ Even(s_ver)
    /\ r_s_ver' = s_ver
    /\ rpc' = next

\* Validate the parent the descent read S through, at the version it read.
PValid == ver[r_par] = r_p_ver

RGetLockS ==
    /\ rpc = "at_p" /\ ReaderKind \in {"get", "seek"}
    /\ LockS("validate_p")
    /\ UNCHANGED <<r_par, r_p_ver, r_len_w, r_bytes_w, r_expect, r_outcome>>

RGetValidateP ==
    /\ rpc = "validate_p"
    /\ rpc' = IF PValid THEN "read_len" ELSE "restart"
    /\ UNCHANGED <<r_par, r_p_ver, r_s_ver, r_len_w, r_bytes_w, r_expect,
                   r_outcome>>

RUpsertValidateP ==
    /\ rpc = "at_p" /\ ReaderKind \in {"upsert", "remove_chain"}
    /\ rpc' = IF PValid THEN "lock_s" ELSE "restart"
    /\ UNCHANGED <<r_par, r_p_ver, r_s_ver, r_len_w, r_bytes_w, r_expect,
                   r_outcome>>

RUpsertLockS ==
    /\ rpc = "lock_s"
    /\ LockS("read_len")
    /\ UNCHANGED <<r_par, r_p_ver, r_len_w, r_bytes_w, r_expect, r_outcome>>

\* get_snapshot() loads the length and the bytes together; key_prefix's
\* length() and get_shared_length() load them separately.
RReadLen ==
    /\ rpc = "read_len"
    /\ r_len_w' = word
    /\ IF SingleLoad
       THEN /\ r_bytes_w' = word
            /\ rpc' = "compare"
       ELSE /\ rpc' = "read_bytes"
            /\ UNCHANGED r_bytes_w
    /\ UNCHANGED <<r_par, r_p_ver, r_s_ver, r_expect, r_outcome>>

RReadBytes ==
    /\ rpc = "read_bytes"
    /\ r_bytes_w' = word
    /\ rpc' = "compare"
    /\ UNCHANGED <<r_par, r_p_ver, r_s_ver, r_len_w, r_expect, r_outcome>>

\* Comparing the key with the prefix.  With the correct word the result is
\* the true one; with another word any outcome its length allows is
\* possible.
Correct == IF KeyIsPrefix THEN "key_end" ELSE "match"

Outcomes(w) ==
    IF w = r_expect THEN {Correct}
    ELSE IF Len(w) > Len(r_expect) THEN {"mismatch", "wrong_match", "key_end"}
    ELSE {"mismatch", "wrong_match"}

RCompare ==
    /\ rpc = "compare"
    /\ \E o \in Outcomes(r_bytes_w) :
         /\ r_outcome' = o
         /\ rpc' = IF o = "key_end" /\ ~KeyEndCheck THEN "index_past_end"
                   ELSE "use"
    /\ UNCHANGED <<r_par, r_p_ver, r_s_ver, r_len_w, r_bytes_w, r_expect>>

\* The key ended inside the prefix and the descent indexed it there anyway.
RIndexPastEnd ==
    /\ rpc = "index_past_end"
    /\ rpc' = "finished"
    /\ UNCHANGED <<r_par, r_p_ver, r_s_ver, r_len_w, r_bytes_w, r_expect,
                   r_outcome>>

\* Before the descent acts on what it read at S (returns, continues, or hands
\* it to an upsert lambda), it validates S.  An upsert and a chain remove
\* validate the parent too on a miss or split, and on a match with
\* ParentRecheck or HandOverCheck respectively.
RUse ==
    /\ rpc = "use"
    /\ LET actsOnMatch == r_outcome \in {"match", "wrong_match"}
           checksP == \/ ReaderKind = "upsert" /\ (~actsOnMatch \/ ParentRecheck)
                      \/ ReaderKind = "remove_chain"
                         /\ (~actsOnMatch \/ HandOverCheck)
           ok == IF ReaderKind = "seek"
                 THEN IF actsOnMatch THEN s_ver = r_s_ver ELSE PValid
                 ELSE /\ s_ver = r_s_ver
                      /\ checksP => PValid
       IN rpc' = IF ok THEN "finished" ELSE "restart"
    /\ UNCHANGED <<r_par, r_p_ver, r_s_ver, r_len_w, r_bytes_w, r_expect,
                   r_outcome>>

\* Start over: read S's current parent at an unlocked version (waiting for
\* its write lock), and with it the word correct at the new depth.  The
\* writers may still be running.
RRestart ==
    /\ rpc = "restart"
    /\ Even(ver[par])
    /\ r_par' = par /\ r_p_ver' = ver[par] /\ r_expect' = word
    /\ rpc' = "at_p"
    /\ UNCHANGED <<r_s_ver, r_len_w, r_bytes_w, r_outcome>>

Reader ==
    /\ \/ RGetLockS \/ RGetValidateP \/ RUpsertValidateP \/ RUpsertLockS
       \/ RReadLen \/ RReadBytes \/ RCompare \/ RIndexPastEnd \/ RUse
       \/ RRestart
    /\ UNCHANGED <<ver, s_ver, par, word, wvars>>

\* All done: the behavior ends.
Terminated ==
    /\ rpc = "finished" /\ \A k \in WKinds : wpc[k] = "done"
    /\ UNCHANGED vars

-----------------------------------------------------------------------------
Step == Writer \/ Reader \/ Terminated

Spec == Init /\ [][Step]_vars

StateConstraint == \A n \in Parents : ver[n] <= 12

-----------------------------------------------------------------------------
\* SAFETY

\* Reachability guards, which the OLCPrefixRewrite*_Reach.cfg must violate:
\* a stale compare that the descent catches and restarts on.
ReachStaleRestart == ~(rpc = "restart" /\ r_bytes_w # r_expect)

\* Reachability guard, which OLCPrefixRewrite_NoWait_Reach.cfg must violate:
\* the collapse finds S write-locked and restarts without waiting.
ReachNoWaitRestart == ~nowait_hit

\* Reachability guard, which OLCPrefixRewrite_Retry_Reach.cfg must violate:
\* a writer restarts because the other moved or holds a node it needs.
ReachWriterRetry == w_retries = 0

NoTornPrefix == rpc = "compare" => r_len_w = r_bytes_w

NoKeyOverrun == rpc # "index_past_end"

NoStaleDepthResult ==
    rpc = "finished" => (r_bytes_w = r_expect /\ r_outcome = Correct)

TypeOK ==
    /\ \A n \in Parents : ver[n] \in {OBSOLETE} \cup Nat
    /\ par \in Parents
    /\ ReaderKind \in {"get", "upsert", "remove_chain", "seek"}
    /\ rpc \in {"at_p", "validate_p", "lock_s", "read_len", "read_bytes",
                "compare", "index_past_end", "use", "restart", "finished"}
    /\ r_outcome \in {"match", "mismatch", "wrong_match", "key_end"}

=============================================================================
