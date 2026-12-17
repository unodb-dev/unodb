# TLA+ Verification Suite — OLC ART

Formal models verifying the concurrency protocol for the OLC
(Optimistic Lock Coupling) ART tree.

## Stages

| Stage | Module                  | Property                             |
| ----- | ----------------------- | ------------------------------------ |
| 1     | Inode256VIS             | Sequential VIS scan correctness      |
| 2     | OLCSlot                 | Single-slot read/write protocol      |
| 3     | OLCInsert               | Two writers race on same slot        |
| 4     | OLCChainMembership      | Chain membership revalidation        |
| 5     | OLCChainCut             | Chain cut Cases A/B/C                |
| 6     | OLCIterRemove           | Iterator vs remove (obsolescence)    |
| 7     | OLCInsertChainVIS       | Transient VIS during insert          |
| 8     | OLCDoubleCut            | Two concurrent removes               |
| 9     | OLCChainMultiLevel      | Multi-level chain cuts               |
| 10    | OLCChainCutFull         | Root shrink and cascade              |
| 11    | OLCKeyViewChain         | VIS with shared prefix (key_view)    |
| 12    | ARTTreeMaintenance      | Sequential tree structure invariants |
| 13    | OLCPrefixRewrite        | Descent vs in-place prefix rewrite   |
| 14    | OLCChainCutVsSplit      | Chain cut vs split of a node it uses |
| 15    | OLCIterReseek           | Iterator re-seek after failed step   |
| 16    | OLCCollapseSurvivorLock | Two cuts collapsing one I4           |
| 17    | OLCIterScanCollapse     | Whole scan across a remove           |
| 18    | OLCSeekRoot             | try_seek root pointer handshake      |
| 19    | OLCSeekMiss             | try_seek ancestor walk on a miss     |
| 20    | OLCUpsertErase          | Upsert-erase version-checked CAS     |
| H10   | OLCRemoveDescent        | Value bit vs pointer in remove       |

Stage 13 models a descent at an inode's old depth while an I4 collapse or a
prefix split rewrites that inode's key prefix in place. It checks the
survivor lock, the single-load prefix read, the check for a key that ends
inside a prefix, an upsert's parent recheck, and the chain remove's check
of a chain run's parent when it hands that parent's lock over; each has a
`OLCPrefixRewrite_BugDemo_*.cfg` that drops it and violates an invariant.
Its upsert reader also stands for `try_insert` and `try_upsert` finding a
value in the slot with more than one key byte left after their node check
passes: with prefix-free keys, that happens only at an inode's old depth,
where their parent check restarts them.

Stage 14 models `try_chain_cut` while an insert splits the prefix of a node
the cut relies on, which moves that node without obsoleting it and installs
an I4 above it. It checks that Step 3 re-reads a moved node only with its
link to the node below, and that the root pointer is locked only while it
points to `stk[0]`, for a root chain cut and a shrinking root cut-point
parent. Its three bug demonstrations each lose the inserted key.

Stage 14 also has an inner-shrink shape, a cut-point parent below the root
whose grandparent the cut upgrades at its descent version, which restarts
the cut with no content check; it shows why the root pointer, which has no
descent version, needed one.

Stage 15 models `next()` after a failed step for key_view keys without a
heap. A step writes bytes into `keybuf_` before checks that can fail, and
the bug demonstration re-seeks to that `keybuf_`, as the code did before it
saved a copy, and returns an earlier key or skips a stable one.

Stage 16 models two chain cuts whose cut-point parent is the same two-child
I4, each of which would collapse it into the other's chain top. It checks
the three rules of Step 4.1's survivor lock: lock it without waiting, before
the grandparent, and on a restart release it and the chain before the
cut-point parent. It checks that both removes finish, under fairness, with
the I4 below the root and at the root. Without the first rule the cuts
deadlock; without either of the others they can restart each other
forever.

Stage 17 models a whole forward scan while a remove changes a node on
the scan's stack: an in-place remove that shifts a node's later slots,
or, with leaf nodes, the collapse of a two-child I4 into its survivor.
It checks that the scan returns keys in order, never a key removed
before its `next()` began, and every key that was never removed. Its bug
demonstrations each drop one group of checks of a step (a check and the
unlock check that follows it) and skip a key.

Stage 18 models how `try_seek` starts from the root pointer while a
writer splits, grows, collapses or empties the root. It checks that the
seek acts only on a node that was the root when it locked it. The second
root-pointer check, after the root node is locked, is required, despite
its TODO: on the path that descends to a child the root pointer is not
checked again, so without it a seek can descend from a root that a split
pushed down. The bug demonstration drops that check. For a leaf root the
check is redundant.

Stage 19 models `try_seek`'s walk back up the stack after a seek miss
(the node where the key byte has no next byte is not pushed) while writers
insert, remove and replace nodes. It checks the true successor or
predecessor without writers, that no key present throughout the seek is
skipped, and that the walk acts only on validated nodes. Its bug
demonstrations put back the extra `pop()` of #850 and drop the walk's
version checks.

H10 models a remove descent that reads a child's value bit after its check,
against a concurrent remove or an insert that rewrites the slot and its bit
in separate stores. `OLCRemoveDescent_BugDemo.cfg` drops the re-check after
the bit read, as `try_remove_key_view`'s chain-I4 branch did, and violates
`NoDereferenceNonPointer`.

## Running

```bash
bash spec/tla/run-all-stages.sh
```

Requirements: Java (for TLC), `~/tools/tla/tla2tools.jar`.
Each stage uses 4 GB heap, 4 workers, 5-minute timeout. The script then runs
the bug demonstrations. Each `*_BugDemo*.cfg` config drops a safeguard that
the code has or adds a fault that it lacks, and shows what goes wrong.
`ARTTreeMaintenance_NoAncestorCollapse.cfg`, like the current insert, leaves
an ancestor collapsible after a prefix split below it, and so violates
`WellFormed`. `OLCUpsertErase_BugDemo_RestartOnMatch.cfg` adds a restart when
the versions match once the writer has stopped, to show that Stage 20's
`UpsertProgress` catches an upsert livelock past the version bound, where
every fair behavior of `OLCUpsertErase.cfg` ends. Last, the script runs the
reachability guards, the `*_Reach.cfg` configs. Each new passing configuration
has one that must be violated: it shows that the configuration still reaches
the race its fix handles. `OLCUpsertErase_Reach.cfg` instead checks a temporal
property that any fair behavior violates, to show that `UpsertProgress` has
behaviors to check. The script passes each demonstration and guard only if TLC
reports the violation it names for that config, and fails on any `.cfg` file
here that it does not run or that checks a temporal property under a
`CONSTRAINT` or `ACTION_CONSTRAINT`, which can make the property pass without
checking anything.

## Key Invariants

1. No lost updates (insert/remove linearizable)
2. No use-after-free (QSBR + version obsolescence)
3. No value-as-pointer dereference (VIS bitmask correctness)
4. No missed or phantom entries in scans (iterator consistency)
5. Chain cut maintains tree well-formedness
6. No deadlock: a writer that holds write locks blocks only on a lock above
   them (a chain cut's cut-point parent or the root pointer) or on the leaf it
   removes; it takes every other write lock by a version-checked upgrade, for
   an I4 collapse's survivor after `try_read_lock_no_wait()`, and restarts if
   that fails. Not model-checked.

## Stage 12: Tree Structure Model

Stage 12 verifies sequential correctness of tree maintenance:

- Well-formedness: no single-child I4 unless prefix overflow blocks collapse
- Key preservation: every inserted key not yet removed is reachable
- No orphans: every node is reachable from root
- Keys only at leaves: keys are prefix-free, as the code requires, so no node
  that holds a key has children
- Correct chain identification: longest single-child I4 sequence above leaf
- Correct collapse: an I4 collapses when the prefix fits, and no prefix
  outgrows `PrefixCapacity`
