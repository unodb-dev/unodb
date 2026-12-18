#!/bin/bash
# Run all TLA+ model checking stages sequentially.
# Resource limits: 4GB heap, 4 workers, 5min timeout per stage.
set -euo pipefail
cd "$(dirname "$0")"

RED='\033[0;31m'
GREEN='\033[0;32m'
NC='\033[0m'
FAIL=0
TLC_TIMEOUT=300
TLC_NO_ERROR="No error has been found"
RAN=" "
CONFIG_FAILED=0

# Run TLC on TLA with CFG after printing NAME and adding CFG to RAN, and set
# TLC_OUTPUT to its output and TLC_STATUS to the exit status of timeout(1),
# which is 124 if TLC ran past TLC_TIMEOUT.  Call it directly, not in $(...),
# so that its variables survive.
run_tlc() {
	local name="$1" tla="$2" cfg="$3"
	RAN="$RAN$cfg "
	printf "  %-50s " "$name"
	rm -rf /tmp/tlc-run
	TLC_STATUS=0
	TLC_OUTPUT=$(timeout $TLC_TIMEOUT java -Xmx4g -XX:+UseParallelGC \
		-cp ~/tools/tla/tla2tools.jar tlc2.TLC \
		"$tla" -config "$cfg" -workers 4 \
		-metadir /tmp/tlc-run -noGenerateSpecTE 2>&1) || TLC_STATUS=$?
	rm -rf /tmp/tlc-run
}

# Print why the last TLC run failed: its timeout, or its exit status if it
# printed no verdict, then where SANY rejected a module, then its verdict
# or, if none, its last lines.
print_tlc_failure() {
	local verdict
	verdict=$(grep -E -A5 "Error:|$TLC_NO_ERROR" <<<"$TLC_OUTPUT" | head -10 || true)
	if [ $TLC_STATUS -eq 124 ]; then
		echo "TLC timed out after $TLC_TIMEOUT s"
	elif [ -z "$verdict" ]; then
		echo "TLC run exited with status $TLC_STATUS"
	fi
	# SANY reports where and why it rejected a module before TLC's generic
	# verdict.
	if grep -qF "Parsing or semantic analysis failed" <<<"$TLC_OUTPUT"; then
		awk '/^Starting\.\.\./ { started = 1 }
			!started && NF && !/^(TLC2 Version |Running |Parsing file |Semantic processing of module )/' <<<"$TLC_OUTPUT"
	fi
	if [ -n "$verdict" ]; then
		echo "$verdict"
	else
		tail -5 <<<"$TLC_OUTPUT"
	fi
}

run_stage() {
	run_tlc "$1" "$2" "$3"
	if grep -q "$TLC_NO_ERROR" <<<"$TLC_OUTPUT"; then
		local states
		states=$(grep "distinct states found" <<<"$TLC_OUTPUT" |
			grep -oE "[0-9]+ distinct" | tail -1 || true)
		echo -e "${GREEN}PASS${NC} ($states)"
	else
		echo -e "${RED}FAIL${NC}"
		print_tlc_failure
		FAIL=1
	fi
}

# Run a bug demonstration or reachability guard, which passes only if TLC
# reports EXPECTED, such as "Invariant NoLostInsert is violated": any other
# outcome, such as another invariant's violation or an unexpected deadlock,
# demonstrates nothing.
run_bugdemo() {
	local expected="$4"
	run_tlc "$1" "$2" "$3"
	if grep -qF "Error: $expected." <<<"$TLC_OUTPUT"; then
		echo -e "${GREEN}VIOLATED as expected${NC}"
	else
		echo -e "${RED}FAIL${NC} (expected: $expected)"
		print_tlc_failure
		FAIL=1
	fi
}

# Report a config check failure for CFG with MESSAGE, under a heading
# printed before the first one.
config_fail() {
	if [ $CONFIG_FAILED -eq 0 ]; then
		echo
		echo "=== Config checks (each row is a failure) ==="
		CONFIG_FAILED=1
	fi
	printf "  %-50s " "$1"
	echo -e "${RED}$2${NC}"
	FAIL=1
}

echo "=== TLA+ OLC ART Verification Suite ==="
echo
run_stage "Stage 1: Inode256VIS (sequential scan)" Inode256VIS.tla Inode256VIS.cfg
run_stage "Stage 2: OLCSlot (single-slot protocol)" OLCSlot.tla OLCSlot.cfg
run_stage "Stage 3: OLCInsert (two writers race)" OLCInsert.tla OLCInsert.cfg
run_stage "Stage 4: OLCChainMembership (revalidation)" OLCChainMembership.tla OLCChainMembership.cfg
run_stage "Stage 5: OLCChainCut (Cases A/B/C)" OLCChainCut.tla OLCChainCut.cfg
run_stage "Stage 6: OLCIterRemove (obsolescence)" OLCIterRemove.tla OLCIterRemove.cfg
run_stage "Stage 7: OLCInsertChainVIS (transient VIS)" OLCInsertChainVIS.tla OLCInsertChainVIS.cfg
run_stage "Stage 8: OLCDoubleCut (two removes)" OLCDoubleCut.tla OLCDoubleCut.cfg
run_stage "Stage 9: OLCChainMultiLevel (multi-level chain)" OLCChainMultiLevel.tla OLCChainMultiLevel.cfg
run_stage "Stage 10: OLCChainCutFull (root/shrink/cascade)" OLCChainCutFull.tla OLCChainCutFull.cfg
run_stage "Stage 11: OLCKeyViewChain (VIS + shared prefix)" OLCKeyViewChain.tla OLCKeyViewChain.cfg
run_stage "Stage 12: ARTTreeMaintenance (sequential tree)" ARTTreeMaintenance.tla ARTTreeMaintenance.cfg
run_stage "Stage 13: OLCPrefixRewrite (get descent)" OLCPrefixRewrite.tla OLCPrefixRewrite.cfg
run_stage "Stage 13: OLCPrefixRewrite (upsert descent)" OLCPrefixRewrite.tla OLCPrefixRewrite_Upsert.cfg
run_stage "Stage 13: OLCPrefixRewrite (chain remove descent)" OLCPrefixRewrite.tla OLCPrefixRewrite_RemoveChain.cfg
run_stage "Stage 14: OLCChainCutVsSplit (root chain cut)" OLCChainCutVsSplit.tla OLCChainCutVsSplit.cfg
run_stage "Stage 14: OLCChainCutVsSplit (root shrink)" OLCChainCutVsSplit.tla OLCChainCutVsSplit_Shrink.cfg
run_stage "Stage 14: OLCChainCutVsSplit (inner shrink)" OLCChainCutVsSplit.tla OLCChainCutVsSplit_InnerShrink.cfg
run_stage "Stage 13: OLCPrefixRewrite (absent prefix key)" OLCPrefixRewrite.tla OLCPrefixRewrite_AbsentPrefixKey.cfg
run_stage "Stage 13: OLCPrefixRewrite (try_seek descent)" OLCPrefixRewrite.tla OLCPrefixRewrite_Seek.cfg
run_stage "Stage 13: OLCPrefixRewrite (try_seek, absent key)" OLCPrefixRewrite.tla OLCPrefixRewrite_SeekAbsentPrefixKey.cfg
run_stage "Stage 15: OLCIterReseek (next() re-seek)" OLCIterReseek.tla OLCIterReseek.cfg
run_stage "Stage 15: OLCIterReseek (prior() re-seek)" OLCIterReseek.tla OLCIterReseek_Prior.cfg
run_stage "Stage 16: OLCCollapseSurvivorLock (two cuts, one I4)" OLCCollapseSurvivorLock.tla OLCCollapseSurvivorLock.cfg
run_stage "Stage 16: OLCCollapseSurvivorLock (I4 at the root)" OLCCollapseSurvivorLock.tla OLCCollapseSurvivorLock_Root.cfg
run_stage "Stage 16: root needs no SurvivorFirst" OLCCollapseSurvivorLock.tla OLCCollapseSurvivorLock_RootGrandparentFirst.cfg
run_stage "Stage 17: OLCIterScanCollapse (packed values)" OLCIterScanCollapse.tla OLCIterScanCollapse.cfg
run_stage "Stage 17: OLCIterScanCollapse (leaf nodes, collapse)" OLCIterScanCollapse.tla OLCIterScanCollapse_Leaf.cfg
run_stage "Stage 18: OLCSeekRoot (inode root)" OLCSeekRoot.tla OLCSeekRoot.cfg
run_stage "Stage 18: OLCSeekRoot (leaf root)" OLCSeekRoot.tla OLCSeekRoot_Leaf.cfg
run_stage "Stage 18: a leaf root needs no second root check" OLCSeekRoot.tla OLCSeekRoot_Leaf_NoRP2.cfg
run_stage "Stage 19: OLCSeekMiss (forward seek)" OLCSeekMiss.tla OLCSeekMiss.cfg
run_stage "Stage 19: OLCSeekMiss (reverse seek)" OLCSeekMiss.tla OLCSeekMiss_Rev.cfg
run_stage "Stage 20: OLCUpsertErase (upsert-erase CAS)" OLCUpsertErase.tla OLCUpsertErase.cfg
run_stage "H10: OLCRemoveDescent (VIS)" OLCRemoveDescent.tla OLCRemoveDescent_VIS.cfg
run_stage "H10: OLCRemoveDescent (no VIS)" OLCRemoveDescent.tla OLCRemoveDescent_NoVIS.cfg
echo
echo "=== Bug demonstrations (each must report its named violation) ==="
run_bugdemo "Stage 1: scan that checks only for nullptr" Inode256VIS.tla Inode256VIS_BugDemo.cfg "Invariant BuggyScanInvariant is violated"
run_bugdemo "Stage 9: cut at the descent's index" OLCChainMultiLevel.tla OLCChainMultiLevel_BugDemo.cfg "Invariant CutAtChainIndex is violated"
run_bugdemo "Stage 11: chain cut that misses a VIS" OLCKeyViewChain.tla OLCKeyViewChain_BugDemo.cfg "Invariant NoDataLoss is violated"
run_bugdemo "Stage 12: insert without ancestor collapse" ARTTreeMaintenance.tla ARTTreeMaintenance_NoAncestorCollapse.cfg "Invariant WellFormed is violated"
run_bugdemo "Stage 13: collapse without survivor lock" OLCPrefixRewrite.tla OLCPrefixRewrite_BugDemo_NoSurvivorLock.cfg "Invariant NoStaleDepthResult is violated"
run_bugdemo "Stage 13: prefix in two loads" OLCPrefixRewrite.tla OLCPrefixRewrite_BugDemo_SplitLoad.cfg "Invariant NoTornPrefix is violated"
run_bugdemo "Stage 13: key ends inside prefix" OLCPrefixRewrite.tla OLCPrefixRewrite_BugDemo_KeyEnd.cfg "Invariant NoKeyOverrun is violated"
run_bugdemo "Stage 13: upsert without parent recheck" OLCPrefixRewrite.tla OLCPrefixRewrite_BugDemo_UpsertNoParentRecheck.cfg "Invariant NoStaleDepthResult is violated"
run_bugdemo "Stage 13: chain remove without hand-over check" OLCPrefixRewrite.tla OLCPrefixRewrite_BugDemo_RemoveChainNoHandOverCheck.cfg "Invariant NoStaleDepthResult is violated"
run_bugdemo "Stage 14: root chain cut without root check" OLCChainCutVsSplit.tla OLCChainCutVsSplit_BugDemo_NoRootCheck.cfg "Invariant NoLostInsert is violated"
run_bugdemo "Stage 14: root shrink without root check" OLCChainCutVsSplit.tla OLCChainCutVsSplit_BugDemo_NoRootCheckShrink.cfg "Invariant NoLostInsert is violated"
run_bugdemo "Stage 14: pre-fix chain cut, both checks off" OLCChainCutVsSplit.tla OLCChainCutVsSplit_BugDemo_PreFix.cfg "Invariant NoLostInsert is violated"
run_bugdemo "Stage 13: absent key ending inside a prefix" OLCPrefixRewrite.tla OLCPrefixRewrite_BugDemo_KeyEndAbsent.cfg "Invariant NoKeyOverrun is violated"
run_bugdemo "Stage 13: try_seek of an absent prefix key" OLCPrefixRewrite.tla OLCPrefixRewrite_BugDemo_SeekKeyEndAbsent.cfg "Invariant NoKeyOverrun is violated"
run_bugdemo "Stage 13: try_seek without the survivor lock" OLCPrefixRewrite.tla OLCPrefixRewrite_BugDemo_SeekNoSurvivorLock.cfg "Invariant NoStaleDepthResult is violated"
run_bugdemo "Stage 14: chain relock without link check" OLCChainCutVsSplit.tla OLCChainCutVsSplit_BugDemo_NoLinkCheck.cfg "Invariant NoLostInsert is violated"
run_bugdemo "Stage 15: re-seek to the modified keybuf_" OLCIterReseek.tla OLCIterReseek_BugDemo.cfg "Invariant Monotonic is violated"
run_bugdemo "Stage 15: prior() re-seek to the modified keybuf_" OLCIterReseek.tla OLCIterReseek_Prior_BugDemo.cfg "Invariant NoSkipStable is violated"
run_bugdemo "Stage 16: collapse waits for the survivor (deadlock)" OLCCollapseSurvivorLock.tla OLCCollapseSurvivorLock_BugDemo_Wait.cfg "Deadlock reached"
run_bugdemo "Stage 16: cut-point parent released first (livelock)" OLCCollapseSurvivorLock.tla OLCCollapseSurvivorLock_BugDemo_ReleaseCppFirst.cfg "Temporal property BothFinish was violated"
run_bugdemo "Stage 16: grandparent before survivor (livelock)" OLCCollapseSurvivorLock.tla OLCCollapseSurvivorLock_BugDemo_GrandparentFirst.cfg "Temporal property BothFinish was violated"
run_bugdemo "Stage 17: scan step without C2" OLCIterScanCollapse.tla OLCIterScanCollapse_BugDemo.cfg "Invariant Complete is violated"
run_bugdemo "Stage 17: scan step without C2 (leaf nodes)" OLCIterScanCollapse.tla OLCIterScanCollapse_Leaf_BugDemo.cfg "Invariant Complete is violated"
run_bugdemo "Stage 17: scan step without C3" OLCIterScanCollapse.tla OLCIterScanCollapse_BugDemo_C3.cfg "Invariant Complete is violated"
run_bugdemo "Stage 18: seek without the second root check" OLCSeekRoot.tla OLCSeekRoot_BugDemo.cfg "Invariant ActsOnRoot is violated"
run_bugdemo "Stage 19: #850 extra pop before the walk (forward)" OLCSeekMiss.tla OLCSeekMiss_BugDemo.cfg "Invariant SeqCorrect is violated"
run_bugdemo "Stage 19: #850 extra pop before the walk (reverse)" OLCSeekMiss.tla OLCSeekMiss_Rev_BugDemo.cfg "Invariant SeqCorrect is violated"
run_bugdemo "Stage 19: walk without its validation" OLCSeekMiss.tla OLCSeekMiss_BugDemo_NoWalkCheck.cfg "Invariant ValidatedReads is violated"
run_bugdemo "Stage 20: erase without the version check" OLCUpsertErase.tla OLCUpsertErase_BugDemo.cfg "Invariant CASSafety is violated"
run_bugdemo "Stage 20: restart on a version match (livelock)" OLCUpsertErase.tla OLCUpsertErase_BugDemo_RestartOnMatch.cfg "Temporal property UpsertProgress was violated"
run_bugdemo "H10: value bit read after last check" OLCRemoveDescent.tla OLCRemoveDescent_BugDemo.cfg "Invariant NoDereferenceNonPointer is violated"
echo
echo "=== Reachability guards (each must be violated, or its config is vacuous) ==="
run_bugdemo "H10: insert restarts the reader" OLCRemoveDescent.tla OLCRemoveDescent_Reach.cfg "Invariant ReachInsertRestart is violated"
run_bugdemo "Stage 13: get catches a stale compare" OLCPrefixRewrite.tla OLCPrefixRewrite_Reach.cfg "Invariant ReachStaleRestart is violated"
run_bugdemo "Stage 13: upsert catches a stale compare" OLCPrefixRewrite.tla OLCPrefixRewrite_Upsert_Reach.cfg "Invariant ReachStaleRestart is violated"
run_bugdemo "Stage 13: chain remove catches a stale compare" OLCPrefixRewrite.tla OLCPrefixRewrite_RemoveChain_Reach.cfg "Invariant ReachStaleRestart is violated"
run_bugdemo "Stage 13: a writer restarts for the other" OLCPrefixRewrite.tla OLCPrefixRewrite_Retry_Reach.cfg "Invariant ReachWriterRetry is violated"
run_bugdemo "Stage 13: collapse restarts without waiting" OLCPrefixRewrite.tla OLCPrefixRewrite_NoWait_Reach.cfg "Invariant ReachNoWaitRestart is violated"
run_bugdemo "Stage 13: try_seek catches a stale compare" OLCPrefixRewrite.tla OLCPrefixRewrite_Seek_Reach.cfg "Invariant ReachStaleRestart is violated"
run_bugdemo "Stage 14: root chain cut restarts after a split" OLCChainCutVsSplit.tla OLCChainCutVsSplit_Reach.cfg "Invariant ReachRestartAfterSplit is violated"
run_bugdemo "Stage 14: root shrink restarts after a split" OLCChainCutVsSplit.tla OLCChainCutVsSplit_Shrink_Reach.cfg "Invariant ReachRestartAfterSplit is violated"
run_bugdemo "Stage 14: inner shrink restarts after a split" OLCChainCutVsSplit.tla OLCChainCutVsSplit_InnerShrink_Reach.cfg "Invariant ReachRestartAfterSplit is violated"
run_bugdemo "Stage 15: next() re-seeks" OLCIterReseek.tla OLCIterReseek_Reach.cfg "Invariant ReachReseek is violated"
run_bugdemo "Stage 15: prior() re-seeks" OLCIterReseek.tla OLCIterReseek_Prior_Reach.cfg "Invariant ReachReseek is violated"
run_bugdemo "Stage 16: a cut restarts without waiting" OLCCollapseSurvivorLock.tla OLCCollapseSurvivorLock_Reach.cfg "Invariant ReachNoWaitRestart is violated"
run_bugdemo "Stage 17: C2 restarts on shifted slots" OLCIterScanCollapse.tla OLCIterScanCollapse_Reach.cfg "Invariant ReachShiftRestart is violated"
run_bugdemo "Stage 17: C2 restarts on shifted slots (leaf nodes)" OLCIterScanCollapse.tla OLCIterScanCollapse_Leaf_Reach.cfg "Invariant ReachShiftRestart is violated"
run_bugdemo "Stage 17: C2 restarts on a shift of a min-size I4" OLCIterScanCollapse.tla OLCIterScanCollapse_ShiftB_Reach.cfg "Invariant ReachShiftBRestart is violated"
run_bugdemo "Stage 17: scan restarts on a collapsed I4" OLCIterScanCollapse.tla OLCIterScanCollapse_Collapse_Reach.cfg "Invariant ReachCollapseRestart is violated"
run_bugdemo "Stage 18: the second root check restarts a seek" OLCSeekRoot.tla OLCSeekRoot_Reach.cfg "Invariant ReachRP2Restart is violated"
run_bugdemo "Stage 19: a seek-miss walk pops while a writer runs" OLCSeekMiss.tla OLCSeekMiss_Reach.cfg "Invariant ReachWalkWithWriter is violated"
run_bugdemo "Stage 19: a walk ancestor check restarts the seek" OLCSeekMiss.tla OLCSeekMiss_Restart_Reach.cfg "Invariant ReachWalkRestart is violated"
run_bugdemo "Stage 20: UpsertProgress has a fair behavior" OLCUpsertErase.tla OLCUpsertErase_Reach.cfg "Temporal property ReachFairBehavior was violated"
for cfg in *.cfg; do
	# Under a CONSTRAINT or ACTION_CONSTRAINT, TLC can drop every fair
	# behavior, and then a temporal property passes without checking anything.
	# TLC reads a keyword anywhere on a line, so match words outside \*
	# comments.  Write config comments with \*: a keyword inside (* *) would
	# fail this check.
	cfg_uncommented=$(sed 's/\\\*.*//' "$cfg")
	if grep -qwE 'PROPERT(Y|IES)' <<<"$cfg_uncommented" &&
		grep -qwE '(ACTION_)?CONSTRAINTS?' <<<"$cfg_uncommented"; then
		config_fail "$cfg" "PROPERTY UNDER CONSTRAINT"
	fi
	case "$RAN" in
	*" $cfg "*) ;;
	*) config_fail "$cfg" "NOT RUN" ;;
	esac
done
echo
if [ $FAIL -eq 0 ]; then
	echo -e "${GREEN}All stages passed!${NC}"
else
	echo -e "${RED}Some stages failed.${NC}"
	exit 1
fi
