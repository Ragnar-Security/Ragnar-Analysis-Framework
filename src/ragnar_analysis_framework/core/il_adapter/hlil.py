"""Binary Ninja HLIL adapter for the analysis Engine.

This module implements `ILAdapter[V]` for Binary Ninja's High Level IL.
HLIL differs from LLIL and MLIL in two important ways:

* **Structured control flow.** HLIL has `HLIL_IF`, `HLIL_DO_WHILE`,
  `HLIL_WHILE`, `HLIL_FOR`, `HLIL_SWITCH`, and `HLIL_BLOCK`. Unlike
  LLIL/MLIL (which have only flat GOTO/IF targets), HLIL nests control
  in tree-shaped operands. The Engine's `(function, index)` contract
  expects a flat integer-indexed instruction list, and the HLIL function
  is in fact gapless and flat via `function[i]` -- but IF/DO-WHILE
  carry structured branch operands (HLIL_BLOCK containers) whose indices
  must be resolved back to flat integer targets.

* **Variable objects, not register names.** HLIL operates on `Variable`
  objects just like MLIL. We use each variable's `.name` as the key into
  `state.regs` -- the same dict[str, V] convention MLIL uses.

The adapter uses three helpers to resolve structured branch targets:

* `_collect_valid_idxs(node)` -- DFS gathering all `instr_index` values
  that are not UINT64_MAX (the sentinel value for HLIL_BLOCK containers).
* `_branch_start(operand)` -- the first flat instruction index in a
  branch operand, or None for an empty/NOP branch.
* `_join_point(if_inst)` -- the instruction index immediately after an
  IF statement (the merge point for both branches).

Checks on BN 5.3.9434 (hello + branchy fixtures) confirmed:
  - `fn.high_level_il` yields a flat, gapless, 0-based list;
  - `hlil[i]` is the instruction at that index;
  - `HLIL_BLOCK` containers have `instr_index == UINT64_MAX`
    ((1<<64)-1) and a `.body` list of child instructions;
  - HLIL_IF/DO_WHILE/WHILE/FOR sit at their own flat index in the list;
  - HLIL `Variable` storage `.storage` uses sentinel 0x80000000 on
    temporaries, so key by `.name` always (same as MLIL).

Shared machinery (step / _eval dispatch, logging, `_binop`) lives in
`_visitor_base._VisitorAdapter`. This module only owns the
HLIL-specific `visit_hlil_*` methods.

Import-time policy: this module must remain importable without
`binaryninja`. All BN types are kept behind `TYPE_CHECKING`; logging
goes through lazy shims inherited from `_visitor_base`.
"""

from __future__ import annotations

from typing import Optional

from ragnar_analysis_framework.core.arch import resolve_call_abi
from ragnar_analysis_framework.core.domain.base import V
from ragnar_analysis_framework.core.engine import StepResult
from ragnar_analysis_framework.core.il_adapter._visitor_base import (
    _VisitorAdapter,
    _as_int,
    _get_function_at,
    _log_debug,
    _log_warn,
)
from ragnar_analysis_framework.core.procedures import (
    ProcedureRegistry,
    apply_summary_if_any,
    default_registry,
)

# Sentinel used by BN for HLIL_BLOCK containers (and other synthetic
# nodes) whose instr_index is not a real flat IL index. UINT64_MAX.
_INVALID_INDEX: int = (1 << 64) - 1

# Module-level cache for HLIL fall-through maps.
#
# KEY DESIGN — durable file identity, not object id():
#   BN creates a FRESH HighLevelILFunction wrapper on every `.high_level_il`
#   access; callee IL objects created during visit_hlil_call are freed when
#   the call frame pops.  CPython then reuses their id(), so keying by
#   id(il_function) causes cache hits for the WRONG (new) function on the
#   REUSED id — returning a stale map and silently misrouting fall-throughs.
#
#   Instead we use (view_identity, source_function_start, len(basic_blocks))
#   as the key.  Function start address is unique and stable per binary;
#   len(bb_list) disambiguates inlined/split variants sharing an entry
#   address; and the BinaryView identity (bv.file.filename, or as a
#   fallback id(view) when .file/.filename is unavailable) disambiguates two
#   binaries open in the SAME BN session that happen to have a function at
#   the same image-relative start with equal bb count.
#
#   Cross-session id-reuse residual (N2a): after a BinaryView is closed and
#   its wrapper reclaimed, CPython may reuse id(view) for a different object.
#   The durable filename key prevents this: bv.file.filename is a stable
#   string (the path on disk), not a transient Python object id.
#
#   view=None: caching under id(None) would share a bucket across all such
#   fakes in one process.  The key is None when view is None (bypassing the
#   cache), so test fakes are always computed fresh and never alias each other.
#
#   When source_function/view is unavailable (unit-test fakes without the
#   attr), we fall back to building the map without caching so fakes work.
_FALLTHROUGH_CACHE: dict[tuple[object, int, int], dict[int, int]] = {}
_FALLTHROUGH_CACHE_MAXSIZE: int = 256


def _hlil_stable_key(il_function) -> Optional[tuple[object, int, int]]:
    """Return a stable cache key for *il_function*, or ``None`` if unavailable.

    The key is ``(view_identity, source_function.start, len(basic_blocks))``:

    * ``view_identity`` — a durable string identity for the owning
      BinaryView, derived from ``bv.file.filename`` when reachable.  This
      avoids the narrow cross-session CPython id-reuse residual: after a
      BinaryView is reclaimed, its ``id()`` may be reused by an unrelated
      object, causing a stale-map cache hit.  A filename string is stable
      for the lifetime of the process and across BinaryView wrapper churn.
      Falls back to ``id(view)`` when ``.file.filename`` is unavailable
      (e.g. in-memory BVs without a backing file), which is safe as long
      as the BinaryView is live.
    * ``view is None`` → return ``None`` (bypass cache).  Fakes that set
      ``view=None`` used to share the ``id(None)`` bucket.  Returning None
      here keeps them on the uncached path (map recomputed on every call),
      which is the correct behaviour for test fakes.
    * ``source_function.start`` is unique per binary function.
    * ``len(basic_blocks)`` disambiguates inlined/split variants.

    Returns ``None`` for unit-test fakes that lack ``.source_function`` or
    ``.basic_blocks`` — callers must handle the uncached path.
    """
    try:
        sf = getattr(il_function, "source_function", None)
        bbs = getattr(il_function, "basic_blocks", None)
        if sf is None or bbs is None:
            return None
        view = getattr(sf, "view", None)
        # view is None -> bypass cache (don't bucket under id(None)).
        if view is None:
            return None
        # N2a: prefer durable filename over transient id().
        file_obj = getattr(view, "file", None)
        filename = getattr(file_obj, "filename", None) if file_obj is not None else None
        if isinstance(filename, str) and filename:
            view_identity: object = filename
        else:
            # Fallback: id(view) — safe when the view is still live (its id
            # cannot be reclaimed while the cache entry that references it
            # is reachable), but not durable across cross-session view churn.
            view_identity = id(view)
        return (view_identity, int(sf.start), len(list(bbs)))
    except Exception:
        return None


def _hlil_fallthrough_map(il_function) -> dict[int, int]:
    """Return a map from last-flat-index-in-BB to CFG successor start.

    Only basic blocks with exactly ONE outgoing FORWARD edge are included.
    Blocks excluded by design:

    * 0 edges (exit / RET blocks) — no successor to jump to.
    * 2+ edges (IF / DO_WHILE / SWITCH) — the visitor already carries an
      explicit ``next_index``; the bare-fall-through guard won't consult
      the map for these instructions.
    * 1 edge that is a BACK-EDGE (unconditional loop latch) — redirecting
      a bare fall-through at the loop latch would loop unconditionally,
      skipping the loop condition.  BN marks these with
      ``edge.back_edge == True``.  As an additional safety net for fakes /
      older BN versions, we also exclude edges where
      ``target.start <= bb.start`` (target precedes source → back/self).

    Caching uses a STABLE key ``(source_function.start, bb_count)`` rather
    than ``id(il_function)`` to avoid id-reuse bugs (BN creates a new
    wrapper object on every ``.high_level_il`` access; CPython reuses the
    id after GC, causing stale map hits for the wrong function).  When the
    stable key is unavailable (unit-test fakes), the map is computed fresh
    on every call (no caching).

    BN's ``HighLevelILFunction.basic_blocks`` exposes the flat BB list;
    each BB has ``.start`` / ``.end`` (half-open flat-index range) and
    ``.outgoing_edges`` returning ``HighLevelILBasicBlockEdge`` objects
    with ``.target``, ``.back_edge``, and ``.fall_through`` attributes.

    This function is importable without BN: when ``il_function`` has no
    ``.basic_blocks`` attribute (a unit-test fake), it returns ``{}``.
    """
    cache_key = _hlil_stable_key(il_function)
    if cache_key is not None and cache_key in _FALLTHROUGH_CACHE:
        return _FALLTHROUGH_CACHE[cache_key]

    out: dict[int, int] = {}
    bbs = getattr(il_function, "basic_blocks", None)
    if bbs is not None:
        try:
            for bb in bbs:
                edges = list(bb.outgoing_edges)
                if len(edges) == 1:
                    edge = edges[0]
                    # Exclude back-edges: they loop back to an earlier BB
                    # (unconditional loop latch) and must NOT be treated as
                    # linear fall-throughs.  BN labels these with back_edge=True;
                    # the target.start <= bb.start heuristic is a safety net
                    # for fakes or BN builds where back_edge is absent.
                    is_back = getattr(edge, "back_edge", False)
                    if not is_back and edge.target.start > bb.start:
                        last_idx = bb.end - 1
                        out[last_idx] = edge.target.start
        except Exception:
            # Defensive: if BN raises (e.g. no CFG yet), return empty map.
            out = {}

    # Cache only when we have a stable key (real BN objects).
    if cache_key is not None:
        if len(_FALLTHROUGH_CACHE) >= _FALLTHROUGH_CACHE_MAXSIZE:
            oldest = next(iter(_FALLTHROUGH_CACHE))
            del _FALLTHROUGH_CACHE[oldest]
        _FALLTHROUGH_CACHE[cache_key] = out
    return out


# ----------------------------------------------------------------------
# Branch-target resolution helpers.
# These deal with the HLIL tree structure to produce flat instr_index
# integers suitable for the Engine's next_index contract.
# They are pure-Python and BN-object-duck-typed (any object with
# .operation.name, .instr_index, .body satisfies them), which is why
# they can be unit-tested without BN installed.
# ----------------------------------------------------------------------

def _collect_valid_idxs(node) -> list[int]:
    """DFS gathering all `instr_index` values that are not UINT64_MAX.

    `node` may be any HLIL instruction node. If `node` is a HLIL_BLOCK
    (instr_index == UINT64_MAX) its `.body` is recursively searched.
    Returns a sorted list of all concrete instruction indices found at
    or under `node`.
    """
    results: list[int] = []
    _collect_valid_idxs_into(node, results)
    return results


def _collect_valid_idxs_into(node, results: list[int]) -> None:
    """In-place DFS helper for `_collect_valid_idxs`."""
    idx = getattr(node, "instr_index", _INVALID_INDEX)
    op_name = getattr(getattr(node, "operation", None), "name", "")
    if op_name == "HLIL_BLOCK":
        # HLIL_BLOCK is a container; recurse into its body.
        body = getattr(node, "body", [])
        for child in body:
            _collect_valid_idxs_into(child, results)
    elif idx != _INVALID_INDEX:
        results.append(idx)
        # Also recurse into operands so we capture targets nested within
        # loop/if bodies that happen to be non-block nodes.
        for operand in getattr(node, "operands", []):
            if hasattr(operand, "operation"):
                _collect_valid_idxs_into(operand, results)
    # If idx == _INVALID_INDEX and it's not HLIL_BLOCK, it's a synthetic
    # node we can't map to a flat index; skip it.


def _branch_start(operand) -> Optional[int]:
    """Return the first flat instr_index in a branch operand, or None.

    `operand` is the `true` or `false` operand of an HLIL_IF (or the
    `body` operand of HLIL_DO_WHILE / HLIL_WHILE / HLIL_FOR).

    * If `operand` is None (empty branch) -> None.
    * If `operand` is HLIL_BLOCK (instr_index == UINT64_MAX):
        DFS into `.body` and return the minimum valid child instr_index.
        If the body is empty or all children are UINT64_MAX -> None.
    * Otherwise: return operand.instr_index if it is a valid index,
        else None.
    """
    if operand is None:
        return None
    op_name = getattr(getattr(operand, "operation", None), "name", "")
    if op_name == "HLIL_BLOCK":
        idxs = _collect_valid_idxs(operand)
        return min(idxs) if idxs else None
    idx = getattr(operand, "instr_index", _INVALID_INDEX)
    return idx if idx != _INVALID_INDEX else None


def _join_point(if_inst) -> int:
    """Return the instruction index immediately after an HLIL_IF.

    The join point is defined as `max(all valid indices in true+false
    branches) + 1`. If no valid indices exist inside either branch,
    we fall back to `if_inst.instr_index + 1` (the flat fall-through).

    This gives us the synthetic merge-point index the engine will
    arrive at after either branch finishes falling through its body.
    """
    true_operand = getattr(if_inst, "true", None)
    false_operand = getattr(if_inst, "false", None)

    all_idxs: list[int] = []
    for operand in (true_operand, false_operand):
        if operand is not None:
            all_idxs.extend(_collect_valid_idxs(operand))

    if all_idxs:
        return max(all_idxs) + 1
    return if_inst.instr_index + 1


# ----------------------------------------------------------------------
# HLILAdapter
# ----------------------------------------------------------------------

class HLILAdapter(_VisitorAdapter[V]):
    """HLIL visitor that satisfies the Engine's `ILAdapter[V]` Protocol.

    Stateless apart from the implicit visitor table (`getattr` over
    `visit_hlil_<op>`). One instance can serve many engine runs.

    Structured HLIL control flow (HLIL_IF, HLIL_DO_WHILE) is handled by
    resolving branch targets from the nested HLIL_BLOCK operands back to
    flat integer indices that the Engine's `next_index` mechanism can
    follow. The Engine's `(function, index)` contract is preserved
    verbatim: every visitor either falls through (StepResult()), jumps
    to a concrete flat index (StepResult(next_index=N)), or signals
    return/call (StepResult(is_return=True) / StepResult(call_target=...)).

    Variable reads/writes use `state.regs` keyed by `variable.name`,
    exactly as MLILAdapter does for MLIL Variables.
    """

    _visit_prefix = "hlil"

    def __init__(self, registry: Optional[ProcedureRegistry] = None) -> None:
        super().__init__()
        self.registry: ProcedureRegistry = (
            registry if registry is not None else default_registry()
        )

    # ------------------------------------------------------------------
    # Constants
    # ------------------------------------------------------------------
    def visit_hlil_const(self, state, inst, index):
        return state.domain.const(inst.constant, inst.size)

    def visit_hlil_const_ptr(self, state, inst, index):
        return state.domain.const_ptr(inst.constant, inst.size)

    def visit_hlil_import(self, state, inst, index):
        # HLIL_IMPORT is a pointer to an import thunk; treat as const_ptr.
        return state.domain.const_ptr(inst.constant, inst.size)

    # ------------------------------------------------------------------
    # Variable / memory reads
    # ------------------------------------------------------------------
    def visit_hlil_var(self, state, inst, index):
        # `inst.var` is a BN `Variable`; `.name` is the stable string.
        # Per-function HLIL variable names are frame-scoped exactly like
        # MLIL (see MLILAdapter.visit_mlil_var) so a callee cannot clobber
        # the caller's same-named variable across a call.
        variable = inst.var
        key = state.var_scope, variable.name
        if key not in state.regs and getattr(variable, "is_parameter_variable", False):
            if variable.source_type.name == "RegisterVariableSourceType":
                # The caller passed it in a register.
                register = state.bv.arch.get_reg_name(variable.storage)
                if register in state.regs:
                    size = inst.size or variable.type.width
                    state.regs[key] = state.domain.zext(state.regs[register], size, size)
        return state.get_scoped_reg(variable.name)

    def visit_hlil_deref(self, state, inst, index):
        # HLIL_DEREF as an expression is a memory read: eval inst.src
        # (the address expression) and load from that address.
        # Mirrors MLIL_LOAD.
        #
        # NOTE: under SymbolicDomain / symbex, `_SymbexAdapter._install_load_intercepts`
        # replaces this bound method on the adapter *instance* at construction time
        # to route symbolic addresses through the strategy layer instead of returning
        # undef.  This method is called only for concrete addresses in that context.
        addr = self._eval(state, inst.src)
        if addr is None:
            _log_warn("HLILAdapter.visit_hlil_deref: address eval returned None")
            return state.domain.undef(inst.size)
        concrete_addr = state.domain.try_concretize(addr)
        if concrete_addr is None:
            _log_debug(
                f"HLILAdapter.visit_hlil_deref: symbolic address at index "
                f"{index}; returning undef({inst.size})"
            )
            return state.domain.undef(inst.size)
        return state.load(concrete_addr, inst.size)

    # ------------------------------------------------------------------
    # Arithmetic / bitwise — HLIL op names are identical to MLIL.
    # ------------------------------------------------------------------
    def visit_hlil_add(self, state, inst, index):
        return self._binop(state, inst, "add")

    def visit_hlil_sub(self, state, inst, index):
        return self._binop(state, inst, "sub")

    def visit_hlil_and(self, state, inst, index):
        return self._binop(state, inst, "and_")

    def visit_hlil_or(self, state, inst, index):
        return self._binop(state, inst, "or_")

    def visit_hlil_xor(self, state, inst, index):
        return self._binop(state, inst, "xor")

    def visit_hlil_mul(self, state, inst, index):
        return self._binop(state, inst, "mul")

    # Shifts.
    def visit_hlil_lsl(self, state, inst, index):
        return self._shift(state, inst, "shl")

    def visit_hlil_lsr(self, state, inst, index):
        return self._shift(state, inst, "lshr")

    def visit_hlil_asr(self, state, inst, index):
        return self._shift(state, inst, "ashr")

    # Division / remainder.
    def visit_hlil_divu(self, state, inst, index):
        return self._binop(state, inst, "divu")

    def visit_hlil_divs(self, state, inst, index):
        return self._binop(state, inst, "divs")

    def visit_hlil_modu(self, state, inst, index):
        return self._binop(state, inst, "modu")

    def visit_hlil_mods(self, state, inst, index):
        return self._binop(state, inst, "mods")

    # Unary.
    def visit_hlil_neg(self, state, inst, index):
        operand = self._eval(state, inst.operands[0])
        if operand is None:
            return None
        return state.domain.neg(operand, inst.size)

    def visit_hlil_not(self, state, inst, index):
        operand = self._eval(state, inst.operands[0])
        if operand is None:
            return None
        return state.domain.not_(operand, inst.size)

    # Width conversions. BN gives the source width via `inst.src.size`
    # and the destination width via `inst.size`.
    def visit_hlil_sx(self, state, inst, index):
        operand = self._eval(state, inst.src)
        if operand is None:
            return None
        return state.domain.sext(operand, inst.src.size, inst.size)

    def visit_hlil_zx(self, state, inst, index):
        operand = self._eval(state, inst.src)
        if operand is None:
            return None
        return state.domain.zext(operand, inst.src.size, inst.size)

    # ------------------------------------------------------------------
    # Comparisons
    # ------------------------------------------------------------------
    def visit_hlil_cmp_e(self, state, inst, index):
        return self._binop(state, inst, "cmp_eq")

    def visit_hlil_cmp_ne(self, state, inst, index):
        return self._binop(state, inst, "cmp_ne")

    def visit_hlil_cmp_slt(self, state, inst, index):
        return self._binop(state, inst, "cmp_slt")

    def visit_hlil_cmp_sle(self, state, inst, index):
        return self._binop(state, inst, "cmp_sle")

    def visit_hlil_cmp_sgt(self, state, inst, index):
        return self._binop(state, inst, "cmp_sgt")

    def visit_hlil_cmp_sge(self, state, inst, index):
        return self._binop(state, inst, "cmp_sge")

    def visit_hlil_cmp_ult(self, state, inst, index):
        return self._binop(state, inst, "cmp_ult")

    def visit_hlil_cmp_ule(self, state, inst, index):
        return self._binop(state, inst, "cmp_ule")

    def visit_hlil_cmp_ugt(self, state, inst, index):
        return self._binop(state, inst, "cmp_ugt")

    def visit_hlil_cmp_uge(self, state, inst, index):
        return self._binop(state, inst, "cmp_uge")

    # ------------------------------------------------------------------
    # Effects — variable / memory writes, control flow
    # ------------------------------------------------------------------

    def visit_hlil_var_init(self, state, inst, index):
        """HLIL_VAR_INIT: dest is a bare Variable (like MLIL_SET_VAR)."""
        value = self._eval(state, inst.src)
        if value is None:
            _log_warn(
                f"HLILAdapter.visit_hlil_var_init: skipping write to "
                f"{inst.dest.name} (rhs evaluated to None)"
            )
            return StepResult()
        state.set_scoped_reg(inst.dest.name, value)
        return StepResult()

    def visit_hlil_var_declare(self, state, inst, index):
        """HLIL_VAR_DECLARE: no-op (just a declaration, no value yet)."""
        return StepResult()

    def visit_hlil_assign(self, state, inst, index):
        """HLIL_ASSIGN: the HLIL analog of the LLIL SET_REG-vs-STORE split.

        `inst.dest` is an expression node. Dispatch on its operation:
        * HLIL_VAR -> register write (like MLIL_SET_VAR).
        * HLIL_DEREF / HLIL_ARRAY_INDEX -> memory store (eval address,
          try_concretize, then state.store).
        """
        dest = inst.dest
        dest_op = getattr(getattr(dest, "operation", None), "name", "")

        value = self._eval(state, inst.src)
        if value is None:
            _log_warn(
                "HLILAdapter.visit_hlil_assign: skipping assignment "
                "(rhs evaluated to None)"
            )
            return StepResult()

        if dest_op == "HLIL_VAR":
            # Register / variable write (frame-scoped, same as MLIL_SET_VAR).
            state.set_scoped_reg(dest.var.name, value)
            return StepResult()

        if dest_op in ("HLIL_DEREF", "HLIL_ARRAY_INDEX"):
            # Memory store: evaluate the address sub-expression.
            if dest_op == "HLIL_DEREF":
                addr_expr = dest.src
            else:
                # HLIL_ARRAY_INDEX: address is base + index*elem_size,
                # but for now we just log and degrade (the read side has
                # the same treatment). If BN computes this as a flat
                # address in `dest.src`, we could lift it here; this has
                # not been verified for array_index, so degrade
                # safely.
                _log_debug(
                    f"HLILAdapter.visit_hlil_assign: HLIL_ARRAY_INDEX store "
                    f"at index {index}; degrading to no-op"
                )
                return StepResult()
            addr = self._eval(state, addr_expr)
            if addr is None:
                _log_warn(
                    f"HLILAdapter.visit_hlil_assign: HLIL_DEREF store address "
                    f"at index {index} evaluated to None; skipping"
                )
                return StepResult()
            concrete_addr = state.domain.try_concretize(addr)
            if concrete_addr is None:
                _log_debug(
                    f"HLILAdapter.visit_hlil_assign: symbolic address at index "
                    f"{index}; skipping store (no-op)"
                )
                return StepResult()
            state.store(concrete_addr, value, inst.size)
            return StepResult()

        # Unknown dest shape: degrade.
        _log_warn(
            f"HLILAdapter.visit_hlil_assign: unrecognised dest op "
            f"{dest_op!r} at index {index}; skipping"
        )
        return StepResult()

    # ------------------------------------------------------------------
    # Graceful-degrade stubs for expression nodes that appear on the
    # left-hand side or as sub-expressions but are not yet modeled.
    # ------------------------------------------------------------------

    def visit_hlil_address_of(self, state, inst, index):
        _log_debug(f"HLILAdapter: HLIL_ADDRESS_OF at index {index}; degrading to undef")
        size = getattr(inst, "size", 0)
        if size <= 0:
            return None
        return state.domain.undef(size)

    def visit_hlil_array_index(self, state, inst, index):
        """HLIL_ARRAY_INDEX on the read side: degrade to undef."""
        _log_debug(
            f"HLILAdapter: HLIL_ARRAY_INDEX read at index {index}; "
            f"degrading to undef"
        )
        size = getattr(inst, "size", 0)
        if size <= 0:
            return None
        return state.domain.undef(size)

    def visit_hlil_struct_field(self, state, inst, index):
        _log_debug(
            f"HLILAdapter: HLIL_STRUCT_FIELD at index {index}; degrading to undef"
        )
        size = getattr(inst, "size", 0)
        if size <= 0:
            return None
        return state.domain.undef(size)

    def visit_hlil_intrinsic(self, state, inst, index):
        """HLIL_INTRINSIC: degrade gracefully whether used as a statement or expression.

        HLIL_INTRINSIC can appear as a top-level statement (e.g. a compiler
        builtin that has a side effect) or as a sub-expression value. We detect
        the context by checking the `index` sentinel:
          * `index == -1`: called from `_eval` as an expression -> return undef.
          * `index >= 0`: called from `step` as a statement -> return StepResult().

        Note: HLIL_INTRINSIC nodes sometimes have `size == 0` (they produce no
        usable value). In that case we return `None` from the expression path so
        the caller's None-tolerance kicks in rather than trying to create a
        zero-width domain value (which z3 rejects with a BitVecSort error).
        """
        _log_debug(
            f"HLILAdapter: HLIL_INTRINSIC at index {index}; degrading"
        )
        if index == -1:
            # Expression context: return undef so the caller can keep going.
            size = getattr(inst, "size", 0)
            if size <= 0:
                # Zero-sized intrinsic: no usable value; caller will treat None
                # as "unimplemented" and either skip the write or return undef.
                return None
            return state.domain.undef(size)
        # Statement context: fall through with no effect.
        return StepResult()

    def visit_hlil_undef(self, state, inst, index):
        size = getattr(inst, "size", 0)
        if size <= 0:
            return None
        return state.domain.undef(size)

    def visit_hlil_unimpl(self, state, inst, index):
        _log_debug(
            f"HLILAdapter: HLIL_UNIMPL at index {index}; degrading"
        )
        if index == -1:
            size = getattr(inst, "size", 0)
            if size <= 0:
                return None
            return state.domain.undef(size)
        return StepResult()

    # ------------------------------------------------------------------
    # Control flow
    # ------------------------------------------------------------------

    def visit_hlil_nop(self, state, inst, index):
        return StepResult()

    def visit_hlil_if(self, state, inst, index):
        """HLIL_IF: resolve true/false targets from structured HLIL_BLOCK operands.

        Branch-target resolution uses `_branch_start` and `_join_point`
        (defined at module level) to convert the nested HLIL tree back to
        flat instruction indices the Engine can follow.

        When the condition is symbolic (is_true -> None), we default to the
        True branch and emit a debug warning. The `_SymbexAdapter` in
        analyses/symbex.py intercepts HLIL_IF before this visitor fires (via
        _IF_OPS) so the symbex driver sees the fork; this fallback only applies
        when the concrete or taint domain is in play.
        """
        comparison = self._eval(state, inst.condition)
        truth: Optional[bool]
        if comparison is None:
            truth = None
        else:
            truth = state.domain.is_true(comparison)

        # An empty branch arm (BN emits `if (cond) {} else {...}`) yields
        # None from _branch_start. Both arms fall back to the JOIN POINT,
        # never to `index + 1`: for an empty true arm, `index + 1` is the
        # first else-body instruction, so the true edge would wrongly run
        # the else body. _join_point is the merge index past both arms.
        tr = _branch_start(inst.true)
        true_target = tr if tr is not None else _join_point(inst)
        fr = _branch_start(inst.false)
        false_target = fr if fr is not None else _join_point(inst)

        if truth is True:
            target = true_target
        elif truth is False:
            target = false_target
        else:
            # Undecidable (symbolic). Default to True branch and warn.
            # The _SymbexAdapter and _ConcolicAdapter intercept HLIL_IF
            # first so this code runs only for non-symbolic domains.
            _log_warn(
                f"HLILAdapter.visit_hlil_if: undecidable branch at "
                f"index {index}; taking True edge"
            )
            target = true_target

        return StepResult(next_index=target)

    def visit_hlil_do_while(self, state, inst, index):
        """HLIL_DO_WHILE: loop-back or fall-through.

        The DO_WHILE node sits at the END of the loop body in the flat
        instruction list. The body statements precede it and fall through into
        this node. On True, we loop back to the start of the body; on False
        (or unknown/symbolic), we fall through to index+1 (exit).
        """
        comparison = self._eval(state, inst.condition)
        truth: Optional[bool]
        if comparison is None:
            truth = None
        else:
            truth = state.domain.is_true(comparison)

        # body_start: the minimum flat index inside the loop body.
        body = getattr(inst, "body", None)
        body_start: Optional[int] = None
        if body is not None:
            # inst.body is the HLIL_BLOCK containing the body instructions.
            body_children = getattr(body, "body", None)
            if body_children:
                idxs: list[int] = []
                for child in body_children:
                    _collect_valid_idxs_into(child, idxs)
                if idxs:
                    body_start = min(idxs)

        if truth is True:
            # Loop back to body start.
            target = body_start if body_start is not None else index + 1
            return StepResult(next_index=target)
        # False or undecidable: exit the loop (fall through).
        # The _SymbexAdapter/_ConcolicAdapter intercept HLIL_DO_WHILE
        # before this visitor fires when the domain is symbolic/concolic,
        # so this code path only runs under concrete or taint domains. For
        # those domains, a symbolic/undecidable condition is genuinely
        # unusual; note at debug level (not warn) since the driver handles
        # the forking case correctly.
        if truth is None:
            _log_debug(
                f"HLILAdapter.visit_hlil_do_while: undecidable loop condition at "
                f"index {index}; taking exit edge (concrete/taint domain)"
            )
        return StepResult()

    def visit_hlil_while(self, state, inst, index):
        """HLIL_WHILE: fall-through degrade for concrete/taint domains.

        Under symbolic/concolic domains, _SymbexAdapter/_ConcolicAdapter
        intercept HLIL_WHILE before this visitor fires and handle the
        fork/trace-recording. This visitor only runs for ConcreteDomain
        and TaintDomain, where a WHILE node without a HLIL_IF equivalent
        means we simply fall through to the next instruction (exit the
        loop body on the first encounter). A debug log is emitted.
        """
        _log_debug(
            f"HLILAdapter: HLIL_WHILE at index {index} reached in "
            f"concrete/taint domain; falling through to exit edge"
        )
        return StepResult()

    def visit_hlil_for(self, state, inst, index):
        """HLIL_FOR: fall-through degrade for concrete/taint domains.

        Same rationale as visit_hlil_while: the driver wrapper intercepts
        this before the inner adapter fires under symbolic/concolic domains.
        """
        _log_debug(
            f"HLILAdapter: HLIL_FOR at index {index} reached in "
            f"concrete/taint domain; falling through to exit edge"
        )
        return StepResult()

    def visit_hlil_switch(self, state, inst, index):
        """HLIL_SWITCH: stub that logs and degrades (not in fixtures)."""
        _log_warn(
            f"HLILAdapter: HLIL_SWITCH at index {index} not fully implemented; "
            f"falling through (may produce incorrect path)"
        )
        return StepResult()

    def visit_hlil_goto(self, state, inst, index):
        # HLIL_GOTO: target is a flat integer index (same as MLIL_GOTO).
        return StepResult(next_index=inst.dest)

    def visit_hlil_break(self, state, inst, index):
        """HLIL_BREAK: stub (not in fixtures); degrade."""
        _log_warn(
            f"HLILAdapter: HLIL_BREAK at index {index} not fully implemented; "
            f"falling through"
        )
        return StepResult()

    def visit_hlil_continue(self, state, inst, index):
        """HLIL_CONTINUE: stub (not in fixtures); degrade."""
        _log_warn(
            f"HLILAdapter: HLIL_CONTINUE at index {index} not fully implemented; "
            f"falling through"
        )
        return StepResult()

    # ------------------------------------------------------------------
    # Calls / returns
    # ------------------------------------------------------------------

    def visit_hlil_call(self, state, inst, index):
        """HLIL_CALL: like MLIL_CALL but callee IL is callee.high_level_il.

        HLIL_CALL can appear as a sub-expression (size==0, index==-1) when
        BN uses the call's return value inline. In that case we return None
        so the caller's None-tolerance swallows it (no StepResult leak).
        """
        if index == -1:
            # Expression context: the call's return value is used as a
            # sub-expression. We cannot push a frame here (no engine
            # dispatch), so degrade to None (caller treats as undef).
            _log_debug(
                "HLILAdapter.visit_hlil_call: call used as sub-expression "
                "(index==-1); returning None (caller's None-tolerance handles)"
            )
            return None
        self._call(state, inst, index)
        return StepResult()

    def _call(self, state, inst, index):
        """Apply the callee's summary, or record that the call had no effect."""
        target_value = self._eval(state, inst.dest)
        if target_value is None:
            _log_warn(
                f"HLILAdapter.visit_hlil_call: call target at index "
                f"{index} evaluated to None; falling through"
            )
            self._note_skipped_call(state, None)
            return
        # Summaries fire at ALL IL levels; descent is LLIL-only (gated here).
        # _get_function_at runs try_concretize unconditionally so a
        # SymbolicValue wrapping a concrete BitVecVal resolves correctly
        # for summary lookup at HLIL too.
        callee = _get_function_at(state, target_value)
        if callee is None:
            _log_warn(
                f"HLILAdapter.visit_hlil_call: no function at "
                f"{_as_int(target_value):#x}; falling through"
            )
            self._note_skipped_call(state, target_value)
            return
        # Try a procedure summary first. If one matches it has already
        # mutated state and we fall through (DO NOT push a frame).
        if apply_summary_if_any(state, callee, self.registry):
            return
        # HLIL black-boxes un-summarised callees by design — descent is
        # LLIL-only; summaries already applied above.  HLIL lifts away
        # the ABI register plumbing that makes LLIL descent tractable;
        # re-implementing argument-passing and return-value propagation
        # at HLIL level would add cost for no practical benefit.
        self._note_skipped_call(state, target_value, callee)

    def visit_hlil_tailcall(self, state, inst, index):
        """HLIL_TAILCALL: a call, and then a return into the caller's caller."""
        self._call(state, inst, index)
        return StepResult(is_return=True)

    def visit_hlil_ret(self, state, inst, index):
        ret_reg = resolve_call_abi(state).ret_reg
        if ret_reg is not None:
            values = [self._eval(state, source) for source in getattr(inst, "src", None) or ()]
            if values and values[0] is not None:
                state.set_reg(ret_reg, values[0])
            else:
                # Do not leave an argument there, which would look like a result.
                state.regs.pop(ret_reg, None)
        return StepResult(is_return=True)

    def visit_hlil_noret(self, state, inst, index):
        return StepResult(is_return=True)

    # ------------------------------------------------------------------
    # Fall-through correction — CFG-aware successor redirect
    # ------------------------------------------------------------------

    def step(self, state, function, index: int) -> StepResult:
        """Override _VisitorAdapter.step to fix HLIL flat-list fall-throughs.

        HLIL's flat instruction list is a PRE-ORDER TREE FLATTENING, so
        ``index + 1`` is NOT always the correct successor after a single-
        successor basic block.  Example: in branchy/_main the IF true-branch
        has only one instruction at flat-index 2; its join point is index 13,
        not 3.  Without this override the engine falls into the FALSE branch's
        body and explores the wrong path.

        Fix: after the visitor fires, if the result is a BARE FALL-THROUGH
        (no explicit jump, no return, no call-target), consult the cached
        ``_hlil_fallthrough_map`` for a CFG-derived successor.  If one exists
        for ``index``, return ``StepResult(next_index=successor)`` so the
        engine jumps there directly instead of doing ``curr_index += 1``.

        CRITICAL GUARD: the map is only consulted when the result is
        genuinely a fall-through — i.e. ``next_index is None AND not
        is_return AND call_target is None``.  This means:

        * HLIL_IF visitors already return an explicit ``next_index`` — the
          guard excludes them correctly.
        * DO_WHILE visitors (concrete/taint path) return either
          ``StepResult(next_index=body_start)`` (loop-back) or
          ``StepResult()`` (exit fall-through).  Only the exit case triggers
          the guard; in that case the DO_WHILE node is the last instruction
          of its BB (its BB has 2 edges so it is NOT in the map) — the guard
          fires but ``ft_map.get(index)`` returns ``None``, so the original
          ``StepResult()`` passes through unchanged.
        * The ``_SymbexAdapter`` wrapper's ``pending_fork`` lives on the
          wrapper, not here — its presence does not affect this guard.  The
          fall-through redirect fires first; the wrapper then picks up the
          normal-fall-through result and processes any pending fork.

        The function object passed in must expose a ``.basic_blocks``
        attribute for the map to be populated (real BN HighLevelILFunction
        objects do; unit-test fakes without it get an empty map).
        """
        result = super().step(state, function, index)

        # Only redirect bare fall-throughs.
        if result.next_index is None and not result.is_return and result.call_target is None:
            ft_map = _hlil_fallthrough_map(function)
            successor = ft_map.get(index)
            if successor is not None:
                return StepResult(next_index=successor)

        return result


__all__ = [
    "HLILAdapter",
    "_branch_start",
    "_collect_valid_idxs",
    "_hlil_fallthrough_map",
    "_hlil_stable_key",
    "_join_point",
]
