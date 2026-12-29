"""Vuln-class presets + a readable dangerous-flow report over taint.

This is the *explanation layer* that sits on top of the register-flow taint
engine in :mod:`ragnar_analysis_framework.analyses.taint`.  The engine answers
a precise but low-level question — "does a tainted register reach this callee's
arg register?" — and reports raw ``TaintHit`` records.  People studying
vulnerability classes don't think in terms of "x0 carries a label at the call
to ``_system``"; they think in terms of *command injection*, *format-string
bugs*, *buffer overflows*.  This module bridges that gap:

* A :class:`VulnPreset` names a vuln class, says *why* it's dangerous and *how*
  to fix it, and pins the **dangerous argument position** for each sink symbol
  (e.g. command-injection cares about ``system``'s first arg; a format-string
  bug is only a bug when the *format* arg is attacker-controlled — ``printf``
  arg 0, ``fprintf`` arg 1, ``snprintf`` arg 2).
* :func:`find_dangerous_flows` resolves each (symbol, dangerous-arg-index) pair
  into the concrete ABI arg register for the target arch, seeds the function's
  parameters as attacker-controlled, runs the existing taint engine, and wraps
  each raw hit in a human-readable :class:`Finding`.
* :func:`format_findings` renders those findings as an actionable report
  — source -> flow -> sink, with addresses and function names — not a
  ``repr`` dump.

What is and isn't detectable (honest scope)
-------------------------------------------

The underlying engine tracks *register flow*, *direct memory flow* (a
``TaintedMemory`` with per-byte shadow labels — see
``analyses/taint.py`` and ``core/memory/tainted.py``), AND *libc copy-summary
flow* (the ``strcpy`` / ``strncpy`` / ``strcat`` /
``memcpy`` summaries use the domain value path — see ``core/procedures.py``).
What that finder can and can't see:

* **Detectable now (register flow):** a tainted value that flows
  *register -> register* into a dangerous sink arg.  ``system(attacker_reg)``
  where the attacker value never leaves registers is caught.
* **Detectable now (direct memory flow):** a tainted value spilled to a stack
  slot / buffer and reloaded keeps its labels
  (``local = attacker; system(local)`` after the spill/reload, or
  ``*p = attacker; x = *p``).  Byte-granular, so a partial load straddling a
  tainted byte picks the taint up.
* **Detectable now (copy-summary flow):** taint carried *through* the concrete
  libc copy summaries.  ``strcpy`` / ``strncpy`` / ``strcat`` / ``memcpy``
  copy bytes via the domain value path (``state.load`` / ``state.store``), so
  the per-byte shadow labels travel with the copied data — the canonical
  ``strcpy(buf, attacker); x = *buf; system(x)`` pattern is now caught.
* **NOT detectable yet (sprintf/snprintf variadic-data taint):** the
  ``sprintf`` / ``snprintf`` summaries only copy a literal (no-conversion)
  format string; they do not expand ``%``-conversions, so a tainted *variadic
  value* reaching the output buffer via format expansion is still
  **invisible** here.  Detecting that needs format-string parsing, which is
  not implemented.

Note: the sink lists below are not exhaustive; absence of a finding is not
proof of safety.

"Always-dangerous" functions — ``gets``, unbounded ``scanf``, ``sprintf``'s
variadic overflow — are a *separate* detection mode (presence-of-dangerous-call,
not taint-flow) and are NOT built here.

These limits are stated in these docstrings, in the report's standing caveat
line, and in the demo.  We never
fake a memory-borne finding.

Import-time policy: like the rest of ``analyses/``, this module imports cleanly
without ``binaryninja`` (all BN types are behind ``TYPE_CHECKING``; the taint
engine it builds on is itself BN-less).  It does **not** modify the taint engine
— presets sit strictly on top of the public ``analyze_function`` API.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Optional

from ragnar_analysis_framework.analyses.taint import (
    TaintHit,
    TaintReport,
    TaintSink,
    TaintSource,
    analyze_function,
    argument_names,
)
from ragnar_analysis_framework.core.il_adapter.base import ILLevel
from ragnar_analysis_framework.core.procedures import ProcedureRegistry
from ragnar_analysis_framework.core.report import caller_function_address

if TYPE_CHECKING:  # pragma: no cover - typing only
    from binaryninja import BinaryView, Function  # type: ignore[import-not-found]


# ----------------------------------------------------------------------
# The default source label.  We seed function parameters with this label
# under the conservative teaching assumption "the function's inputs are
# attacker-controlled".  Kept as a module constant so the report and the
# tests refer to one canonical string.
# ----------------------------------------------------------------------
INPUT_LABEL = "input"

# Standing caveat appended to every report so readers never mistake a
# clean run for "this function is safe".  See the module docstring.
_MEMORY_CAVEAT = (
    "note: register->register flows, direct memory flows (a tainted value "
    "spilled to a stack slot/buffer and reloaded), AND flows carried *through* "
    "a libc copy summary (strcpy/strncpy/strcat/memcpy into a buffer, then "
    "system(buffer)) ARE tracked. The remaining gap is sprintf/snprintf "
    "variadic-data taint (the format-expanded args reaching the buffer) — that "
    "needs format-string parsing and is NOT detected yet. A clean result is "
    "not a proof of safety. Sink lists are not exhaustive; absence of a "
    "finding is not proof of safety."
)


# ----------------------------------------------------------------------
# The preset model.
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class VulnPreset:
    """A named vulnerability class plus the sinks that characterise it.

    Attributes:
        name: Short slug for the class — the registry key
            (``"command-injection"``, ``"format-string"``,
            ``"buffer-overflow"``).
        title: Human-readable class name for the report header
            (``"Command Injection"``).
        description: One-line summary of the class.
        why_dangerous: One sentence explaining the
            consequence of the flow (what the attacker gains).
        fix_hint: One sentence pointing at the remediation.
        sinks: The ``(symbol, dangerous_arg_index)`` pairs that define the
            class.  ``dangerous_arg_index`` is the *positional* argument
            (0-based) that matters for this sink — e.g. ``("printf", 0)``
            means "printf's *format* arg (arg 0) is the dangerous slot";
            ``("sprintf", 1)`` means "sprintf's *format* arg is arg 1".
            :func:`find_dangerous_flows` resolves each index into the
            concrete ABI register for the target arch, so a hit fires only
            when the *right* positional arg is tainted (real
            format-string-position semantics, not "any arg").
    """

    name: str
    title: str
    description: str
    why_dangerous: str
    fix_hint: str
    sinks: tuple[tuple[str, int], ...]


# ----------------------------------------------------------------------
# The three shipped presets.
#
# Argument indices are 0-based and follow the C prototypes:
#   command-injection: the command string is the first arg of each.
#   format-string:     the FORMAT arg's position varies by function —
#                      printf(fmt,...)=0, fprintf(stream,fmt,...)=1,
#                      sprintf(buf,fmt,...)=1, snprintf(buf,n,fmt,...)=2,
#                      syslog(priority,fmt,...)=1.  Pinning the format index
#                      is what gives us position semantics: a tainted *value*
#                      arg to printf is fine; a tainted *format* arg is the bug.
#   buffer-overflow:   the SOURCE operand is the dangerous one — strcpy/strcat
#                      copy arg1 into arg0, memcpy copies arg1 into arg0.
#                      Note: gets/scanf are dangerous the moment they're
#                      reached at all (no bound is expressible), and
#                      sprintf's variadic overflow is always possible — these
#                      are "always-dangerous" patterns, not taint-flow bugs.
#                      They require a separate presence-of-call detection mode,
#                      not this register-flow finder.
# ----------------------------------------------------------------------
_COMMAND_INJECTION = VulnPreset(
    name="command-injection",
    title="Command Injection",
    description="Attacker-controlled input reaches a shell/command executor.",
    why_dangerous=(
        "attacker-controlled input reaches a shell command executor: "
        "system/popen invoke a shell -> arbitrary shell command execution; "
        "execve/execl* invoke a program directly -> arbitrary program execution"
    ),
    fix_hint=(
        "validate/allow-list the input, or use execve with a fixed argv[0] "
        "(never pass untrusted data to a shell)"
    ),
    sinks=(
        ("system", 0),
        ("popen", 0),
        ("execve", 0),
        ("execl", 0),
        ("execlp", 0),
        ("execvp", 0),
    ),
)

_FORMAT_STRING = VulnPreset(
    name="format-string",
    title="Format String",
    description="Attacker-controlled input is used AS the format argument.",
    why_dangerous=(
        "attacker-controlled input is used as the format string -> memory "
        "disclosure (%x/%s) or write (%n)"
    ),
    fix_hint=(
        'use a fixed format string and pass the input as a value: '
        'printf("%s", input) — never printf(input)'
    ),
    # Only the FORMAT-position arg matters.  A tainted *value* arg is fine.
    # sprintf(buf, fmt, ...): arg1 is the format; arg0 is the output buffer
    # (safe to taint), arg2+ are value args (safe to taint).
    sinks=(
        ("printf", 0),
        ("fprintf", 1),
        ("sprintf", 1),
        ("snprintf", 2),
        ("syslog", 1),
    ),
)

_BUFFER_OVERFLOW = VulnPreset(
    name="buffer-overflow",
    title="Buffer Overflow",
    description="Attacker-controlled input reaches an unbounded copy.",
    why_dangerous=(
        "attacker-controlled input reaches an unbounded copy -> stack/heap "
        "buffer overflow -> memory corruption / control-flow hijack"
    ),
    fix_hint=(
        "use a bounded variant (strncpy/strncat/snprintf) and size it from "
        "the destination buffer"
    ),
    sinks=(
        # The SOURCE operand (arg1) is the dangerous one for the copy family:
        # strcpy(dst, src) / strcat(dst, src) / memcpy(dst, src, n) copy
        # arg1 into arg0.  A tainted SOURCE in an unbounded copy is the bug.
        ("strcpy", 1),
        ("strcat", 1),
        ("memcpy", 1),
        # Note: gets(arg0) and scanf(arg0) are "always-dangerous" regardless
        # of taint (they're unbounded on any input).  sprintf's variadic
        # overflow is similarly always-present.  These require a
        # presence-of-dangerous-call detection mode (not taint-flow), so
        # they are intentionally NOT listed here.
    ),
)


PRESETS: dict[str, VulnPreset] = {
    p.name: p
    for p in (_COMMAND_INJECTION, _FORMAT_STRING, _BUFFER_OVERFLOW)
}


def get_preset(name: str) -> VulnPreset:
    """Return the :class:`VulnPreset` registered under ``name``.

    Raises:
        KeyError: if ``name`` is not a known preset.  The message lists the
            available presets so a typo is self-correcting.
    """
    try:
        return PRESETS[name]
    except KeyError:
        available = ", ".join(sorted(PRESETS))
        raise KeyError(
            f"unknown vuln preset {name!r}; available: {available}"
        ) from None


# ----------------------------------------------------------------------
# The finding — a TaintHit enriched with the vuln-class context.
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class Finding:
    """A taint hit interpreted through a vuln-class lens.

    Bundles the raw engine evidence (``hit``) with the human-facing context
    (``preset``) and the specifics of *which* flow triggered it: the dangerous
    register that carried taint into the sink, and the source label on it.

    Attributes:
        preset: The :class:`VulnPreset` whose sink matched.
        hit: The raw :class:`TaintHit` from the taint engine.
        dangerous_register: The ABI arg register that was the dangerous slot
            for this sink (e.g. ``"rdi"`` for ``system``'s arg 0) and that
            carried taint.
        source_labels: The label set found on ``dangerous_register`` at the
            call site (typically ``{"input"}``).
    """

    preset: VulnPreset
    hit: TaintHit
    dangerous_register: str
    source_labels: frozenset[str]

    @property
    def callee_name(self) -> str:
        """Resolved callee symbol (e.g. ``"system"`` / ``"_system"``)."""
        return self.hit.callee_name

    @property
    def address(self) -> int | None:
        """The call instruction's machine address, if known."""
        return self.machine_address

    @property
    def machine_address(self) -> int | None:
        """The call instruction's machine address, if known."""
        return self.hit.machine_address

    @property
    def caller_function_address(self) -> int | None:
        """The start of the function containing the call, if known."""
        return self.hit.caller_function_address

    def describe(self, function: Optional["Function"] = None) -> str:
        """Render this finding as a multi-line, human-readable block.

        Format::

            [DANGEROUS FLOW] Command Injection  —  system(rdi) @ 0x4000 in 'handle'
              source: function input, labelled 'input' (rdi)
              why:    attacker-controlled input reaches a shell command -> ...
              fix:    validate/allow-list the input, or use execve ...

        ``function`` names the enclosing function only when it matches the
        hit's recorded caller. Nested callers are shown by their addresses.
        """
        caller = self.caller_function_address
        address = self.machine_address
        location = f"{address:#x}" if address is not None else (
            f"<unknown> (IL index {self.hit.at_instruction_index})"
        )
        in_clause = ""
        if caller is not None:
            fn_name = (
                _function_name(function)
                if caller == caller_function_address(function)
                else None
            )
            in_clause = f" in {fn_name!r}" if fn_name else f" in function {caller:#x}"
        labels = ", ".join(sorted(self.source_labels)) or "input"
        header = (
            f"[DANGEROUS FLOW] {self.preset.title}  —  "
            f"{self.callee_name}({self.dangerous_register}) "
            f"@ {location}{in_clause}"
        )
        return (
            f"{header}\n"
            f"  source: function input, labelled {labels!r} "
            f"({self.dangerous_register})\n"
            f"  why:    {self.preset.why_dangerous}\n"
            f"  fix:    {self.preset.fix_hint}"
        )


# ----------------------------------------------------------------------
# Result object returned by find_dangerous_flows.
# ----------------------------------------------------------------------
@dataclass
class DangerousFlowResult:
    """Return value of :func:`find_dangerous_flows`.

    Wraps the list of :class:`Finding` objects and records whether the
    underlying taint run hit its step budget (incomplete results).

    Attributes:
        findings: The list of dangerous-flow findings.
        truncated: ``True`` when the taint engine halted at its step budget;
            results may be incomplete (some paths were not explored).

    The result is iterable and has a length, delegating to ``findings``, so
    existing code using ``for f in result`` or ``len(result)`` works unchanged.
    """

    findings: list[Finding] = field(default_factory=list)
    truncated: bool = False

    def __iter__(self):
        return iter(self.findings)

    def __len__(self):
        return len(self.findings)

    def __bool__(self):
        return bool(self.findings)


# ----------------------------------------------------------------------
# Source seeding — the conservative teaching default.
# ----------------------------------------------------------------------
def _default_sources(
    bv: "BinaryView", function: "Function"
) -> list[TaintSource]:
    """Seed the function's parameter registers as attacker-controlled.

    Teaching default: treat every input to the analysed function as
    attacker-controlled and label it ``"input"``.  We derive the parameter
    *count* from ``function.parameter_vars`` when BN exposes it, and map that
    onto the first N argument places from `argument_names`.  If the count can't be
    determined (test fakes, or a function BN didn't recover params for), we
    fall back to seeding every place that it names — conservative: better
    to over-seed (and possibly report a flow the caller can dismiss) than to
    miss the input that drives the bug.

    Returns an empty list (and the caller will find nothing) only when the
    arch has no known calling convention — there's no sound positional model
    to seed in that case.
    """
    n_params = _parameter_count(function)
    if n_params is None or n_params <= 0:
        # Unknown -> seed them all (conservative).
        seed_regs = argument_names(bv, function)
    else:
        # Seed only the places that actually carry this function's params.
        seed_regs = argument_names(bv, function, n_params)[:n_params]

    return [TaintSource(register=reg, label=INPUT_LABEL) for reg in seed_regs]


def _build_sinks(
    presets: list[VulnPreset], arg_regs: tuple[str, ...]
) -> dict[tuple[str, str], list[VulnPreset]]:
    """Resolve each preset's (symbol, arg-index) into a concrete sink.

    Returns a map from ``(callee_symbol, dangerous_register)`` to a LIST of
    :class:`VulnPreset` objects that contribute it.  Using a list (not a
    single preset) means a genuinely dual-class sink — where two different
    presets legitimately target the same (symbol, register) pair — will report
    findings for BOTH classes, rather than silently dropping one via dict
    last-write-wins.

    Sinks whose dangerous-arg index is out of range for this arch's
    arg-register tuple are skipped (a debug-logged no-op) — we can't name a
    register that doesn't exist in the ABI tuple.
    """
    mapping: dict[tuple[str, str], list[VulnPreset]] = {}
    for preset in presets:
        for symbol, arg_index in preset.sinks:
            if not (0 <= arg_index < len(arg_regs)):
                # No ABI register for this position; skip rather than guess.
                continue
            reg = arg_regs[arg_index]
            key = (symbol, reg)
            if key not in mapping:
                mapping[key] = []
            mapping[key].append(preset)
    return mapping


# ----------------------------------------------------------------------
# Top-level entry point.
# ----------------------------------------------------------------------
def find_dangerous_flows(
    bv: "BinaryView",
    function: "Function",
    *,
    vuln_classes: Optional[list[str]] = None,
    sources: Optional[list[TaintSource]] = None,
    il_level: ILLevel = ILLevel.LLIL,
    max_steps: int = 100_000,
    registry: Optional[ProcedureRegistry] = None,
) -> "DangerousFlowResult":
    """Find register-flow dangerous flows in ``function`` via vuln presets.

    This is the headline teaching entry point.  It:

      1. Selects the presets to run (``vuln_classes=None`` -> all of them).
      2. Resolves each preset's ``(symbol, dangerous_arg_index)`` into the
         concrete ABI register for ``bv``'s arch, building one ``TaintSink``
         per (symbol, dangerous-register) pair — so a format-string hit fires
         only when the *format* arg is tainted, not any arg.
      3. Seeds the function's parameters as attacker-controlled (label
         ``"input"``) unless ``sources`` is supplied.
      4. Runs the existing register-flow taint engine
         (:func:`analyses.taint.analyze_function`) — *unchanged*.
      5. Classifies each raw ``TaintHit`` back to its preset(s) and wraps it
         in :class:`Finding` objects — one per matching preset for the hit.

    Args:
        bv: The BinaryView (provides arch + callee resolution).
        function: The function to audit.
        vuln_classes: Preset slugs to run (subset of :data:`PRESETS`).
            ``None`` runs all presets.
        sources: Explicit taint sources, overriding the
            seed-the-parameters default.  Pass this to model a specific
            attacker-controlled input rather than "all inputs".
        il_level: IL level to analyse at.  LLIL (the default) is recommended
            here because the preset sinks are keyed on ABI register names.
        max_steps: Engine step budget (forwarded verbatim).
        registry: Optional procedure registry (forwarded verbatim).

    Returns:
        A :class:`DangerousFlowResult` with ``.findings`` (list of
        :class:`Finding`, in the taint engine's hit order) and ``.truncated``
        (``True`` if the engine hit its step budget — results may be
        incomplete).  The result is iterable and has a length delegating to
        ``.findings``.  Empty means no register-flow or direct-memory-flow
        dangerous flow was observed — which is NOT a proof of safety
        (the module docstring lists what is not tracked).
    """
    presets = _select_presets(vuln_classes)

    positions = [index for preset in presets for _, index in preset.sinks]
    arg_regs = argument_names(bv, count=max(positions, default=0) + 1)
    sink_map = _build_sinks(presets, arg_regs)
    if not sink_map:
        # No resolvable sinks (unknown arch, or no presets) -> nothing to find.
        return DangerousFlowResult()

    # One TaintSink per (symbol, dangerous-register) pair: arg_registers is
    # pinned to the single dangerous register so the engine reports a hit
    # ONLY when that positional arg is tainted (position semantics).
    sinks = [
        TaintSink(symbol=symbol, arg_registers=(reg,))
        for (symbol, reg) in sink_map
    ]

    effective_sources = (
        sources if sources is not None else _default_sources(bv, function)
    )

    report: TaintReport = analyze_function(
        bv,
        function,
        sources=effective_sources,
        sinks=sinks,
        max_steps=max_steps,
        il_level=il_level,
        registry=registry,
    )

    findings: list[Finding] = []
    for hit in report.hits:
        new_findings = _classify_hit(hit, sink_map)
        findings.extend(new_findings)

    return DangerousFlowResult(
        findings=findings,
        truncated=report.halted_at_step_budget,
    )


def _classify_hit(
    hit: TaintHit,
    sink_map: dict[tuple[str, str], list[VulnPreset]],
) -> list["Finding"]:
    """Map a raw ``TaintHit`` back to its preset(s) and dangerous register.

    Each sink we built watches exactly one register, so the hit's
    ``tainted_args`` has a single ``(register, labels)`` entry.  We look up
    ``(callee_name, register)`` (honouring the leading-underscore Mach-O quirk
    the way the engine does) to recover the list of presets that own it.

    A hit can match multiple presets if two presets legitimately target the
    same (symbol, register) pair — we emit one Finding per matching preset.
    Returns an empty list if — defensively — we can't classify the hit
    (shouldn't happen for sinks we built ourselves, but keeps the function
    total).
    """
    # The dangerous register is whichever arg slot actually carried taint.
    tainted = [(r, ls) for r, ls in hit.tainted_args if ls]
    if not tainted:
        return []
    reg, labels = tainted[0]

    name = hit.callee_name
    matching_presets = sink_map.get((name, reg))
    if matching_presets is None and name.startswith("_"):
        # Mach-O ``_system`` matched a sink registered as ``system``.
        matching_presets = sink_map.get((name[1:], reg))
    if not matching_presets:
        return []

    return [
        Finding(
            preset=preset,
            hit=hit,
            dangerous_register=reg,
            source_labels=labels,
        )
        for preset in matching_presets
    ]


# ----------------------------------------------------------------------
# Report rendering.
# ----------------------------------------------------------------------
def format_findings(
    findings: "list[Finding] | DangerousFlowResult",
    function: Optional["Function"] = None,
    *,
    truncated: bool = False,
) -> str:
    """Render ``findings`` as a human-readable dangerous-flow report.

    Produces a header, one :meth:`Finding.describe` block per finding (or a
    clean "no dangerous flows found" line when empty), a standing caveat that
    names what is not tracked, and — when ``truncated`` is
    ``True`` or when a :class:`DangerousFlowResult` with ``.truncated`` is
    passed — a warning that the analysis hit its step budget and results may
    be incomplete.

    ``function`` is optional and only used to name the enclosing function in
    each finding's header.

    This is intentionally NOT a ``repr`` dump — it reads like an actionable
    report.
    """
    # Accept either a plain list or a DangerousFlowResult.
    if isinstance(findings, DangerousFlowResult):
        truncated = truncated or findings.truncated
        findings_list: list[Finding] = findings.findings
    else:
        findings_list = findings

    fn_name = _function_name(function)
    where = f" in {fn_name!r}" if fn_name else ""

    lines: list[str] = []
    if not findings_list:
        lines.append(f"No dangerous flows found{where}.")
    else:
        n = len(findings_list)
        plural = "flow" if n == 1 else "flows"
        lines.append(f"Found {n} dangerous {plural}{where}:")
        lines.append("")
        for i, finding in enumerate(findings_list):
            lines.append(finding.describe(function))
            if i != n - 1:
                lines.append("")

    lines.append("")
    lines.append(_MEMORY_CAVEAT)

    if truncated:
        lines.append(
            "warning: analysis hit its step budget; results may be "
            "incomplete (some paths were not explored)."
        )

    return "\n".join(lines)


# ----------------------------------------------------------------------
# Small internal helpers — kept private and total (BN-less safe).
# ----------------------------------------------------------------------
def _select_presets(vuln_classes: Optional[list[str]]) -> list[VulnPreset]:
    """Resolve a list of preset slugs (or ``None`` -> all) into presets."""
    if vuln_classes is None:
        return list(PRESETS.values())
    return [get_preset(name) for name in vuln_classes]


def _parameter_count(function: "Function") -> Optional[int]:
    """Count of recovered parameters, or ``None`` if BN didn't expose them.

    ``parameter_vars`` is BN's recovered-parameter list; it's iterable and
    ``len``-able when present.  Test fakes and unanalysed functions won't have
    it, in which case we return ``None`` and the caller seeds conservatively.
    """
    params = getattr(function, "parameter_vars", None)
    if params is None:
        return None
    try:
        return len(params)
    except TypeError:
        return None


def _function_name(function: Optional["Function"]) -> Optional[str]:
    """Best-effort function name for report headers (None if unavailable)."""
    if function is None:
        return None
    name = getattr(function, "name", None)
    return name if isinstance(name, str) else None


__all__ = [
    "INPUT_LABEL",
    "VulnPreset",
    "Finding",
    "DangerousFlowResult",
    "PRESETS",
    "get_preset",
    "find_dangerous_flows",
    "format_findings",
]
