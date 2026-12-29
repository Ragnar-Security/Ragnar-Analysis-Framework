"""Only a clean, modeled leaf return is evidence for the benchmark."""

from pathlib import Path
from runpy import run_path
from types import SimpleNamespace as NS


behavior = run_path(str(Path(__file__).resolve().parents[2] / "benchmarks/retrieval/behavior.py"))


def instruction(op, **fields):
    return NS(operation=NS(name="LLIL_" + op), **fields)


def observe(*ops):
    regs = {r: NS(size=8, full_width_reg=r, offset=0) for r in ("rdi", "rax", "rsp")}
    arch = NS(name="x86_64", address_size=8, stack_pointer="rsp", regs=regs)
    return behavior["observe"](NS(arch=arch), NS(low_level_il=list(ops)))


def test_echo_returns_supplied_values_not_register_defaults():
    arg = instruction("REG", src=NS(name="rdi"), size=8)
    copy = instruction("SET_REG", dest=NS(name="rax"), src=arg, size=8)
    assert observe(copy, instruction("RET", operands=[])) == behavior["PROBES"]


def test_missing_return_register_or_unsupported_statement_yields_missing_not_zero():
    for ops in ([instruction("RET", operands=[])], [instruction("UNIMPL")]):
        result = observe(*ops)
        assert result == (None,) * len(behavior["PROBES"])


def test_missing_observations_do_not_count_as_agreement():
    agreement = behavior["agreement"]
    assert agreement((0, None), (None, 0)) is None
    assert agreement((0, None, 3), (0, 5, 2)) == 0.5
