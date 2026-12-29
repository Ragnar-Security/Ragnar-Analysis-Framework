"""ragnar_analysis_framework.symbex — symbolic and concolic execution sub-package.

This sub-package contains the symbolic and concolic execution subsystem:

- ``symbex.domain.symbolic`` — ``SymbolicDomain``, ``SymbolicValue``
- ``symbex.domain.concolic`` — ``ConcolicDomain``, ``ConcolicValue``
- ``symbex.memory.paged`` — ``PagedSymbolicMemory``
- ``symbex.memory.concretization`` — ``ConcretizationStrategy``, ``AnyStrategy``, ``EvalStrategy``
- ``symbex.driver`` — ``symbex_function``, ``SymbexReport``
- ``symbex.concolic`` — ``concolic_function``, ``ConcolicReport``
- ``symbex.sim_manager`` — ``SimulationManager``, ``SimState``, merge-key constructors
- ``symbex.sim_techniques`` — ``ExplorationTechnique``, ``MergePoint``, ``Veritesting``
- ``symbex.project`` — ``Project``, ``Factory``
- ``symbex.simos`` — ``SimOS``

Requires the ``symbex`` optional extra (``pip install ragnar-analysis-framework[symbex]``).
"""

from __future__ import annotations
