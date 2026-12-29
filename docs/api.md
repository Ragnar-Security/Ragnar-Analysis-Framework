# API

Public entry points by module, all under `ragnar_analysis_framework`. The project is alpha; signatures may change. Importing does not require Binary Ninja. Solver and ML features need their [extras](setup.md).

## Top level

`ILLevel`, `Project`, `Factory`, `SimProcedure`, `__version__`.

## core

| Module | Names |
|---|---|
| `core` | `Engine`, `ILAdapter`, `StepResult`, `State`, `CallFrame` |
| `core.domain` | `Domain`, `ConcreteDomain`, `TaintDomain`, `TaintedValue`, `tainted`, `untainted`, `SymbolicDomain`, `SymbolicValue`, `ConcolicDomain`, `ConcolicValue` |
| `core.memory` | `MemoryModel`, `FlatByteMemory`, `TaintedMemory`, `PagedSymbolicMemory`, concretization strategies (`EvalStrategy`, `AnyStrategy`, `MinStrategy`, `MaxStrategy`, `AllStrategy`, `make_strategy`) |
| `core.il_adapter.llil` / `mlil` / `hlil` | `LLILAdapter`, `MLILAdapter`, `HLILAdapter` |
| `core.il_adapter.strict_llil` | `StrictLLILAdapter`, `UnsupportedILError` |
| `core.procedures` | `ProcedureSummary`, `ProcedureRegistry`, `default_registry` |
| `core.arch` | `CallABI`, `resolve_call_abi`, `endianness_of`, `fallback_abi`, `prepare_call`, `return_address` |
| `core.sim` | `SimProcedure`, `PL011`, `MMIODevice`, `MMIOPlugin`, `PosixPlugin`, `SolverPlugin`, `GlobalsPlugin`, `StatePlugin`, `PluginHub`, `SimOS`, `CallingConvention`, `build_registry`, `add_expanded_libc`, `seed_symbolic_stdin` |

## analyses

| Module | Names |
|---|---|
| `analyses.emulator` | `emulate_function`, `emulate_entry`, `format_result`, `EmulatorResult` |
| `analyses.taint` | `analyze_function`, `argument_names`, `TaintSource`, `TaintSink`, `TaintHit`, `TaintReport` |
| `analyses.taint_presets` | `find_dangerous_flows`, `format_findings`, `get_preset`, `PRESETS` |
| `analyses.extensions` | `list_analyses`, `run_analysis`, `ExtensionResult`, `ExtensionRow` |
| `analyses.result_mapping` | `map_llil_reg_to_variable`, `format_solved_inputs` |

## analyses.ml

| Module | Names |
|---|---|
| `analyses.ml.features` | `FunctionFeatures`, `extract_function_features`, `extract_binary_features`, `features_to_dict` |
| `analyses.ml.embeddings` | `EmbeddingModel`, `FunctionEmbedding`, `FeatureHashEmbedding`, `TorchEmbedding`, `cosine_similarity` |
| `analyses.ml.pipelines` | `Pipeline` |
| `analyses.ml.artifacts` | `FeatureManifest`, `UnidentifiedModelError` |
| `analyses.ml.classify` | `make_classifier`, `load_classifier`, `available_backends`, `sklearn_estimators`, `SklearnClassifier`, `TorchMLPClassifier`, `ClassifierInput` |
| `analyses.ml.dataset` | `LabeledDataset`, `build_from_functions`, `binary_vector`, `synthetic` |
| `analyses.ml.evaluate` | `evaluate`, `compute_metrics`, `format_eval`, `EvalResult` |

## symbex

| Module | Names |
|---|---|
| `symbex.project` | `Project`, `Factory` |
| `symbex.sim_manager` | `SimulationManager`, `SimState`, `merge_key_default`, `merge_key_by_cursor`, `merge_key_by_address` |
| `symbex.sim_techniques` | `ExplorationTechnique`, `DFS`, `BFS`, `LoopSeer`, `LengthLimiter`, `Explorer`, `MergePoint` |
| `symbex.driver` | `symbex_function`, `build_strict_simulation_manager`, `SymbexReport` |
| `symbex.concolic` | `concolic_function`, `ConcolicSeed`, `ConcolicPath`, `ConcolicReport` |
| `symbex.runner` | `run_symbex` |
| `symbex.replay_case` | `ReplayCase`, `build_case`, `load_case`, `dump_case` |
| `symbex.run_types` | `SymbexRunRequest`, `SymbexRunResult`, `RunBudgets`, `RunStatus`, `Certainty`, `ReplayOutcome`, `ConcreteArg`, `SymbolicScalar`, `SymbolicBuffer`, `SolvedInput` |

## headless and registry

`headless.load_binary(path)` returns a `BinaryView` or `None`.

`EmulatorResult`, `TaintReport`, `SymbexReport`, `ConcolicReport` and `SimulationManager` report what did not run or can be wrong, including `skipped_calls` and `suspect_lifts`. See [Headless use](headless.md#concrete-emulation) and [Taint analysis](taint.md#results).

`registry` provides `register(category, name)`, `resolve(category, name)`, `list_category(category)`, `Registry` and `RegistryError`. Categories are `analysis`, `domain`, `representation`, `dataset`, `model`, `task` and `index`. Installed packages register through the `raf.<category>` entry-point groups.
