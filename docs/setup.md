# Setup

The project is a `uv`-managed Python package that Binary Ninja can also load as a plugin. Keep the checkout in a normal development directory and link it into Binary Ninja's plugin directory.

## Requirements

- Binary Ninja with a license that allows the Python API to run headlessly, for the CLI and library. The plugin declares a minimum build in [`plugin.json`](../plugin.json).
- Python 3.10. `pyproject.toml` requires `>=3.10,<3.11`.
- [`uv`](https://docs.astral.sh/uv/).

## 1. Clone and create the environment

```bash
git clone https://github.com/Ragnar-Security/Ragnar-Analysis-Framework.git
cd Ragnar-Analysis-Framework
uv sync --group dev
```

Optional extras add heavier dependencies:

| Extra | Adds | Needed for |
|---|---|---|
| `ml` | `torch`, `scikit-learn`, `pyarrow` | classifiers, parquet output, `TorchEmbedding` |
| `symbex` | `z3-solver` | symbolic and concolic execution |

```bash
uv sync --group dev --extra ml --extra symbex
```

## 2. Add the Binary Ninja API

`binaryninja` is not on PyPI. Run the installer script that ships with Binary Ninja, using the project environment:

macOS:

```bash
uv run python "/Applications/Binary Ninja.app/Contents/Resources/scripts/install_api.py"
```

Linux, using the directory where you unpacked Binary Ninja:

```bash
uv run python ~/binaryninja/scripts/install_api.py
```

Windows (PowerShell):

```powershell
uv run python "C:\Program Files\Vector35\BinaryNinja\scripts\install_api.py"
```

Adjust the path if Binary Ninja is installed somewhere else.

## 3. Link the plugin

Link the repository root, not `plugin/`. The root `__init__.py` adds `src/` to the path and registers the commands.

Run the command for your system from the repository root.

macOS:

```bash
ln -s "$PWD" "$HOME/Library/Application Support/Binary Ninja/plugins/RagnarAnalysisFramework"
```

Linux:

```bash
ln -s "$PWD" ~/.binaryninja/plugins/RagnarAnalysisFramework
```

Windows (Command Prompt; a junction needs no administrator rights):

```bat
mklink /J "%APPDATA%\Binary Ninja\plugins\RagnarAnalysisFramework" "%CD%"
```

Restart Binary Ninja. The plugin runs in Binary Ninja's own Python interpreter, which does not see the packages in `.venv`. In Binary Ninja, open the command palette, choose **Install python3 module...**, and install what you need:

| Package | Needed in the UI for |
|---|---|
| `numpy` | similarity search and classifiers |
| `scikit-learn` or `torch` | the classifier of that type |
| `z3-solver` | symbolic execution from the Python console |

Use the Qt binding that ships with Binary Ninja.

## 4. Verify

```bash
uv run python -c "import binaryninja, ragnar_analysis_framework; print('ok')"
uv run python -m ragnar_analysis_framework --help
```

The second command works without Binary Ninja. Commands that load a binary need the API from step 2.

If something fails, see [Troubleshooting](troubleshooting.md).
