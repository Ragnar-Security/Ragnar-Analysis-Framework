# Security policy

## Reporting a vulnerability

Report it privately through GitHub security advisories: open the repository's
**Security** tab and choose **Report a vulnerability**, or go to
<https://github.com/Ragnar-Security/Ragnar-Analysis-Framework/security/advisories/new>.
Please do not open a public issue.

Include the version or commit, your Binary Ninja version, and steps to
reproduce the problem.

Only the latest code on the default branch is supported while the project is
alpha.

## Things to know

* **Classifier files must be trusted.** A scikit-learn model file is a pickle,
  and loading a pickle can run any code. The command line needs
  `--trust-local-model`, and the plugin needs `RAF_CLASSIFIER_TRUST_LOCAL=1`,
  before they load one. Torch models are loaded with `weights_only=True`, but
  only load model files from a source you trust. The metadata inside a model
  file is not a signature.
* **Extensions are code.** An installed package that registers a
  `raf.analysis` entry point runs with your privileges. It is not
  sandboxed.
* **Analyzed binaries are untrusted input.** The framework emulates their IL
  and does not execute them. A way for an analyzed file to run code on the host,
  or to read or write host files, is a vulnerability.
