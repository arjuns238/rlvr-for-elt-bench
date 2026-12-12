# rlvr-for-elt-bench

A reinforcement learning with verifiable rewards (RLVR) environment for
[ELT-Bench](https://github.com/uiuc-kang-lab/ELT-Bench), built on the
[Tinker cookbook](https://github.com/thinking-machines-lab/tinker-cookbook).

In each rollout a language model reads an ELT task specification, configures and
runs extraction and loading, writes the requested transformations, and submits a
pipeline. The environment grades the resulting warehouse state by executing
queries against it and returns a reward for RL training.

## Status

Work in progress. Nothing here is runnable yet.

## Planned checks

- A local integration test that needs no credentials.
- A rollout on an official ELT-Bench task against a real warehouse.
- A Tinker RL optimization step that uses rewards from execution.
