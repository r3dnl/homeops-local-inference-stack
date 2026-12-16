## UI app - `compare` tab
- each datapoint in the graph should support that when hovering over it with the mouse it shows the label with details (just like in the 3D graph)
- for the `run` series, can we
  - (a) split the datapoints to `model`
  - (b) in the series legend below the graph, group the series (`model`) per run in their own section
  - (c) color rules: (i) I want that each `model` gets its own distinct base color (ii) each `run` should get a fixed shade (range light - dark), which get applied to the `model` color. (i)+(ii) combined makes that it is easy to spot model series but also the benchmark `runs`.
  - (d) the datapoint marker should indicate the `backend` type (round, cross, square, ... -> make up 6 types of `backend` markers)
- if a datapoint consists of multiple measurements, instead of showing just a single datapoint, can we mark the range in the graph (low mark, high mark, and the median and/or average mark) => this should be a toggle in the GUI to enable (default) / disable.

## UI app - `Results` tab
- For the benchmark runs with `failed` records, could we add a fix that reruns those specific records? Those reruns metrics could be added to the recording, with a note (tag) that says something like `rerun hh:mm`
- the runs are in ascending order: change to descending order

## Benchmark Runs
- can we run benchmarks such that we mimic a long running coding session: where we add increments to the context, but also hit cached context?
- when switching model, it takes some time before the inference engine / model is readily available again: it skews the first sample run ot benchmark. How to solve this? Do we already have something in the benchmark service that takes this into account?
