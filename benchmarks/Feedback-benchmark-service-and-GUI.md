Feedback:
**Run Tab**
- we now have `CONTEXT` and `PARALLEL` as separate mutually exclusive runs (which is true looking at the python script) -> however, if I think about it the benchmark API service needs a redesign, and the GUI can follow that:
  - No more separate `context` / `parallel` benchmark API services: they can be united into a single service
  - parallel is setting how many concurrent clients run at the same time against the model, up to the limit set by the backend for max nr of agents
  - contexts is marking 2^n for smallest n=10 (`1024`) up to n=20 (`1048576`)
  - `max tokens` has no real use then -> get rid from this in the benchmark service design
  - `runs` as int for the number of runs per atomic combination
  - `warm-up` boolean if cache needs to be warmed before benchmark
  - the `quick` boolean -> get rid from this in the benchmark service design
  - `tag` useful to mark benchmark runs with context; 
    - this can be custom tags
    - or standardised tags, with context meta-info (eg `parallel` vs `single`, engine eg `basalt`, model, hostname, hostOS, gpu etc); see question below

Q: should we make the `model` a parameter in the benchmark service? After all, the benchmark results only have meaning in the context of what model was benchmarked. Or keep it dumb in that we "just" talk to an inference endpoint with the benchmark service. We could also use the tags for this: the GUI (client) can query the engine, show the available models in the GUI with a selector, and inject them as tags in the benchmark run. This reasoning could also be applied to other context we want to capture (host, gpu etc).
My personal verdict: we keep the "tag" system in the benchmark API service. The GUI client should collect any relevant tag topologies (and their enum values) it wants to capture. That way we keep the benchmark service simple, and let the client do the required "mash-up" of benchmark and inference context (flexible system).

How this then influences the GUI design:
0. No more separate `context` / `parallel` benchmark tabs
1. concurrency levels are min/max integer slider (left-most sets min, right-most sets max, they can overlap on a single value), ranges 1-{upper-limit}, steps of `1`. This {upper-limit} is derived from the backend, and if unknown, 16.
2. context levels are checkboxes for the contexts, following the above service design
3. `runs` is a single int slider range `1-8` (step `1`)
4. toggle to switch on / off for warm-up cache
5. tags, keep comma separated text box for freeform tags
6. NEW: GUI elements for context topology
  a. where the topology offers multiple option -> make these multi-option selectors in the GUI, all enabled by default, and remember what the user selected the last time. A good example is the models that the (Basalt) backend offers, and which ones should be selected for the benchmark run
  b. where the topology only has a single value we simply state that tags is pre-selected
  c. decision: capture the following context dynamically (so don't statically encode this in the GUI)
    i.   hostname
    ii.  OS version (`uname -r`)
    iii. gpu
    iv.  inference engine
    v.   model(s)
  important: these should be injected as tags and captured in the benchmark results


**Runs Tab**
- rename to "Results" iso "Runs"
- the above unification of the benchmark service simplifies the results to a single view method: that of the current parallel results
- adjust: keep the top result selector table, but it should show the columns `DATE, STATE (done|error|in progress), ENGINE, MODEL(S), CONTEXT(S) (enums), CONC-LVLS, CACHE-WU, HOSTNAME, OS, GPU, OTHER TAGS`
- when selecting a run result file from the selector table
- adjust: show the benchmark results as the current parallel results, but make the modelname clickable toggle, and that the table hides/shows as a result of that toggle. Default: top model expanded, others collapsed
