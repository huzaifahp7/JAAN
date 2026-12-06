# Household request benchmark

`language_requests.jsonl` contains 180 controlled, synthetic requests authored
with Codex before querying OpenRouter. It adds language inputs, not human
preference measurements. The original 36 device preferences remain unchanged.

Each of 60 activity families has an explicit request, an indirect request, and
an underspecified request. A family belongs to one of the three contexts. The
split holds out 16 families per context for testing and uses four per context
for validation. All variants of a family stay in the same split. This gives 36
validation requests and 144 test requests.

The `intended_activity` and `context` fields describe the simulated person's
latent intent. The underspecified version deliberately conceals that intent.
Its label does not assert that the text has a uniquely correct interpretation.
Generic utterances combine ten opening phrases and six room-setting requests,
with a fixed random assignment to activities. No request specifies a device
setting that would override the person's recorded context preferences.

The interpreter receives only `request` and the fixed `language_prompt.txt`.
It never receives the family, split, intended activity, context label, user
identity, preference table, or simulated observations. The prompt defines the
three contexts and requests probabilities under a uniform prior. The model's
short evidence string is retained for inspection but never enters the planner.

`language_protocol.json` fixes the model, inference settings, calibration grid,
sample sizes, comparisons, seeds, and bootstrap scheme. The response directory
records hashes of all inputs. Uniform mixing is selected on validation negative
log likelihood, without planner rewards. The original rollout depth remains one.

`language_error_protocol.json` defines a separate sensitivity experiment. It
permutes the probabilities of informative requests to create known wrong-context
inputs at specified rates. These are injected errors, not observed API errors.
The protocol records that this extension followed inspection of language accuracy.

This benchmark tests a controlled interface between language interpretation and
planning. It is not a sample of real household speech or an independent human
annotation study. Repeated simulated episodes reduce simulation noise without
adding independent language examples.
