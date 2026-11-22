# Scope change: optional fine-tuned rickshaw mode

The project began with a pretrained-only counting scope. It now includes an optional,
off-by-default, one-class fine-tuned rickshaw detector in the Image tab. Standard
pretrained counts, ranges, reliability agreements, and flags remain separate and
unchanged by this mode.

Mentor approval text: **not yet obtained**.

The fine-tuned detector is experimental, does not detect other vehicle categories,
and has unresolved training-data licence and citation metadata. Its pilot results and
contamination exclusions are documented in `rickshaw_model.md`.

## Scope change: optional local number-plate reading

The application now has an optional, off-by-default plate reader for user-uploaded or
selected images and videos. It performs local inference only, has no external lookups,
watchlists, registries, or cross-run matching, and keeps text and crops out of history
and default exports. Export and full-text video burn-in each require explicit opt-in.
The implementation proceeded on the operator's assumption that the default model
artifacts are licensed for this use; artifact-specific terms were not independently
verified.

Mentor approval text: not yet obtained
