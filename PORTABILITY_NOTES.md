# Portability Notes

The training templates, resolved recommended-run configurations, model code,
selected checkpoints, and released datasets are the portable scientific core.

Several scripts under `code/` preserve absolute `/mmfs1/...` constants from the
Texas State HPC. These scripts generated experiment matrices, Slurm manifests,
and final reports, and the paths are retained as execution provenance. They do
not alter model architecture, preprocessing, checkpoint weights, or reported
metrics. To rerun those orchestration/reporting scripts elsewhere, replace the
top-level `PROJECT` or `PAPER1` constant with the local checkout path.

Do not treat a `# Derived from: /mmfs1/...` YAML comment as an active path. The
active paths in released resolved configurations are package-relative.

The release builder stages large files as hard links on the source HPC
filesystem. Standard copy, SFTP, SCP, rsync, or Hugging Face upload operations
materialize normal standalone files at the destination.

Seventeen temporal rasters in the two negative stress sets serialize WGS84 UTM
as `ellps=WGS84` while their target frame serializes it as `datum=WGS84`.
Dimensions, 30 m transforms, bounds, and pixel alignment are identical. This is
a CRS metadata serialization difference, not a pixel-grid shift; the released
TIFFs are intentionally left byte-identical to those used for evaluation.
