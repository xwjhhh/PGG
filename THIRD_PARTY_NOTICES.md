# Third-party notices

The root [restricted-use notice](LICENSE) applies only to the original PGG
contributions. It does not replace or restrict any third-party license.

- BlinkMimic-derived code is present in the `src/blinkmimic/` snapshots under
  `reproduction/runs/` and `reproduction/rebuild/runs/`. The archived
  [BlinkMimic MIT license](reproduction/third_party/blinkmimic/LICENSE) and
  [upstream notices](reproduction/third_party/blinkmimic/THIRD_PARTY_NOTICES.md)
  cover the upstream code, including contributions from InstantTrack and
  supermimic_vibed.
- The reproduction runner requires the exact HumanTracker scoring helpers
  used in the experiment archive. These source files are not redistributed
  here. The [HumanTracker manifest](manifests/humantracker.json) records the
  source identifier and the expected scoring and test data hashes.
- LAFAN1 motion data, Unitree G1 assets, the HumanTracker test data, model
  checkpoints, and generated experiment outputs are not distributed in this
  repository. Obtain them separately under their applicable terms.
- PyTorch, Triton, MuJoCo, MuJoCo Warp, NVIDIA Warp, mjlab, and other external
  dependencies are governed by their own licenses and are not vendored here.
