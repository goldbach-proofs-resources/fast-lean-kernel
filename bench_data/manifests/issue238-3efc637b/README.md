# Arena input snapshot for issue 238

The upstream run published its results at 14:07:05 UTC on 2026-12-08. All 238 packaged paths and sizes match the CP08 per-case ledger. CP08 did not record input digests, so its historical bytes cannot be authenticated from that ledger. The digest list here was checked against the upstream results at the pinned revision. [Upstream run](https://github.com/leanprover/lean-kernel-arena/actions/runs/48067797223) · [Source revision](https://github.com/leanprover/lean-kernel-arena/tree/3efc637ba8ee6b143e948343617db959bf524a9c)

## Reassemble and verify

Run from this directory in a POSIX shell with GitHub CLI, curl and GNU tar. Use an empty working directory for downloads and extraction. GitHub CLI needs read access to the upstream Actions artifacts.

```sh
set -eu
manifest="$(pwd)/release.sha256"
work="$(mktemp -d)"
cd "$work"
upstream=leanprover/lean-kernel-arena
rev=3efc637ba8ee6b143e948343617db959bf524a9c
gh run download 48067797223 -R "$upstream" -n test-tarball -n site-results -D downloads
echo '68907a45378ce60a8b9312d5854554309bb8d1e64599b8288d2231c5b9a8de7a  downloads/test-tarball/lean-arena-tests.tar.gz' | sha256sum -c -
echo 'fc26e58cbf90bc1618b062123f5473fdd8ff0023474a12cf8898cf250a7df57d  downloads/site-results/results.json' | sha256sum -c -
curl -fsSL "https://codeload.github.com/$upstream/tar.gz/$rev" -o source.tar.gz
mkdir -p assets/lean-kernel-arena
tar -xzf downloads/test-tarball/lean-arena-tests.tar.gz -C assets
tar -xzf source.tar.gz -C assets/lean-kernel-arena --strip-components=1 "lean-kernel-arena-$rev/tests"
(cd assets && sha256sum --strict -c "$manifest")
```

Use the resulting `assets` directory with the repository's parity checker via `--assets` and pass this `release.sha256` via `--release-manifest`. If upstream artifacts expire, regenerate the inputs using the pinned source revision and verify their bytes against the same manifest before comparing runs.

## Counting and interpreting cases

The archive supplies 98 bad and 140 good paths. The source tree supplies 28 static paths under `lean-kernel-arena/tests`. There are 242 distinct SHA-256 digests among the 266 paths. Count paths when reproducing release coverage and report distinct digests when describing corpus diversity.

Upstream assigns the static paths 20 reject, four accept and four either expectations. The parity checker on main at `319d503` groups these paths as `extra` and counts exit 0 or 1 as a pass for that group. A status summary from that checker alone cannot certify all 28 upstream expectations. Compare per-path exit codes against `static_outcomes` in `sources.json` for an upstream verdict.

The ten larger positive inputs tracked in `sources.json` are outside the 266 paths. The six prioritized in issue 238 are under `large_inputs`, and the remaining four under `additional_large_inputs`. Each entry records the upstream digest, size in bytes, timeout in seconds, exporter version and source recipe.
