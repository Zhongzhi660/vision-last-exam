# Reproducibility

Run the commands below in the task root. Use a Linux x86-64 environment with Python 3.11, NumPy 2.2.6, SciPy 1.15.3 and opencv-python-headless 4.13.0.92, as in the Dockerfile. The authoring fetcher also needs curl. Only the download and package installation require network access. Keep the temporary directory outside the task.

## Visual reference and verifier

```bash
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export VLE_PYTHON="$(command -v python3)"
scratch="$(mktemp -d)"
export VLE_WORKSPACE_DIR="$scratch/work"
export VLE_LOG_DIR="$scratch/logs"
mkdir "$VLE_WORKSPACE_DIR"
cp -R environment/assets "$VLE_WORKSPACE_DIR/assets"
sha256sum -c authoring/task.sha256
bash tests/test.sh
test "$(cat "$VLE_LOG_DIR/reward.txt")" = 0
bash solution/solve.sh
bash tests/test.sh
test "$(cat "$VLE_LOG_DIR/reward.txt")" = 1
python3 authoring/check_verifier.py --scratch "$scratch" > "$scratch/verifier.json"
```

The SHA-256 manifest covers the reference and the evaluation files. After the reference freeze, the verifier launcher gained two checks for nonempty reward and report files. The scoring code and targets are unchanged. The workspace contains only the five public assets before the solve. In a clean local run the reference produced a 22,826-byte file in 210.65 s with peak resident memory 1,355,228 KiB. Its vectors agreed exactly with the development replay from a separate decode. This timing is machine-dependent.

The 54 file tests cover valid normalized submissions, key order, the exact byte limit, malformed inputs, repeated and escaped duplicate keys, invalid numbers, types and lengths, missing files, nonregular files, a failed final update on each link and numerical tests on both sides of all three limits. The window tests include starts 0, 85 and 170. Nine additional in-process tests isolate the inclusive numerical allowance. See [verifier.json](verifier.json).

## Image-based controls

```bash
python3 authoring/controls.py > "$scratch/public-controls.json"
python3 authoring/generic.py > "$scratch/generic.json"
python3 authoring/cue_sheets.py "$scratch/cues"
python3 authoring/stages.py --save "$scratch/stages" > "$scratch/stages.json"
for mode in J1 J2 S D M Blank Sparse
do
    python3 authoring/guide_checks.py "$mode" --save "$scratch/$mode.npz" > "$scratch/$mode.json"
done
```

The optional pose archives are for local inspection. Run each mode as a separate process to reset all human readings. The complete sweep takes several times the reference runtime. The cue sheets pair original crops with annotations and show the approximate roll direction on each rough sketch. In the point sheets, light blue numbers identify the same attached sphere across crops of one object. Yellow 5 is the soup label medallion. L is an estimated lid center that can be behind a finger. The sketch captions give frame, roll, tilt and spin in degrees. The sheets are generated solely from the public images and the visual readings in the reference.

## Source reconstruction

Use the same shell variables as above. The source fetch creates a sparse local ZIP and a full model ZIP. The sparse file has logical size 8,948,348,612 bytes. Its three downloaded spans, plus the complete model archive, total 692,688,633 bytes. Allow for temporary files. Use a filesystem that supports large sparse files. The source archive is accessed by member name through its original central directory. Entries outside the downloaded spans are intentionally unavailable.

```bash
python3 authoring/fetch.py "$scratch/source"
```

Alternatively, place the complete publisher archives under the local names `real.zip` and `models.zip` in that directory. The [dataset card](https://huggingface.co/datasets/tzuyuanlin/YCBMultiTrack/blob/a2c55bf57fbbe7820275a0c34af4b88276448580/README.md) lists their complete-file checksums. The fetch and rebuild scripts verify the SHA-256 of each consumed span and the entire model file. The sparse archive has a different whole-file checksum from the complete ZIP.

For bitwise video reconstruction, the author used the static Linux x86-64 FFmpeg 7.0.2 binary distributed with imageio-ffmpeg 0.6.0. Its SHA-256 is `e7e7fb30477f717e6f55f9180a70386c62677ef8a4d4d1a5d948f4098aa3eb99`. This optional dependency is only needed to rebuild assets. With imageio-ffmpeg installed, continue offline.

```bash
ffmpeg_path="$(python3 -c 'import imageio_ffmpeg as f; print(f.get_ffmpeg_exe())')"
python3 authoring/rebuild.py "$scratch/source" "$scratch/rebuild" --ffmpeg "$ffmpeg_path"
diff -r environment/assets "$scratch/rebuild/environment/assets"
cmp tests/gt.json "$scratch/rebuild/tests/gt.json"
python3 authoring/audit.py "$scratch/source" > "$scratch/audit.json"
python3 authoring/sensitivity.py "$scratch/source" > "$scratch/sensitivity.json"
python3 authoring/controls.py --source "$scratch/source" > "$scratch/controls.json"
python3 authoring/check_readings.py "$scratch/source" > "$scratch/readings.json"
```

A fresh range download and rebuild reproduced the five assets and the scoring data byte for byte locally. Different codec builds can change the MP4 bytes. The benchmark uses the shipped recording. The numerical programs report their measurements as JSON on standard output. The result files here are the recorded local runs. Small numeric differences are possible across CPU architectures.

The data card at the pinned revision had SHA-256 `9ac742ec9f3384761a68570bf8581ee8fc59873667e16d4d24da36137bc76840`. The full Creative Commons legal text in `NOTICE` was compared to the [published license](https://creativecommons.org/licenses/by/4.0/legalcode.txt). Its source file had SHA-256 `9ba9550ad48438d0836ddab3da480b3b69ffa0aac7b7878b5a0039e7ab429411`.
