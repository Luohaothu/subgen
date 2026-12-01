# deploy

Deployment assets for the Linux host that runs the corpus pipeline. The scripts
assume this layout.

| Path | Contents |
| --- | --- |
| `/home/leo/nas/Other/abc` | Read-only video corpus |
| `/home/leo/.local/share/abc-subtitles-recovery-6` | Local work root |
| `$WORK_ROOT/pipeline-src` | Checkout of this repository |
| `/home/leo/podcast/.venv` | Python environment with `subgen`, vLLM, and the model runtimes |
| `$WORK_ROOT/models` | Model checkpoints |
| `$WORK_ROOT/state` | Inventory, revisions, summaries, progress |
| `$WORK_ROOT/logs` | Stage logs |

Edit the constants at the top of each script when the host layout changes.

## Scripts

| Script | Purpose |
| --- | --- |
| `run_pipeline_supervisor.sh` | Runs the corpus stages, retries a failed stage, verifies the result, and stops the vLLM server |
| `vllm_service.sh` | Starts, stops, and checks the single local vLLM server on port 8123 |
| `download_models.sh` | Downloads the aligner and translation checkpoints with ModelScope |
| `set_translation_workers.sh` | Sets the translation worker count for the next request client restart |
| `reload_supervisor_after_client.sh` | Waits for a request client to exit, then restarts the supervisor |

The supervisor is Linux-only. On macOS or a CPU host, use `subgen serve` and
`subgen` from the package instead. They do not need systemd.

## Run remote FunASR on a Linux CUDA server

Use a dedicated Python environment and a CUDA build of vLLM compatible with
that host's driver. From this checkout on Linux, install the service and its
model runtime together.

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install --torch-backend=auto vllm '.[asr-server]' 'funasr==1.4.26'
```

Use the original `FunAudioLLM/Fun-ASR-Nano-2512` checkpoint directory with
`config.yaml`, `model.pt`, the Qwen tokenizer files, and the CTC tokenizer and
weights.

Set `SUBGEN_ASR_API_KEY` to the same bearer token in both the Linux service
and the pipeline environment. Set `ASR_REVISION` to the 40-character hex commit
of the deployed checkpoint. Use a separate directory for each revision. The
model directory must be writable on the first startup so FunASR can export its
Qwen decoder weights for vLLM. If the service rejects an existing export, start
it from a fresh checkpoint directory for that revision.

```bash
subgen serve-asr \
  --model-path "/srv/models/Fun-ASR-Nano-2512-$ASR_REVISION" \
  --revision "$ASR_REVISION" \
  --host 127.0.0.1 --port 8124
curl --fail http://127.0.0.1:8124/healthz
```

For use from another machine, forward the port over SSH or expose the service
behind an HTTPS proxy. The client accepts plain HTTP on loopback only. With SSH,
the pipeline can use the same loopback URL.

```bash
ssh -N -L 8124:127.0.0.1:8124 user@linux-server
```

On the pipeline host, update the existing `[runtime]` section and add `[asr]`.
Use the same checkpoint commit as `--revision`. Keep the existing `[paths]` and
`[translation]` settings.

```toml
[runtime]
asr_engine = "remote"

[asr]
endpoint = "http://127.0.0.1:8124"
revision = "0123456789abcdef0123456789abcdef01234567"
api_key_env = "SUBGEN_ASR_API_KEY"
timeout_seconds = 120
```

The `[asr]` fields also accept `SUBGEN_ASR_ENDPOINT`, `SUBGEN_ASR_REVISION`,
`SUBGEN_ASR_API_KEY_ENV`, and `SUBGEN_ASR_TIMEOUT_SECONDS`. Set
`SUBGEN_ASR_ENGINE=remote` to select the remote backend via environment.

Before switching the batch runner, choose an unpublished test video whose audio
has been extracted and whose `asr.json` is pending. Run the two stages against an
isolated work root or at a batch boundary. Use the paths to the existing local
VAD and aligner models.

```bash
python -m subtitle_pipeline.corpus_asr_cli --video-id "$VIDEO_ID" --vad-model "$VAD_MODEL"
python -m subtitle_pipeline.corpus_alignment_cli --video-id "$VIDEO_ID" --model-dir "$ALIGNER_MODEL"
```

Verify that Japanese speech results contain `raw.timestamps` and that alignment
reports zero failed segments. If available, include a video that previously used
the FunASR timestamp fallback. Completed ASR artifacts are reused. Partial remote
traces are keyed by checkpoint revision. Restart the batch runner with its new
configuration and bearer token. Set `asr_engine = "funasr"` to return to local
recognition.

The authenticated `POST /v1/asr/transcribe` protocol accepts JSON with an `audio`
array of up to 32 base64-encoded 16 kHz mono PCM16 WAVs. The response contains the
checkpoint `revision` and ordered `results` with FunASR's original `text` and
`timestamps` when available. `start_time` and `end_time` are in seconds relative
to each WAV. The Linux service only needs the ASR checkpoint. The pipeline host
continues to run VAD, forced alignment, translation, and publication.

## Install the systemd unit

The unit runs as a user service because it needs the user's mount namespace and
GPU access.

```bash
mkdir -p ~/.config/systemd/user
cp deploy/systemd/abc-subtitle-pipeline-supervisor.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now abc-subtitle-pipeline-supervisor.service
```

Check the unit and the stage logs with `journalctl --user -u
abc-subtitle-pipeline-supervisor` and `$WORK_ROOT/logs/`.

The `RequiresMountsFor` line waits for the NAS mount and the work root before
the first stage. Keep both paths in sync with the scripts.