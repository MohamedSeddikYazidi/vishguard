# Dataset v1 splitting protocols

Split v2 at cosine 0.85 is the current proposed frozen protocol for RQ1. Split v1 at 0.90 remains recoverable as a historical protocol. Both use the same Dataset v1 source bytes and the same call-level algorithm.

## Investigation

The local `data/vishguard/annotations_with_audio.json` snapshot contains 3,059 records, one per synthetic call. `id` identifies the call, `type` is the binary target (`fraudulent`: 1,530; `legitimate`: 1,529), `script` is the transcript, and `audio_path` links the recording. All 3,059 IDs are unique and all 3,059 referenced audio files and basename-matched transcript files exist. Languages are English (1,065), Arabic (998), and French (996). The `metadata.audio_path` field does not resolve as a path under `data/vishguard`; use the top-level `audio_path`.

Normalized text (Unicode NFKC, case folding, whitespace collapse) has 348 repeated-text groups. IDs encode target labels and must never be model predictors. Annotation fields may be target-adjacent. The source documentation and any official baseline split files described in the README are absent from this local snapshot. Speaker, script-template, campaign, and augmentation ancestry IDs are absent from the annotation schema. A single synthetic voice per language is described in the README; a speaker-disjoint evaluation cannot be demonstrated from these records.

ASLC-448 is a separate conversation-level dataset: 448 text conversations (246 `scam`, 202 `not_scam`), 422 with linked audio in the audio workbook and CSV. Its text table has unique conversation IDs, no missing ID/text/target, and no exact normalized duplicate conversations. The README's audio class counts differ from the text table; reconcile coverage by ID before audio evaluation. ASLC is reserved for the separate RQ3 transfer evaluation. Its labels are semantically compatible, but a cross-dataset label mapping must be recorded by the eventual evaluation pipeline. No ASLC rows are included in this v1 development split.

## Shared algorithm and historical Split v1

The split unit is a VISHGUARD call ID, and text/audio for that ID must follow the same partition. The splitter constructs connected groups of calls whose normalized transcripts have character 3–5 gram TF-IDF cosine similarity at least 0.90. Before vectorization it applies Unicode NFKC, Unicode case folding, whitespace collapse to one ASCII space, and edge trimming. Punctuation and diacritics remain. Scikit-learn's default smoothed IDF and L2 normalization are used; the sparse vector dot product gives cosine similarity. IDF is fitted on all transcripts solely to identify split relationships, never as a model preprocessing fit. Every pair above threshold creates an edge; union-find places each connected component in one split, including A–C when A–B and B–C qualify but A–C does not. This includes exact duplicates. It then allocates each group, intact, to train/validation/test using a seed-stable, per-class greedy balance rule. The method is independent of input row order and does not silently switch to a random split. Mixed-label similarity groups or schema errors abort generation; no samples are excluded.

The threshold is an operational near-duplicate rule, not proof of independent scripts. It yielded 2,152 groups, 322 with multiple calls, maximum group size 16, and no mixed-label groups in this snapshot. More distant template variants, shared TTS voice, or shared noise assets may still connect partitions. A future provenance audit can refine the grouping rule and requires a new split version.

### Threshold sensitivity audit (2026-12-12)

These calculations used the same source rows in memory and did not write the v1 manifests. All three thresholds passed the configured size and class tolerances, with no mixed-label groups. The 0.90 threshold was an operational choice; no independently verified template provenance or manual pair review establishes it as a natural boundary. Model performance was not used to choose a threshold.

| Cosine threshold | Groups | Largest group | Mixed-label groups | Feasible | Groups crossing current v1 partitions |
|---:|---:|---:|---:|---|---:|
| 0.85 | 2,107 | 21 | 0 | Yes | 13 (99 calls) |
| 0.90 | 2,152 | 16 | 0 | Yes | 0 |
| 0.95 | 2,211 | 16 | 0 | Yes | 0 |

The 0.85 result motivated a separately versioned Split v2. It does not prove those calls are the same script or recording. The threshold was selected from relationship evidence, not model scores.

Requested ratios are 70/15/15. Actual sizes are train 2,139, validation 460, and test 460. Train has 1,070 fraudulent and 1,069 legitimate; validation and test each have 230 of each class. There are zero excluded calls, ID overlaps, or detected similarity-group overlaps. Ratio tolerance is 0.02 of all samples; class ratio tolerance is 0.03 per class. Both are checked before output and on validation. The test partition is frozen for final model comparison; model selection uses training and validation only.

| Split | Arabic | English | French |
|---|---:|---:|---:|
| Train | 696 | 709 | 734 |
| Validation | 168 | 157 | 135 |
| Test | 134 | 199 | 127 |

The source annotation SHA-256 is `122df959a76ec4161599c8c590468c33298ab1e63a8b21733799cb4706047d49` for this local snapshot. The split is class balanced, but language counts vary because group integrity and class balance take priority over language stratification.

## Split v2 decision and comparison

An in-memory review of the 13 Split v1 crossing components (99 calls) found 163 direct similarity links between formerly separate v1 groups in the 0.85–0.90 interval. All 163 links connect calls of the same language and target class. Their token-set Jaccard overlap ranges from 0.745 to 0.905 (median 0.833), character sequence alignment ratio from 0.832 to 0.977 (median 0.928), and shorter/longer transcript-length ratio from 0.915 to 1.000 (median 0.972). These aggregate measures support minimally modified or shared-template scripts more strongly than unrelated calls that merely share common vocabulary. They do not establish a common source script or campaign because that provenance is unavailable. Six of the 13 components contain some pairs below 0.85 due to transitive closure; the lowest pairwise cosine is 0.769 and the lowest pairwise token overlap is 0.714. Their maximum size is 19 calls, so no giant component was formed in this reviewed subset. No transcript content or call IDs are reported here.

The conservative policy is to group at 0.85 and freeze the resulting assignments as Split v2. This adds 45 merged components relative to v1 (2,107 groups versus 2,152), and the largest group rises from 16 to 21. There are no mixed-label components. Dataset v1 is the unchanged source snapshot; Split v1 and Split v2 are independent, versioned assignments of that same snapshot. The archived configuration is `configs/splits/v1.yaml`; current `params.yaml` sets threshold 0.85, seed 42, ratios 70/15/15, and `artifacts/splits/v2`.

| Version | Train | Validation | Test | Fraudulent / legitimate in train | Fraudulent / legitimate in val and test | Groups |
|---|---:|---:|---:|---:|---:|---:|
| v1 | 2,139 | 460 | 460 | 1,070 / 1,069 | 230 / 230 each | 2,152 |
| v2 | 2,139 | 460 | 460 | 1,070 / 1,069 | 230 / 230 each | 2,107 |

| Version / split | Arabic | English | French |
|---|---:|---:|---:|
| v1 train | 696 | 709 | 734 |
| v1 validation | 168 | 157 | 135 |
| v1 test | 134 | 199 | 127 |
| v2 train | 710 | 752 | 677 |
| v2 validation | 147 | 159 | 154 |
| v2 test | 141 | 154 | 165 |

Exactly 1,400 calls changed partition between versions: 304 train→test, 296 train→validation, 304 test→train, 100 test→validation, 296 validation→train, and 100 validation→test. Most moves are downstream effects of the deterministic greedy allocator reordering groups after mergers; the count is not the number of newly detected near duplicates. No v1 assignment or artifact was changed. Its source, configuration, manifest, metadata, and report hashes remained identical after the versioned DVC reproduction. The v2 source SHA-256 is the same as v1; its configuration SHA-256 is `1d0d64906722bb9a143e2f511a14ccfd6e155542dbdb270fe12c066a5e488660`.

RQ1 should compare text, audio, and fusion models on the same **v2** call IDs, with the test partition reserved for final evaluation. RQ2 leave-one-language-out is a separate protocol and must not be inferred from these mixed-language splits. RQ3 evaluates transfer to ASLC-448 and synthetic perturbations separately; the ASLC audio subset has fewer examples than its text table, so modality-specific coverage must be reported. Split v2 reduces detected transcript leakage under the 0.85 rule; it does not prove speaker, campaign, template, recording-content, or all possible leakage independence.

## Reproduction and use

`params.yaml` owns all current split settings. Python 3.13.12 and direct split dependencies are declared in `.python-version` and `pyproject.toml`; `uv.lock` resolves the transitive packages. The project uses an isolated uv `.venv`, including DVC with S3 support. See [ENVIRONMENT.md](ENVIRONMENT.md) for clean setup and platform limitations. From that environment, run at the repository root:

```powershell
python -m unittest tests.test_splits -v
python -m dvc repro
python -m src.data.splits validate
python -m src.data.splits validate --params configs/splits/v1.yaml
```

The DVC pipeline reads the annotation file and audio directory tracked by `data.dvc`, the splitter source, `pyproject.toml`, `uv.lock`, and each version's split parameters. It writes separate ID manifests plus deterministic metadata/report files under `artifacts/splits/v1/` and `artifacts/splits/v2/`, outside the `data.dvc` output. `dvc.lock` records both stages and exact local input/output hashes. `split_metadata.json` records the annotation SHA-256, configuration SHA-256, software versions, group statistics, class counts, and manifest SHA-256 values. The annotation hash does not certify audio bytes; DVC tracks the audio directory, and `dvc status` checks its state. Generation and validation reject missing or multiply linked audio paths, but do not verify WAV decoding or recording identity. `read_manifests(Path("artifacts/splits/v2"))` loads the current three ID lists without regenerating splits; future model code must join these IDs to the authoritative annotation file and use only the appropriate split. Run `validate` before model training, especially after changing the data or config. A forced reproduction under the clean uv environment preserved all ten frozen v1/v2 artifact hashes locally.

Once an S3 DVC remote is configured and the pipeline outputs have been uploaded by an authorized teammate, others can check out the same Git revision, use `dvc pull`, and run the validation command. This local implementation uses no AWS credentials and does not alter remote configuration.

The manifests are DVC stage outputs and must not be added separately with `dvc add`. Changing the split rule, threshold, source snapshot, or parameters again requires a new reviewed split version before comparing models. V1 remains available through its versioned configuration, separate DVC stages, cached DVC outputs, and the same Git/DVC snapshot once those files are published by an authorized teammate.
