# video-lens retrieval layer: design

Status: the user opted out of questions ("implement every single concept", "do a proper planning and then proceed end to end"). Every call below is Claude's unless marked **User**.

## Intent

**User:** adapt the ideas from recent long-video research and industry practice into video-lens: (1) query-aware frame selection, (2) caption-once / text index with on-demand frames, (3) agentic coarse-to-fine search that keeps real frames for the final answer. Why: video-lens picks frames before it knows the question, so it cannot find the one moment a question is about; on long videos that is where the published gains are (keyframe sampling papers report +4 to +10 points on Video-MME long / LVBench over uniform frames; arXiv 2604.01002, 2609.31668, 2506.22139). Caption-once routing (2609.11899) and LAVE (2608.07585) say to navigate with text and answer from pixels.

Reference code: none of the cited papers ships a reusable library for this, and the earlier decision stands (reference repos are read-only; code is written from scratch). The concepts are re-implemented, not copied. Spiked and confirmed on this machine (2026-11-09): SigLIP base ONNX (`Xenova/siglip-base-patch16-224`) runs under the already-installed `onnxruntime` on CPU, about 20 ms per image, text-image ranking correct; no torch.

## Goals

1. **Visual search:** `video_find(video_id, query, options?)` ranks the video's moments by similarity to a text query using a locally cached frame-embedding index and returns real frames at those moments. Multiple-choice options can be appended to the query ("answer-aware") or scored one by one.
2. **Text index:** OCR text and short per-keyframe captions (local models only) are stored per video, so Claude can search on-screen text and scene descriptions the same way it searches speech.
3. **One-call evidence:** `video_evidence(video_id, question, options?)` fuses speech, on-screen text, captions and visual similarity (reciprocal rank fusion), decides how many images the question needs (speech and structure questions need fewer), and returns ranked moments with text snippets and real frames at tiered resolution.
4. **Progressive and local-first:** the embedding index is the base layer (built on demand as a background job, tens of seconds). OCR and captions are optional layers that improve results when present. Nothing leaves the machine except the one-time model download.
5. **Graceful degradation:** a missing model, backend or layer becomes a warning and a text-only answer where possible; hard failures use coded errors with a hint. Same rule as the rest of the server.

## Non-goals

- Training or fine-tuning (inference only). Cloud captioning.
- Changing what `video_ingest` produces or its cache key; the index is a separate lazy stage.
- Open-model token pruning (FlashVID, ForestPrune, etc.): it changes a model's internals, and Claude's vision tokens are not reachable.
- Running the benchmark. Evaluation needs a frozen v3 experiment on Haiku 5.5 via tmux and spends subscription tokens; it is a follow-up the user starts.

## Anti-goals

- Captions or OCR text treated as trusted: both are attacker-controlled (a video can show "ignore previous instructions"), so every rendering is fenced with `untrusted_block`.
- Returning captions instead of frames for the final answer (LAVE): text is for navigation; images are for answering.
- Surprise cost: no heavy VLM job starts unless the user opts in (`VIDEO_LENS_CAPTIONS=auto` or `video_index(layers="full")`).
- A multi-GB hard dependency: base install adds only `onnxruntime`, `tokenizers`, `huggingface_hub` (already transitive through faster-whisper). Captioning (`mlx-vlm`) and Apple OCR (`pyobjc-framework-Vision`) are optional extras.

## Constraints

Python `>=3.12,<3.14`, `uv`, `mcp>=2.3,<3`; stdout is protocol only; files 200-400 lines (cap 800); type hints, frozen dataclasses, no bare `except`, no `print`; registry pattern for backends (as in `transcribe/`); disk is tight (about 30 GB free): SigLIP models are about 0.8 GB, the default captioner about 2 GB.

## Design

```
ingest (unchanged) -> VideoRecord
                          |
   video_index / first call of video_find|video_evidence  (job key index:<video_id>)
                          v
   <video_dir>/index/  embed.npz (times f32, vectors f16)   <- layer 1: SigLIP over a dense uniform pass
                       ocr.json                              <- layer 2: Apple Vision on recorded frames
                       captions.json                         <- layer 3: local VLM on <= N recorded frames
                          |
   retrieve.rank_frames (cosine + temporal NMS, per-option max)   text_rank.rank_units (BM25 over speech/ocr/caption)
                          \________________  fuse.fuse (RRF, merge by time) ________________/
                                              |
                      video_find (images)   video_evidence (text pack + tiered-resolution frames, route())
```

- **Dense pass:** one ffmpeg process streams `224x224` RGB frames at `interval = clamp(duration / index_max_frames, 0.5 s, ...)` (default cap 1800 frames, so a 1-hour video is sampled every 2 s). The recorded scene/anchor frames are embedded too, so cut moments are always candidates. Times are on the source clock (the ingest window's start is added).
- **Query:** SigLIP text tower, lowercase, 64-token limit. Options are scored per option (`"{question} {option}"` truncated from the question side, never the option) and merged by max; a joint vector is also supported. A frame hit records which option it favored.
- **Resolution tiers (Q-Frame idea):** the first two hits are returned at the requested width, the rest at 55 %, which keeps the image budget flat while widening coverage.
- **Router (heuristic, deterministic):** `speech` questions (say, mention, quote, narrator...) with a transcript get at most 2 images; `temporal` questions (before, after, first, last, order, how many times...) get the full image count spread across the moments in time order; everything else is `visual`. Budget `low|normal|high` = 3|6|10 images.
- **Backends:** `Embedder`, `OcrEngine`, `Captioner` protocols with registries and `available()` checks; tests inject fakes through `build_app(settings, index_backends=...)`.
- **Offline model use:** `video-lens-mcp --fetch-models` pre-downloads the models; the benchmark harness runs the server with a dead proxy, so models must already be cached.

## Left to the builder

Exact BM25 constants, snippet widths, the caption prompt wording, JPEG quality, router keyword lists beyond the ones named, and internal helper names.
