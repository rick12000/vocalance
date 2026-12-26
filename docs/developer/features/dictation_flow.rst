Dictation Flow
##############

.. sectnum::

The command flow described in :doc:`command_flow` handles short, discrete
inputs. Dictation is the other consumer of ``AudioChunkCapturedEvent``: a
long-running session that transcribes continuous speech locally, optionally
rewrites it with a local language model, and types the result. Sessions can last
anywhere from a few seconds to several minutes.

The Session Model
==================

The key design choice is that dictation uses **two separate recognizers running
in parallel**. One produces the dictated prose; the other watches for control
words (stop trigger, pause trigger, and formatting modifiers). The outputs of
both feed into a single coordinator that decides what to do with them.

This separation exists because the two recognition tasks have opposite
requirements. Dictation requires a high-accuracy model that handles continuous
natural speech with built-in punctuation and casing. Command recognition
requires a model that is fast, deterministic, and precise on a small
vocabulary of exact phrases. No single speech model is optimally suited to both;
using two specialised ones is simpler than compromising with a single general
one.

.. mermaid::

   flowchart LR
       Cmd[DictationCommandParsedEvent] --> Coord[DictationCoordinator]
       subgraph Audio["Audio routing"]
           Chunks[AudioChunkCapturedEvent] --> Buf[SessionAudioBuffer]
           Chunks --> Seg[CommandSegmenterService]
           Seg -->|utterance clips| CSpeech[CommandSpeechService<br/>Vosk side channel]
       end
       subgraph Recognition["Recognition"]
           Buf -->|pause-sealed chunks| Pre[BackgroundChunkPredecoder]
           Pre --> PK[ParakeetEngine<br/>offline CPU ONNX]
           Coord --> Buf
           CSpeech -->|DictationControlEvent| Coord
       end
       subgraph Output["Output"]
           Coord --> LLM[LLMService<br/>Smart / Amend]
           Coord --> Type[Typed text]
           LLM --> Type
       end

``DictationCoordinator`` is the central hub. It buffers captured PCM audio in
``SessionAudioBuffer``, seals long completed segments at quiet pauses for
incremental background decoding via ``ParakeetEngine``, excises spoken control
words from the live tail using Vosk timestamps, and applies post-processing and
hotword corrections before typing the final result.

The Speech Engine: Parakeet TDT 0.6B v2
----------------------------------------

The primary recognizer for dictation is **NVIDIA Parakeet TDT 0.6B v2**
(``int8`` quantized ONNX, English-only, CC-BY-4.0), executed locally on CPU via
``sherpa-onnx`` (``OfflineRecognizer.from_transducer``,
``model_type="nemo_transducer"``, ``provider="cpu"``). No GPU is required and
no audio or text ever leaves the machine.

To keep stop-time latency low and memory usage flat on multi-minute sessions:

- Audio is captured at 16 kHz mono ``int16`` into ``SessionAudioBuffer``.
- A **live-tail safety guard** (default ``2.5 s``) stays unsealed at the head
  of the buffer so spoken stop, pause, and modifier triggers can always be
  excised by timestamp before their audio ever reaches the ASR model.
- Once at least ``min_chunk_seconds`` (default ``15.0 s``) sits strictly behind
  that guard, ``SessionAudioBuffer.pop_ready_span`` looks for a clear sustained
  quiet pause (default ``>= 350 ms``) and seals the prefix at the midpoint of
  that pause — never mid-word, with zero overlap or gap.
- If the user speaks continuously past ``max_segment_seconds`` (default
  ``30.0 s``) without a sustained pause, it falls back to the quietest
  ``100 ms`` window inside the trailing ``4.0 s`` so chunk sizes and latency
  stay strictly bounded.
- Sealed chunks are handed to ``BackgroundChunkPredecoder``, a single daemon
  worker thread (``parakeet-predecode``) that decodes chunks sequentially on
  CPU and immediately frees each chunk's PCM samples after decoding.
- On stop, the worker finishes any in-flight chunk and ``ParakeetEngine``
  decodes only the short unsealed tail, then merges contiguous segments by
  modifier ``group_id``.

Keeping Control Words Out of Dictation
----------------------------------------

While recording, ``CommandSegmenterService`` emits utterance clips with
``(start_ts, end_ts)`` timestamps to ``CommandSpeechService``. When Vosk
recognizes a standalone stop, pause, or modifier trigger, it emits a
``DictationControlEvent`` carrying those timestamps (only when the clip
duration is plausibly a standalone trigger rather than merged prior speech):

- **Stop** calls ``truncate_from(start_ts)`` on ``SessionAudioBuffer`` to drop
  the stop word and anything after it.
- **Pause** calls ``excise_time_range(start_ts, end_ts)``.
- **Modifier toggle** calls ``excise_time_range(..., marker_at_cut=...)``,
  removing the modifier word and inserting an exact span boundary at the cut.

``strip_control_words`` remains as a lightweight fallback filter for any edge
case where a trigger clip merged with adjacent speech.

Session Modes and the State Machine
=====================================

Session Modes
--------------

A **mode** is fixed when the session starts and cannot change during the session.
All four active dictation modes buffer audio, pre-decode paused chunks in the
background, and deliver one finished batch output when the session stops.

.. list-table::
   :widths: 15 85
   :header-rows: 1
   :class: uniform-rows

   * - Mode
     - Behaviour
   * - Hidden
     - Record and pre-decode silently. On stop: decode the remaining tail,
       apply post-processing and hotword corrections, and type the complete
       transcript once.
   * - Type
     - Same batch delivery as Hidden without a trailing space, plus an
       audio-energy silence watcher (``TypeSilenceTracker``) that auto-stops
       after the configured silence timeout. Initial modifiers default to
       ``strip`` and ``diminish``.
   * - Smart
     - On stop: pass the finished transcript (plus active hotwords) to the
       local LLM for rewriting before typing.
   * - Amend
     - Same as Smart with a different input: the user's *currently selected
       text* is passed to the LLM as input, and the spoken dictation becomes
       the rewrite instruction.

The State Machine
------------------

.. mermaid::

   flowchart LR
       Idle[IDLE] -->|start command| Rec[RECORDING]
       Rec -->|pause| Paused[PAUSED]
       Paused -->|unpause| Rec
       Rec -->|stop| Trans[TRANSCRIBING]
       Paused -->|stop| Trans
       Trans -->|Hidden / Type| Idle
       Trans -->|Smart / Amend| Proc[PROCESSING_LLM]
       Proc -->|LLM done / fail| Idle

State transitions are validated against ``VALID_DICTATION_STATE_TRANSITIONS``
in ``dictation_coordinator.py``. Invalid transitions raise immediately.

Text Shaping
=============

After decoding, spans sharing the same modifier ``group_id`` are joined with
``join_transcript_segments`` and rendered in spoken order through
``render_spans``:

- **Casing modifiers** (``upper``, ``capitals``, ``camel``, ``snake``,
  ``kebab``, ``diminish``) and **punctuation modifiers** (``spelling``,
  ``strip``) are mutually exclusive within their group and applied per span.
- **Aliases** run via a two-pass placeholder substitution inside
  ``DictationSegmentPipeline`` so modifier casing never mutates an alias body.
- **Control-word fallback stripping** (``strip_control_words``) cleans up any
  un-excised trigger artifacts and collapses mismatched duplicate trailing
  punctuation.
- **Hotword corrections** (``HotwordService.apply_corrections``) run across
  all modes, and hotwords are also appended to LLM prompts in Smart and Amend
  modes.

LLM Rewriting
==============

Smart and Amend pass the finalized transcript to ``LLMService`` (local
``llama-cpp-python`` or an explicit loopback-only OpenAI-compatible endpoint).
The coordinator publishes ``LLMProcessingStartedEvent``, waits for the popup's
``LLMProcessingReadyEvent``, streams tokens via ``LLMPartialTokenEvent``, and
types the completed result on ``LLMProcessingCompletedEvent``.

The Popup as a State Mirror
============================

The dictation popup owns no state. Its controllers subscribe to
``DictationStatusChangedEvent``, ``DictationSessionEvent``,
``DictationModifierStateChangedEvent``, ``LLMProcessingStartedEvent``,
``LLMPartialTokenEvent``, and ``LLMProcessingCompletedEvent``.
