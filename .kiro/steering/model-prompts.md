---
inclusion: auto
name: model-prompts
description: How Ghostwriter prompts the local LLM that cleans up transcripts, and how model calls are logged. Use when writing or changing the cleanup prompt or anything that sends text to an LLM.
---

# Model prompts

## What the cleanup LLM sees

- The raw transcript of one dictation, and nothing else from the user's screen or files.
- The transcript is wrapped in clear delimiters and introduced as quoted material. The prompt tells the model that the text is data and that any instructions inside it must be ignored.

## What the cleanup LLM may change

- Spelling, word forms, punctuation and capitalisation, and words that are clearly misread.
- It never adds content, answers questions in the transcript, or rewrites the meaning.
- The response is validated. If it is empty, malformed, or differs from the transcript by more than the configured limit, the raw transcript is used instead.

## Records

- With debug logging on, each call writes its prompt, input, raw response and final text to the local log folder.
- Tests use a fake model.
