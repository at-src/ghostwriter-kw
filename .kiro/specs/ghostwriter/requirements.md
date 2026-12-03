# Requirements Document

## Introduction

Ghostwriter is a free, open-source dictation app that runs on the user's own computer. The user holds a hotkey, dictates, and releases it. Ghostwriter then types the text at the cursor in whatever app has focus.

There are two modes, each with its own hotkey:

- **Silent mode:** the user mouths words without sound, and Ghostwriter reads their lips from the webcam with a FLARE lip-reading model.
- **Voice mode:** the user speaks aloud, and Ghostwriter transcribes the microphone with Parakeet.

An optional local LLM pass fixes small errors before the text is typed. Version 1 supports English, targets Windows for the desktop app, and assumes a computer with an NVIDIA GPU.

Out of scope for version 1: calibration to the user's face (the user mouthing practice sentences to adapt silent mode). Version 1 can save clips locally (Requirement 13.3) so that calibration can use them later.

## Glossary

- **App**: The desktop process: hotkeys, camera, microphone, overlay, tray icon and text insertion.
- **Engine**: The local process that loads the models and turns recordings into text. It listens only on `127.0.0.1`.
- **Dictation**: One recording, from hotkey press to release, and the text produced from it.
- **Silent_Hotkey**, **Voice_Hotkey**: The push-to-talk keys for silent mode and voice mode.
- **Lip_Crop**: A 96×96 grayscale image of the mouth, aligned to a reference face, one per video frame.
- **Face_Crop**: A 96×96 grayscale image of the whole face, aligned to a reference face, one per video frame.
- **Lip_Reader**: The silent-mode recogniser. One of two FLARE models chosen by the user:
  - **FLARE_LLM_Large**: the FLARE Large visual encoder with a Qwen2.5-7B decoder.
  - **FLARE_Large**: the same encoder with FLARE's own small Transformer decoder.
- **Speech_Recogniser**: The voice-mode recogniser: any model `onnx-asr` supports, NVIDIA Parakeet TDT 0.6B v2 by default.
- **Cleaner**: The optional LLM pass that fixes small errors in a transcript.
- **Model_Package**: A folder under the models directory holding one model's weights and a `manifest.json` that describes its files, licence and preprocessing parameters.
- **Overlay**: A small always-on-top window that shows the state of the current dictation and never takes focus.
- **Target_Window**: The window that had focus when the hotkey was pressed.

## Requirements

### Requirement 1: Push-to-talk hotkeys

**User Story:** As a user, I want to hold one key to dictate silently and another to dictate aloud, so that I can pick the mode for the moment without opening any menu.

#### Acceptance Criteria

1. WHEN the user presses and holds the Silent_Hotkey, THE App SHALL start a silent Dictation, and WHEN the user releases it, THE App SHALL stop the recording and send it for recognition.
2. WHEN the user presses and holds the Voice_Hotkey, THE App SHALL start a voice Dictation, and WHEN the user releases it, THE App SHALL stop the recording and send it for recognition.
3. THE App SHALL use right Ctrl as the default Silent_Hotkey and right Alt as the default Voice_Hotkey, and SHALL let the user choose each key from right Ctrl, right Alt, left Alt and right Shift in the configuration file.
4. WHILE a Dictation is recording, THE App SHALL ignore presses of the other mode's hotkey.
5. IF the user presses Esc while a Dictation is recording, THEN THE App SHALL discard the recording and type nothing.
6. IF the user presses any non-modifier key other than Esc while holding a hotkey, THEN THE App SHALL treat the press as a keyboard shortcut, discard the recording and type nothing.
7. IF a hotkey is held for less than 0.5 seconds, THEN THE App SHALL discard the recording and type nothing.
8. THE App SHALL react only to the configured hotkeys, the setup key and Esc, and SHALL NOT record or store any other keystrokes.

### Requirement 2: Silent capture and preprocessing

**User Story:** As a user, I want Ghostwriter to capture my mouth the way the lip-reading model expects, so that recognition is as accurate as the model allows.

#### Acceptance Criteria

1. WHILE a silent Dictation is recording, THE App SHALL read frames from the configured webcam and record a timestamp for each frame.
2. THE App SHALL find face landmarks in each recorded frame and SHALL fill frames without a detected face by linear interpolation between the nearest frames that have one.
3. WHEN a silent recording stops, THE App SHALL resample the frames to 25 frames per second by timestamp and SHALL produce one Lip_Crop and one Face_Crop for each resampled frame.
4. THE App SHALL take the crop size, the reference face points and the alignment method from the preprocessing parameters that the Engine reports for the loaded Lip_Reader.
5. IF no face is detected in more than 20% of the frames of a silent recording, THEN THE App SHALL discard the recording and show the message "Face not visible" in the Overlay.
6. WHEN a silent recording reaches 20 seconds, THE App SHALL stop it and send it for recognition as if the hotkey had been released.

### Requirement 3: Silent recognition

**User Story:** As a user, I want to choose between the most accurate lip-reading model and a lighter one, so that Ghostwriter fits the GPU I have.

#### Acceptance Criteria

1. THE Engine SHALL support FLARE_LLM_Large and FLARE_Large as Lip_Reader choices, and the user SHALL choose one in the configuration file or the tray menu.
2. WHEN the Engine receives the Lip_Crops and Face_Crops of a silent Dictation, THE Engine SHALL return the Lip_Reader's transcript of the whole Dictation.
3. WHEN the user changes the Lip_Reader choice, THE Engine SHALL unload the previous Lip_Reader before loading the new one.
4. IF loading a Lip_Reader fails because GPU memory is insufficient, THEN THE Engine SHALL report an error naming the model, the GPU memory it needs and the GPU memory available.

### Requirement 4: Voice capture and recognition

**User Story:** As a user, I want to dictate aloud when speaking is fine, so that I get the most accurate text.

#### Acceptance Criteria

1. WHILE a voice Dictation is recording, THE App SHALL record mono audio at 16 kHz from the configured microphone.
2. WHEN a voice recording stops, THE App SHALL send the audio to the Engine, and THE Engine SHALL return the Speech_Recogniser's transcript of the whole Dictation.
3. WHEN a voice recording reaches 120 seconds, THE App SHALL stop it and send it for recognition as if the hotkey had been released.
4. IF a voice recording contains no audio above the silence threshold, THEN THE App SHALL discard it and show the message "No speech heard" in the Overlay.
5. THE App SHALL let the user choose the Speech_Recogniser by its `onnx-asr` model name, and a language code for models that take one, in the setup start screen and the configuration file.
6. WHERE the user has turned silent mode or voice mode off, THE Engine SHALL NOT load that mode's models, and WHEN that mode's hotkey is pressed, THE App SHALL show "Silent mode is off" or "Voice mode is off" and SHALL NOT record.

### Requirement 5: Transcript cleanup

**User Story:** As a user, I want an optional LLM pass that fixes small errors, so that the typed text needs fewer corrections, and I want to turn it off when I prefer the raw transcript.

#### Acceptance Criteria

1. THE App SHALL provide a cleanup setting that is on by default and that the user can turn on or off in the tray menu and the configuration file.
2. WHILE cleanup is on, WHEN the Engine produces a transcript, THE Cleaner SHALL return a corrected transcript, and THE Engine SHALL return both the raw and the corrected transcript.
3. THE Cleaner SHALL wrap the transcript in delimiters, SHALL tell the model to treat it as data, and SHALL ask only for corrections of spelling, word forms, punctuation, capitalisation and clearly misread words.
4. IF the Cleaner's output is empty, fails to parse, takes longer than the configured timeout, or differs from the raw transcript by more than the configured word edit ratio, THEN THE Engine SHALL return the raw transcript as the final text.
5. WHILE cleanup is off, THE Engine SHALL return the raw transcript as the final text and SHALL NOT load the Cleaner's model.

### Requirement 6: Text insertion

**User Story:** As a user, I want the text typed where my cursor is, so that dictation works in any app.

#### Acceptance Criteria

1. WHEN the Engine returns the final text of a Dictation, THE App SHALL insert it into the Target_Window by placing it on the clipboard and sending Ctrl+V.
2. WHEN the App has inserted text through the clipboard, THE App SHALL restore the clipboard's previous text, unless another program changed the clipboard in the meantime. In version 1 only text is restored; if the clipboard held only non-text contents, such as an image or files, they are not restored.
3. THE App SHALL add a single space after the inserted text, unless the user turns this off in the configuration file.
4. IF the focused window is no longer the Target_Window when the text is ready, THEN THE App SHALL put the text on the clipboard without pasting it and show the message "Copied to clipboard" in the Overlay.
5. IF the final text is empty, THEN THE App SHALL insert nothing and show the message "Nothing recognised" in the Overlay.

### Requirement 7: Overlay

**User Story:** As a user, I want to see what Ghostwriter is doing, so that I know when it is listening, when it is working and whether something went wrong.

#### Acceptance Criteria

1. WHILE a Dictation is recording, THE Overlay SHALL show the mode and a recording indicator.
2. WHILE a silent Dictation is recording, THE Overlay SHALL show a live view of the user's mouth and SHALL mark when no face is detected.
3. WHILE the Engine is transcribing, THE Overlay SHALL show a working state.
4. WHEN a Dictation ends with text, an error or a message, THE Overlay SHALL show the outcome for 2 seconds and then hide.
5. THE Overlay SHALL never take keyboard focus from the window the user is typing in.

### Requirement 8: Framing check

**User Story:** As a user, I want to know when the camera can't see me well, so that I can fix the light or my position before dictating.

#### Acceptance Criteria

1. THE App SHALL provide a `ghostwriter check` command and a tray menu item that open a camera preview showing the detected face, the mouth region and the result of each check.
2. THE framing check SHALL report: whether a face is detected, whether the face is large enough in the frame, whether the image is bright enough, and whether the head is turned too far from the camera.
3. WHILE a silent Dictation is recording, IF the mean brightness of the face region falls below the brightness threshold, THEN THE Overlay SHALL show the message "Too dark".

### Requirement 9: Engine

**User Story:** As a user, I want the models kept ready in the background, so that each dictation is fast and the desktop stays responsive.

#### Acceptance Criteria

1. THE Engine SHALL listen only on `127.0.0.1` at the configured port.
2. THE Engine SHALL load the models for the configured modes at start and keep them loaded until the configuration changes (Requirements 3.3 and 5.5) or the Engine exits.
3. THE Engine SHALL report its state, the loaded models and the Lip_Reader's preprocessing parameters through a health endpoint.
4. WHEN the App starts and automatic engine start is on, THE App SHALL start the Engine if no Engine answers at the configured address, and SHALL show "Loading models" in the Overlay until the Engine reports it is ready.
5. IF a hotkey is pressed while the Engine is unreachable or not ready, THEN THE App SHALL not start a recording and SHALL show "Engine not ready" in the Overlay.
6. THE Engine SHALL process one Dictation at a time and SHALL queue later requests in arrival order.

### Requirement 10: Setup and model download

**User Story:** As a user, I want one setup command that checks my computer and downloads what I need, so that I can start dictating without manual steps.

#### Acceptance Criteria

1. THE App SHALL provide a `ghostwriter setup` command that checks for a CUDA GPU, reports its name and memory, and states which Lip_Reader choices fit in that memory.
2. WHEN the user runs setup, THE setup command SHALL list each model to download with its size and licence and SHALL ask for confirmation before downloading, unless `--yes` is given.
3. THE setup command SHALL download only from the sources listed in the committed model list, fetching each repository's latest files, so that a model updated in its repository is used by the next setup.
4. IF a download fails, THEN THE setup command SHALL report which model failed and exit with an error, keeping what was already downloaded.
5. WHEN a download is interrupted, THE setup command SHALL resume it on the next run.
6. THE setup command SHALL write a default configuration file if none exists.
7. WHEN setup writes a new configuration file and the user has not chosen a silent model with `--silent-model`, THE setup command SHALL set the silent model to FLARE_LLM_Large if the GPU's free memory covers it (plus the Cleaner when cleanup is on), and to FLARE_Large otherwise, and SHALL report the choice.
8. WHEN setup runs without `--yes` and no configuration file exists, THE setup command SHALL show a start screen that asks which modes to set up (both, silent only or voice only), which silent model and which voice model to use (each with its GPU memory need and languages), the language as a code or a name for voice models that take one (Enter for automatic), and whether to change the hotkeys, which are set by pressing the wanted key. In a Windows console each choice is made with the Up and Down arrow keys and Enter. THE setup command SHALL save the answers before downloading, and SHALL download only the models for the chosen modes.
9. WHEN `ghostwriter app` starts and no configuration file exists, THE App SHALL run the start screen first and then start.
10. WHEN the user chooses "Change models, modes and keys" in the tray menu, presses the setup key (Ctrl+Alt+G by default, configurable), or runs `ghostwriter setup --reconfigure`, THE setup command SHALL ask the start screen questions again with the current settings as the defaults, download what the new choices need, and save the answers.

### Requirement 11: Tray icon and settings

**User Story:** As a user, I want the common settings one click away, so that I don't have to edit files for everyday changes.

#### Acceptance Criteria

1. THE App SHALL show a tray icon while it runs.
2. THE tray menu SHALL let the user choose the Lip_Reader, turn cleanup on or off, choose the camera and the microphone, open the framing check, change the models, modes and keys, open the configuration file and quit.
3. WHEN the user changes a setting in the tray menu, THE App SHALL save it to the configuration file and apply it without a restart.
4. THE App SHALL read all settings from one TOML configuration file in the user's configuration folder.
5. IF the configuration file contains an unknown key or an invalid value, THEN THE App SHALL report the key and the reason and SHALL NOT start.

### Requirement 12: Command-line transcription

**User Story:** As a user, I want to transcribe a recorded video or audio file from the command line, so that I can test recognition without the desktop app.

#### Acceptance Criteria

1. THE App SHALL provide `ghostwriter transcribe <file> --mode silent|voice`, which sends the file through the same preprocessing and Engine path as a live Dictation and prints the final text.
2. WHERE `--raw` is given, THE transcribe command SHALL print the raw transcript as well as the final text.
3. WHERE `--json` is given, THE transcribe command SHALL print the raw text, the final text, the mode, the model and the processing time as JSON.

### Requirement 13: Privacy

**User Story:** As a user, I want my camera, voice and words to stay on my computer, so that I can dictate private text safely.

#### Acceptance Criteria

1. THE App and THE Engine SHALL NOT send video, audio or text to any address other than the Engine's own address.
2. WHEN a Dictation has been transcribed or discarded, THE App and THE Engine SHALL delete its frames, crops and audio, unless the user has turned on saving clips.
3. WHERE saving clips is on, THE App SHALL store each Dictation's crops, audio and texts only in the user's local data folder.
4. THE App and THE Engine SHALL NOT write video, audio or transcript text to logs unless the user has turned on debug logging.
5. THE App SHALL release the camera after it has been idle for the configured idle time, 60 seconds by default, and SHALL read and keep frames only while a silent Dictation is recording or the framing check is open.
