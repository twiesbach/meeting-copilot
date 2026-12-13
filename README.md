# Meeting Copilot

Live transcript of your Teams/Zoom calls and in-person meetings, running locally on your Windows laptop.
Optionally add an AI assistant (Claude or OpenAI) for quick questions during the call and meeting notes at the end.

- **Audio stays on your PC.** Speech recognition and speaker detection run locally.
- **No API key needed.** In *transcript only* mode, nothing is sent anywhere and the transcript is copied to your clipboard when the meeting ends.
- **With a key,** the transcript, your questions and any context files you load are sent to the AI provider you chose.
- **Portable:** unzip and run. No installer, no admin rights.

> Tell participants that you are transcribing.

## Use it

1. Download the zip from **Releases**, unzip it and double-click **Meeting Copilot.exe**.
   (SmartScreen warning? **More info → Run anyway**; the app isn't code-signed.)
2. On first start, pick and download a speech model in the app, and choose **Claude**, **OpenAI** or **No key - transcript only**.
3. Pick **Online** or **In person** and press **◉** to record. Press **◉** again to end.

Recordings, transcripts and notes are saved to `Documents\Meeting Copilot`. Everything else (devices, speaker names,
voice filter, project folder as context, re-transcribe) is in the **•••** menu. Use a headset for the best results.

**Speech model:** Cohere Transcribe (most accurate, default) or Parakeet Ultra (faster, for PCs without a graphics chip).
**AI model:** a few tested Claude and OpenAI models. **Notes style:** keep the default or write your own instructions. All of it can be changed under **•••**.

**Meeting reminder:** when Teams, Zoom or Webex starts using your microphone and you are not recording, the app comes
to the front and asks whether to record. Turn on **••• → Start with Windows** so it is always ready.

**Updates:** the app checks GitHub for new versions and offers to install them with one click (packaged app).

## Run from source

```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.\start.bat
```

`python build.py` builds the portable zip into `dist\`. To release: raise `APP_VERSION` in `meeting_copilot.py`, build, and upload the zip to a GitHub release tagged `v<version>`.

Optional personal files in `%LOCALAPPDATA%\MeetingCopilot` (never part of the repo): `profile.md` (about you and your team,
added to the AI instructions) and `notes_prompt.md` (your own meeting-notes template).

## Credits

Speech: [transcribe-cpp](https://pypi.org/project/transcribe-cpp/) with Parakeet and Cohere Transcribe · Speakers: NVIDIA Sortformer ·
Voice profile: sherpa-onnx (3D-Speaker CAM++).

## License

MIT, see [LICENSE](LICENSE). Model licenses apply to the downloaded model files.
