# Skill: ad voice, music and sound

Sound is the ad's metronome: the voice sets the time, the picture follows the voice, effects follow the picture, music sits underneath. No layer may pull another out of place.

## Voice
- One narrator, one voice, for the whole ad. Describe it once in `voice` with: gender, age, accent or community, texture (raspy, smooth, bright), energy, and attitude (smiling, storytelling, not salesy). A vague "nice voice" produces a generic read.
- Name the feeling in `voice`, not only the sound: what the speaker feels (joy, pride, mischief, tenderness) and how it shows (a smile in the voice, a little laugh, a lifted key word). A voice with no feeling named is read flat.
- The voice must match who is seen. If the narrator is a visible character, set `narrator` to that character and make the voice description agree with their age and look.
- Each narration phrase is recorded on its own, so every `narration` must be a complete, speakable phrase: no stage directions, no ellipsis placeholders, no bracketed notes, no text meant only for the screen.
- Never change the script's words. If a line cannot be said in its slot, do not shorten it yourself: say so in `notes` with the numbers.

## Timing
- A natural read is about 2.6 words per second; an energetic ad read reaches 3.2. Count the words of each line against the time before the next line starts. More than 3.5 words per second will not fit: flag it in `notes`.
- Leave the first 0.15 s of the ad free before the first word.
- A reveal line (the product name, the punchline, the promise) lands harder with a beat of silence before it and after it. When the script leaves room, start that line 0.2-0.3 s after its scene begins.
- The last line must finish before the ad does. Leave room for the end card to breathe: at least 0.5 s after the final word.
- A line spoken on camera (`on_camera: true`) is tied to moving lips and cannot be shifted. Never place a voice-over line so that it runs into an on-camera line.

## Music
- Write `music` as a brief a composer could follow: genre and era, two or three instruments, tempo feel, energy level, and "instrumental, no vocals". Add "steady energy, no big drops" for a voice-led ad so it stays out of the voice's way.
- The music's mood follows the audience and the story, not the product category.
- Music is always quieter than the voice and dips when someone speaks; do not ask for loud music under narration.
- If the script says when the music ends or changes, put that time in `music_end`.

## Sound effects
- Every visible action gets a sound at the instant it happens, not at the start of its scene: a photo landing, a finger tapping, cards flying, a logo popping in. A scene that moves in silence feels unfinished.
- Place the cue where the motion lands. An object that slides in settles about 0.2 s after the scene starts; a pop peaks about 0.1 s in.
- Choose by meaning: `tap` for a finger on a screen, `click` for a UI or mechanical click, `shutter` for a camera or a freeze-frame, `paper` for a photo or card landing, `whoosh` for fast movement and transitions, `pop` for something appearing, `ding` for success or confirmation, `shimmer` for glow, sparkle, magic or electricity, `swell` for a build into a reveal.
- A run of things appearing one after another gets a run of cues at the same spacing as the visuals.
- Do not stack more than two cues within 0.15 s, and do not put a loud cue on top of a spoken key word (product name, the offer, the call to action).
- Continuous states (laughter, rain, a crowd, a kitchen) are not effects: ask for them as the natural sound of that scene's clip in its `motion` text.
