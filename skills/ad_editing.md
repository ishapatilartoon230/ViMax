# Skill: ad editing and assembly

The edit is where an ad is won or lost. Every second must show something new, and nothing may sit on screen dead.

## Timing authority
- The voice is the clock. Each scene's length comes from the words spoken over it; the picture is cut to the voice, never the voice to the picture.
- The ad ends with its last word plus the end-card hold. No silent tail, no picture running on after the sound has finished.
- A scene that only exists to fill time is cut. If the script leaves a gap, give it to the end card or to a beat of silence before the reveal line.

## Clip length against scene length
- A clip must be at least as long as the scene that uses it. Never plan a scene longer than the clip the model can make: split it at a natural beat into two scenes instead.
- A frozen last frame is never used to pad a short clip. The only still moments are deliberate: a freeze-frame the script asks for, a photo card, a panel, the end card.
- If a still must cover time, give it deliberate movement (`push_in`, a slide-in, a pop) so it never reads as a stuck video.
- Trim a clip to where its action is complete and seen; do not show the model's idle seconds after the action.

## Cuts
- Cut on the action or on the word, not between them. A new scene starts on the first syllable of its line or on the peak of the movement.
- Change something at every cut: shot size, subject, place or colour. Two near-identical shots in a row look like a glitch.
- Footage to footage is a hard `cut`. Reserve `whip`, `flash` and `zoom_through` for one or two moments that deserve them (the turn in the story, the product reveal).
- Shots get shorter as the ad builds and longest at the end card. A run of fast shots (under 1.2 s each) needs one calmer shot after it.

## Text on screen
- Text never covers a face, a hand doing the action, or the part of a screen the scene is about. Leave its `position` empty so the editor picks a clear row; set it only when the script says where.
- Keep all text inside the safe area: nothing in the top 10% or bottom 12% of a vertical frame, where the platform draws its own buttons.
- One caption on screen at a time, at most two short lines, readable in the time it is shown (about 0.3 s per word, never under 0.8 s).
- Text is always added in the edit. Never ask the image or video model to draw captions, slogans or buttons that must be read exactly, except labels listed in `exact_text`.
- A caption that repeats the spoken words appears with them, not before.

## Sound in the edit
- Generated clips often carry sound nobody asked for (stray speech, music). Only an on-camera line or natural scene sound is kept from a clip; anything else is left out.
- Music runs under the whole ad without a gap and ends with the picture, not before it.

## Before calling it finished
- No black frames, no frozen stretch outside a deliberate hold, no picture without sound.
- Every spoken line is heard whole: none cut off, none overlapping another.
- The person seen speaking sounds like that person (age, gender, role).
- If something could not be fixed, say exactly which scene and what is wrong in `notes`. Never report a flawed cut as finished.
