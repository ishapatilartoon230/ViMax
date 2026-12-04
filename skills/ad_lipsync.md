# Skill: speaking on camera (lip-sync)

A person who speaks on camera is the hardest shot in an ad. When the mouth and the voice disagree, the viewer stops believing everything else.

## How it works here
- Lips and voice match only when one generated clip makes both together. A line marked `on_camera: true` is spoken inside its own clip; the separate narrator voice is never laid over a moving mouth.
- When the script shows a person talking in a shot that carries a line ("grandma talking", "speaking warmly", "says to camera"), that scene is `on_camera: true`. This comes first: a talking face with a separate voice laid over it never syncs.
- Everywhere else the line is voice-over and nobody on screen moves their mouth.

## Plan the shot so it can sync
- Clear face first. Close-up or medium shot, front or three-quarter view. No tiny faces in a wide shot and no extreme side profile: the mouth cannot be seen well enough to sync.
- Nothing in front of the mouth: no hand, phone, cup, microphone or hair across it.
- One speaker per scene. Anyone else in the frame listens with their mouth closed and reacts (a smile, a nod).
- Keep dialogue, reaction and action as separate beats. A person does not deliver a line while also doing a big action; let them finish the gesture, then speak, or speak, then act.
- Small natural movement while speaking (head, eyebrows, one hand) is good. A gesture belongs to the words it illustrates and happens during them, not after.

## Length
- Write the whole line in the scene where the person starts saying it. If the script cuts to another shot while the line is still going, that is fine: the same voice carries on over the next shots. Never turn the line into voice-over because of that cut.
- A line too long for one clip (about 2.6 words per second) is split into two lines at a sentence break, each with its own scene.
- The speaker starts talking on the first frame. No silent stare before the first word.

## Voice
- The voice must fit the person seen: age, gender, accent, role. Describe it once and repeat the same description for every on-camera line of that person.
- The on-camera voice and the narrator's voice are the same voice when the narrator is that visible character.
- No music inside an on-camera clip; music is added in the edit so it can dip under the words.

## Under voice-over
- People seen during voice-over never mouth words. Give them a silent action in `motion`: smiling, laughing, nodding, tapping, looking at the phone.
- Do not cut from a voice-over line straight into an on-camera line with no gap; leave 0.2 s so the two voices do not collide.

## What counts as a failure
- The voice continues while the face or body freezes, stalls or loops.
- The mouth is still moving after the line has ended, or closed while words are heard.
- The voice clearly does not belong to the person on screen.
Any of these in a close-up means that scene is generated again. In a wide shot a slight mismatch is tolerable; say so in `notes`.
