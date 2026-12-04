# Skill: ad motion and edit rhythm

Every movement needs a reason to happen now, and the reason is what the viewer is hearing or reading at that moment. Motion with no reason (drifting, floating, the same slow zoom on every shot) is noise.

## Anchor motion to the words
- Tie each action to the phrase it illustrates: the thing appears as its name is spoken or shown.
- Things that pop in (labels, cards, a logo) start 0.1-0.2 s before their word so they are fully there when it lands.
- Instant actions (a tap, a snap, a card slapped down) happen a quarter second before the word: the viewer should see it, then hear it named.
- Two key words in one scene mean two actions, one after the other, never both at once.

## Writing `motion` for generated clips
- Order: what the subject does, then how the surroundings respond, then the camera. A prompt that opens with the camera makes people stand frozen.
- Two or three actions per clip at most. More than that and the model performs only some of them.
- The action starts on the first frame. No slow build-up: only the first seconds of a clip are used.
- The still is the start, the clip is the change. For a transformation or reveal, the opening image shows the "before"; the motion carries the change.
- Give people something small and alive to do even in a calm shot: a blink, a breath, a glance, a hand settling. A shot may be still; it must not be dead.
- For very short scenes (under 1.5 s) ask for exactly one small, readable action.

## Camera
- Default is a steady camera with a lively subject. Use a camera move only when it shows something new or lands on the product.
- `push_in`: to settle on a face, a detail or the product. `push_in_fast`: to build into the next beat. `pull_out`: to reveal the whole setting at the end of a thought.
- Never give neighbouring scenes the same move in the same direction. Never put a push-in on every scene.
- After any move, let the frame hold long enough to read the result.

## Entrances and exits
- Choose the entrance by what the object is: a photo or card `slide`s in and settles; UI, labels and logos `pop`; a memory or freeze-frame uses `zoom_out_reveal`; a change of time or place can take a `flash` or `zoom_through`.
- A group of things arriving together is staggered, never simultaneous.
- Use hard `cut`s between footage scenes. Rhythm comes from changing shot size, action and subject, not from dissolves. Save `fade` for the very start or end.
- Alternate direction and tilt between consecutive cards (left then right, small tilt one way then the other) so a series feels hand-laid, not stamped.

## Rhythm
- An ad breathes in three speeds: a hook that holds long enough to understand (2-3 s), a fast middle (0.6-1.2 s per beat), and a held ending (2.5 s or more on the call to action).
- Do not cut before an action has finished and been seen.
- A caption that stays the same across a cut should not re-animate; one that changes should land on the cut.
- Each scene carries one idea. If a scene needs two captions, the second replaces the first when its phrase begins.

## Hands and phones
- Showing a phone (the script says what is on its screen): one hand, raised beside the shoulder, screen lit toward the camera, never in front of the face. Name what the screen shows.
- Only holding a phone (talking, reacting): held low, screen turned toward the person; the camera sees its back. Never a blank black screen facing the camera.
- A phone or app panel shows the whole device with a margin around it; a later panel of the same screen uses `from_scene` and names only the one change.

## Continuity
- When a later scene continues an earlier one (same person, same table, same screen with one change), point `from_scene` at it and describe only what is different.
- An object's state carries across cuts: a card played stays played, a button tapped stays lit.
