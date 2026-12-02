# Storyboard design rules

## Prop facing and rotation
- Every prop with distinct sides (phone, tablet, book, laptop, card, mirror) has a facing: state which side faces the camera at each shot's start; a shot's end-facing is the next shot's start-facing.
- Face content is seen only via a presenting gesture or a **POV insert** (the face fills the frame); never angle a prop toward the camera during private use.
- **Rotation is never planned** — even when a script demands a device turn, flag it to the user as a feasibility note; prefer a cut or POV insert (a mid-shot turn is the hardest thing a video model does). A held device keeps its orientation every shot.

## No baked-in text, ever
- Generated frames and clips contain **no text** — no captions, headlines, CTA buttons, logos, watermarks — even when the script asks; text is a post-production overlay, kept out of `visual_desc` and frame descriptions entirely.
- A device/app/game screen shot fills `screen_guidance`: minimal generic content, no readable UI text — the real screen is inserted in post. Never invent detailed app/game mechanics.

## Preserve the user's shot structure exactly
- Script shots/beats keep their order and dialogue placement; with long takes, consecutive beats MERGE into continuous takes (one camera, no cuts, up to the clip cap) — never add, drop, or reorder beats, never add filler shots.
- **Keep the user's words**: when the script is shootable, build `visual_desc` from their sentences verbatim — add only technical fields, never paraphrase.
- Only scenes/timings given? Derive shots: one action per shot, counts that fit the total.
- **Every dialogue line survives — off-camera speakers included.** A heard-but-never-seen character keeps their lines in that shot's `audio_desc` verbatim. **Dialogue stays double-quoted in `audio_desc`** — the timing gates parse quoted lines only; unquoted dialogue is invisible to them. Tag each line's script-derived emotion — `[Speaker] Name (Emotion): "line"` — and state the matching expression in `visual_desc`.

## Timing fits dialogue + emotion; words never shrink
- Start from the script's durations; grow a shot only as much as its dialogue needs: energetic speech ~3.5 words/s (~3.0 Indic), ~10% more for emphasis, 0.2s between lines, 0.1s granularity. Never pad every shot — the ad's stated total is the user experience.
- Never drop, shorten, merge, or split a line to fit a duration — the pipeline also extends shots mechanically (single-clip cap still applies).
- Keep the shot count within the total cap; merge beats when it wants more.

## Design from the fact sheet
- Restate internally before listing shots: characters, wardrobe, setting, light, props (orientation, screen content), budgets — every shot consistent with all, one action per shot.

## Every visual_desc must be drawable
- Self-contained: shot size, angle, subject position in frame, facing direction, expression, and the state of every visible prop.
- **Devices**: state the orientation (portrait/landscape) and the grip — the character's face stays toward the camera; the phone is held low with its screen tilted toward her, she looks down at it. Screen content is shown via a POV insert shot (the screen fills the frame), never by turning the screen toward the camera.
- POV screen inserts: say what fills the frame (the screen), the orientation, and that fingers/bezels do not cover the content.
- Prop state is progressive: what earlier shots tapped/played stays that way later.

## Continuity across shots
- Characters keep wardrobe and screen position unless shown changing; adjacent shots hand over world state (objects moved, screens changed, cards played).
- Eyelines match what characters look at; off-camera speakers are never visualized.
- Every shot renders chained from the previous clip's real last frame (camera changes too) — a new angle is a described re-frame, not a new scene. Compose for the target aspect ratio (portrait frames compose vertically).
