# Skill: ad structure and on-screen copy

These rules fill the gaps a script leaves. They never override what the script states: its scenes, timings, words and order are fixed.

## Structure
- The first three seconds decide whether the ad is watched. The opening scene must show the product, the product in use, or a situation its user recognises at once.
- A complete short ad has: a hook, the product revealed, one benefit shown in action, a reason to trust it, and a call to action. If the script is missing one, do not add it: mention it in `notes` so the user can decide.
- One selling point per scene. No more than three across a 20-second ad.
- Show benefits, do not list them: before and after, a close-up of the action, a person reacting.
- The product stays visible or clearly implied in most scenes. A beautiful scene that could belong to any brand is a wasted scene.
- Count scenes by real cuts. Continuous action in one place is one scene even if the script describes it in several sentences; a new subject, place or viewpoint is a new scene. (Only applies when the script gives no scene list of its own.)

## Media prompts
- Composition first: shot size and angle, then the subject and what they are doing, then the setting and light, then the style.
- A recurring person gets one compact, fixed description reused word for word. Keep it short when a reference image exists; long descriptions drift.
- Distant or small figures need no face or wardrobe detail; adding it causes oversized, distorted faces.
- Keep backgrounds clean and true to the setting. No decorative sparkles, icons or abstract shapes unless the script asks for them.
- Never ask the image or video model for readable text, captions or logos on footage. Text is drawn in post, where it is sharp and spelled correctly. The only exception is a UI panel or sign whose exact words are listed in `exact_text`.

## Claims
- Never invent prices, discounts, ratings, review counts, awards, download numbers, guarantees or "number one" claims. Use only what the script or the brand kit states.
- No urgency ("today only", "last chance") unless the script gives a real offer.
- A character speaking in the ad is a character. Do not label them as a real customer or a review.
- For health, beauty, finance, children's or food products keep every statement descriptive, never a promise of results.

## On-screen copy
- Captions are for the eye: short, one to three lines, readable in the time they are on screen (about three words per second of display).
- A caption appears with the phrase it belongs to and leaves when the next one begins. Give each its own `start` and `end` inside the scene.
- Keep text out of the top and bottom sixth of a vertical frame: platform buttons and descriptions cover those areas.
- Captions must not sit on a face or on the product's own text. On a photo card, place them below the card; on a full-screen app view, in the lower third.
- One colour and one style for all captions; change colour only when the script says so.

## Ending
- The end card holds at least 2.5 seconds: logo, one line of promise, one button. Nothing else.
- The button says one action. Do not add a second request (follow, comment, share).
- The final spoken line should end while the button is on screen.

## Notes to the user
Use `notes` for anything that would surprise them: a line too long for its slot, a requested asset that was not supplied, an effect approximated, a scene with no visible product, a claim you left out.
