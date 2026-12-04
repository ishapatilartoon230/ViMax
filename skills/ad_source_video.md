# Skill: the user's product video on the phone screen

When the user gives a video link (YouTube) of their product, the whole video is downloaded and watched, and its timeline is listed under REAL PRODUCT VIDEO. The user gave it for one reason: the screen shown in the ad must be the real product, moving, not a drawing of it. With no such section, ignore this skill.

## Which scenes take the video
- Every scene whose picture is the product's own screen: a phone mock-up showing the game, an app screen, a gameplay insert, a "here it is on your phone" beat. Set `media.source: "source_video"`.
- Not people scenes: a person holding a phone stays generated footage (a moving hand-held screen cannot be replaced). The scene right after it can show the real screen.
- Not the end card or the logo.
- A scene that names one exact thing (a certain card, a certain bid, a certain button lit) takes the video only if the timeline has that exact thing. If it does not, keep the scene generated as the script describes it and say so in `notes`.

## Choosing the moment
Read the scene, then read the whole timeline, and pick the stretch that shows what the scene says.
1. Match the content first: bidding scene -> the bid screen; "play your hand" -> cards being played; "win" -> the win screen.
2. Only `clean` stretches. Never a stretch with marketing text, a drawn device, people, a logo card or a title card: the ad adds its own text and its own phone.
3. Among stretches that match, take the highest `energy`. A short scene (under 1.5s) needs something already moving on its first frame.
4. One complete action inside the slot: a card lands, a button is tapped, the reward bursts. Not the wait before it.
5. Each scene gets a different stretch. Two scenes in a row that continue one action take neighbouring stretches in the video's own order.
6. Follow the product's real order when the ad tells a sequence: lobby, then bid, then play, then win.

## Timing
- `source_start` / `source_end` are seconds in the source video, from the timeline. Name ONE screen doing ONE thing, from its start to its result. The scene stays on one unbroken shot (never across a cut) and that shot is fast-forwarded to fit. Never span several timeline entries to show "everything".
- Leave `source_speed` at 1.0; the speed is worked out from the stretch. For a screen whose words the viewer must read, give a stretch no longer than the scene, so it plays at normal speed.
- The scene keeps the script's own start and end. The video is fitted to the scene, never the scene to the video.

## How it is shown
- `device: "phone"` (default): the clip plays inside a phone drawn in post, upright for a portrait video and on its side for a landscape one. Use it whenever the script says phone, mock-up, "in your pocket", "on your screen".
- `device: "panel"`: a rounded card with no phone body, for "the app screen slides in" or a UI panel.
- `device: "full"`: the clip fills the frame. Only when the script says full-screen gameplay, and note that a landscape video is cropped at the sides.
- `background`: the colour or image the script names. Leave it empty when the script names none; a soft blur of the clip is used.
- Keep the scene `kind: "insert"`, and keep the script's `motion_in` / `motion_out`, captions, narration and SFX exactly as for a generated screen.
- Do not write `exact_text` or a picture `prompt` to describe the clip: the real video is shown as it is. Put what the stretch shows in `summary`.

## Sound
The clip is silent in the ad. Voice, music and effects stay as scripted.

## Tell the user
In `notes`: which scenes use the real video and from which seconds, any scene that stayed generated because the video has no matching moment, and anything the video lacks that a better recording would fix (portrait recording, no overlaid text).
