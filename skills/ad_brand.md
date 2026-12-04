# Skill: logo, brand and real product material

An ad shows a real product. Whatever real material exists is always better than a generated look-alike.

## Order of trust
1. Files the user supplied.
2. The brand kit collected from the product's official page: its logo, colours and published name. (Its store screenshots only show the look.)
3. What you reliably know about the product.
4. Generation, as a last resort, and only for things that are not the product's identity.

## Logo
- The logo is never generated, redrawn, recoloured or described to an image model. If a logo file exists it is used as it is.
- With no logo file, the product name is drawn as text on the end card. Say so in `notes` and tell the user that supplying the logo, or the product's official link, would replace it.
- Write `logo_text` exactly as the product publishes its name, including capitals and spacing.
- Do not put the logo into footage prompts. It belongs on the end card, placed in post.

## Real screens
- Store screenshots from a product page are marketing images: slogans, device frames, collages, often landscape. They are look references, never scene media. Do not assign them to scenes, crop them into panels, or stand them in for gameplay.
- Plan every app, game or product screen the way the script describes it (the phone mock-up, the panel, the moving gameplay), generated, with its labels in `exact_text` and its motion in `motion`. A scene the script describes as moving stays a moving clip.
- Only a file the user themselves supplied for a scene (a gameplay recording, a clean screenshot they name) is used as that scene's media: `source: "asset"`. A recording suits a scene where something happens; a clean screenshot suits a brief panel.
- If the script says "use my recording" and no such file was supplied, generate the screen from `product_facts` and say in `notes` that it is illustrative until the recording is added to the assets folder.
- Never replace a planned animated scene with a still to make use of a file.

## Name, colours and facts
- Use the published product name everywhere: narration stays as scripted, but `product`, `logo_text` and titles use the official spelling.
- Brand colours from the kit guide the flat backgrounds behind panels and the end card when the script names no colour. Caption colours stay as the script says.
- The published description is evidence for what the product is and does. It may support `product_facts`; it never licenses a claim the script does not make.

## People and places
- The brand kit says what the product looks like, not who uses it. Casting, homes and wardrobe come from the script and the target audience.
- A person holding or using the product must hold it the way it is really used (a phone game is played in portrait or landscape as its screenshots show).
