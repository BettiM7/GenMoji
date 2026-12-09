Extract the ZIP and open review.html in a browser. It works offline.

For each image:
- Rate emoji style from 1 to 5 using the 64 px preview.
- Score each requested detail as present, absent or incorrect, or unclear.
  For actions and relations, require visual evidence of the action itself:
  a cup next to a penguin does not show drinking.
- Mark visible artifacts (duplicated parts, malformed faces, unreadable scene).

Scoring rules:
- Judge each detail on its own. A detail is present when you would see it
  without reading the prompt; image quality goes into style and artifacts.
- Use U only when you really cannot decide. No visual evidence means absent.
- Colors: the named thing must have the color. When the color lands elsewhere
  (a yellow robot with a gray hat), "yellow hat" is absent.
- Items: the item must be there with the stated color, and a worn item must
  be on the character.
- Second character or object: it must be its own thing, not fused into the
  main one. When it is missing, its emotion is absent too.
- Emotions count only on the right character: swapped emotions fail both.
- Actions and relations need visual evidence of the action with the named
  participants; being next to each other is not enough. Colors inside an
  action (red flower, blue planet) are not required.
- Role (astronaut): a helmet or a space suit. Count (three stars): exactly three.
- Artifacts: visible when you would notice the defect without looking for it:
  duplicated or extra parts, malformed faces or bodies, an unreadable scene,
  noisy or scattered textures, gibberish text, a fake transparency
  checkerboard. A colored background, a missing detail or a simple but
  coherent drawing is not an artifact.

Keyboard, where 1 always means the criterion is met and 2 that it is not:
- style: 1 = clear, clean emoji ... 5 = not emoji-like;
- each detail: 1 = present, 2 = absent or incorrect, U = unclear;
- artifacts: 1 = none, 2 = visible; this opens the next image.
Arrow keys move between fields and images; Backspace clears a field. The
exported file stores style on the protocol scale (5 = clean emoji).

Progress is saved in this browser automatically. Export the review regularly
as a backup, and return the exported JSON when you finish. The key that maps
images to conditions is held separately.
