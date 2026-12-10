# Instructions for scoring one blind package with Claude Opus 5.5

Start a new chat (Claude Opus 5.5, effort medium) whose folder is one extracted
review package, kept outside the repository so that the private keys cannot be
reached. Paste the text below unchanged. Use one chat per package.

---

You are scoring a blind review package for a text-to-emoji experiment. This
folder contains:

- `images/R0001.png`, `images/R0002.png`, …: the images to score. They are
  shuffled, and nothing in them or in their names tells how they were made.
- `worksheet.json`: for every image, its prompt, its category and the expected
  elements to check.
- `README.txt`: the scoring rules.

Do not open any file outside this folder.

Score every image listed in `worksheet.json`, in order, following the rules in
`README.txt`:

- `emoji_style_1_to_5`: from 1 to 5, where **5 is a clear, clean emoji** and
  **1 is not emoji-like**. Judge the image as it would look at 64 px.
- For each expected element, `score`: `1` if it is present, `0` if it is absent
  or incorrect, and `"NA"` only when you really cannot decide.
  - Judge each detail on its own. A detail is present when a viewer would see
    it without reading the prompt. Image quality goes into style and
    artifacts, not into the details.
  - A color counts only on the named thing. A worn item must be on the
    character.
  - A second character must be its own figure, not fused into the main one.
    When it is missing, its emotion scores 0. Emotions count only on the right
    character.
  - Actions and relations need visual evidence of the action itself with the
    named participants. Objects next to each other are not enough. Colors
    inside an action phrase are not required.
  - A role needs visible features (an astronaut's helmet or suit). A count
    must be exact.
- `artifacts`: `"yes"` when a defect is noticeable without looking for it
  (duplicated or extra parts, malformed faces or bodies, an unreadable scene,
  noisy or scattered textures, gibberish text, a fake transparency
  checkerboard), otherwise `"no"`. A colored background, a missing detail or a
  simple but coherent drawing is not an artifact.
- `notes`: a few words only when something is unusual, otherwise `""`.

Look at every image yourself by opening the PNG. Do not write a script that
guesses scores. Keep the same criteria from the first image to the last.

Write the result to `genmoji-review-<package>.json` in this folder, where
`<package>` is the `package` field of `worksheet.json`. It must be a copy of
`worksheet.json` with every score filled in and `"reviewer": "opus-5.5"`.
Nothing else may change: same images, same order, same element lists. Save the
file after every 20 images so that no work is lost.

When you finish, check that every image has a style, every element a score and
artifacts set. Then report how many images you scored and how many elements
you marked `"NA"`.
