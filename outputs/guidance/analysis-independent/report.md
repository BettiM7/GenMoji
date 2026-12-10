# Does splitting the prompt make the emojis more faithful?

**Short answer: no.** With every model and every split we tried, the images showed fewer of the things the prompt asked for than with normal guidance. The loss is small for Stable Diffusion (3 to 9 points out of 100) and large for FLUX and Sana (14 to 29 points).

## Introduction

**CFG** (classifier-free guidance) is the normal way to make an image model follow a prompt. While the image is being made, the model is pushed toward the prompt at every step.

**s is how strong that push is.** s = 3 is a gentle push, s = 10 a strong one. The usual value is 7.5 for Stable Diffusion, 4 for FLUX and 4.5 for Sana. We used these values whenever we were not testing s itself.

![What s does](figures/example_scale.png)

**Split prompt** is the method we tested. The model gets two shorter prompts instead of the full one:

- **A** says how the character looks or feels: *An angry cactus*.
- **B** says what it does, holds or wears: *A cactus wearing sunglasses*.

**w is how the push is shared between A and B.** The total push stays the same.

| | Push toward A | Push toward B |
|---|---|---|
| **w0.3** | 30% | 70% |
| **w0.5** | 50% | 50% |
| **w0.7** | 70% | 30% |

![What w does](figures/example_split.png)

We picked these two examples because they show the typical result clearly: the part that gets the small share is the part that goes missing. The penguins were rated by Alessio, the cactus and the cloud by opus-5.5.

**LoRA** is a small add-on, trained by our team, that teaches Stable Diffusion to draw emojis.

**How an image is scored:**

- **Elements present** is the main score. "An angry cactus wearing sunglasses" asks for 3 things: a cactus, an angry face and sunglasses. If 2 of them are in the image, it scores 67%.
- **Style** goes from 1 (not an emoji) to 5 (a clean emoji).
- **Defects** means visible mistakes, such as extra limbs or broken faces.

In the charts, a thin line shows the **margin of uncertainty**: with other prompts of the same kind, the average would most likely fall somewhere on that line.

## The data

There are 30 prompts in three groups: *simple* ("A sleepy penguin"), *attributes* ("A sleepy penguin wearing a red scarf") and *relationships* ("A sad robot giving a red flower to a happy cat"). Each prompt was drawn 3 times, from 3 different random starts (called seeds). The split prompt was tested only on the 20 longer ones.

| Package | What is in it | Rated by | Images | Missing votes | Unclear votes |
|---|---|---|---|---|---|
| cfg-sweep-simple | Stable Diffusion, changing s, simple prompts | Alessio | 240 | 0 | 0 |
| cfg-sweep-attributes | Stable Diffusion, changing s, attributes prompts | opus-5.5 | 240 | 0 | 0 |
| cfg-sweep-relationships | Stable Diffusion, changing s, relationships prompts | opus-5.5 | 240 | 0 | 0 |
| guidance-core-attributes | Stable Diffusion, changing w, attributes prompts | Alessio | 240 | 0 | 3 |
| guidance-core-relationships | Stable Diffusion, changing w, relationships prompts | opus-5.5 | 240 | 0 | 0 |
| guidance-model-b | FLUX, changing w, attributes and relationships | opus-5.5 | 240 | 0 | 0 |
| guidance-model-c | Sana, changing w, attributes and relationships | opus-5.5 | 240 | 0 | 0 |

**Why 240 images each?** Every package compares 4 settings: either 4 values of s, or normal CFG plus 3 values of w.

- Stable Diffusion: 10 prompts × 3 seeds × 4 settings × 2 models (base and LoRA) = 240
- FLUX and Sana: 20 prompts × 3 seeds × 4 settings = 240


## 1. Does a stronger push help? (changing s)

![Changing s](figures/cfg_scale.png)

*Rated by Alessio (simple prompts) and opus-5.5 (the other two groups).*

- **At first, yes.** For base Stable Diffusion, going from s = 3 to s = 5 raises the elements present from 29% to 37%. After that it hardly moves (39% at s = 10).
- **Images keep getting cleaner.** A stronger push gives a better style and fewer defects. With the LoRA this stops at s = 7.5.
- **The LoRA changes the look, not the content.** Images look much more like emojis, but they show about as many of the requested things as before.

## 2. Does splitting the prompt help? (changing w)

![Split prompt against CFG](figures/split_vs_cfg.png)

*Stable Diffusion: rated by Alessio (attributes) and opus-5.5 (relationships). FLUX and Sana: rated by opus-5.5.*

Gray is normal CFG, purple is the split prompt. In all four models, every purple bar is lower than the gray one.

- **FLUX and Sana lose a lot.** With every split, at least 16 of the 20 prompts got worse and at most 1 got better.
- **Base Stable Diffusion loses a little.** 11 to 14 prompts got worse, 2 or 3 got better.
- **Stable Diffusion with the LoRA is too close to call.** The drop is small enough to be chance.

In Sana the images also look worse: style drops from 4.5 to about 4, and images with defects go from 12% to 33–40%. In the other models, style and defects do not clearly change.

## 3. What gets lost, and why?

![By type of element](figures/by_element_type.png)

*Same raters as in section 2.*

Each half tells only part of the story. The main character is in both A and B, so it holds up. The emotion is only in A and the action is only in B, so each of them gets only part of the push. The half with the small share loses out:

- **With w0.3, most emotions disappear.** In FLUX they drop from 83% with normal CFG to 19%.
- **With w0.7, most actions disappear.** In FLUX they drop from 73% to 9%. Accessories and colors go the same way.

With normal CFG the whole prompt gets the whole push, so nothing is left behind. Stable Diffusion rarely draws emotions or actions in the first place, so it has less to lose.

This is our explanation after seeing the results, not something we tested separately. The "sum" images, which give the full push to both halves, would be a good test. They already exist for Stable Diffusion but have not been rated.

## 4. How good are the four models to begin with?

![Four models with CFG](figures/four_models.png)

*All rated by opus-5.5. Stable Diffusion uses s = 7.5.*

FLUX and Sana show about 85–88% of what the prompt asks for, Stable Diffusion only 34–41%. The LoRA gives Stable Diffusion a much better style (2.1 to 3.5), but it does not help it follow the prompt. The Stable Diffusion numbers differ a little from section 2 because there Alessio rated half of the images.

## 5. How long does it take?

| Model | Normal CFG | w0.3 | w0.5 | w0.7 | Split prompt takes |
|---|---|---|---|---|---|
| Stable Diffusion base | 8.9 s | 13.0 s | 13.0 s | 12.9 s | 1.46 times as long |
| Stable Diffusion + LoRA | 9.3 s | 13.4 s | 13.4 s | 13.6 s | 1.46 times as long |
| FLUX, Mac 1 | 92.7 s | 145.5 s | 145.4 s | 145.5 s | 1.57 times as long |
| FLUX, Mac 2 | 91.9 s | 141.2 s | 137.1 s | 137.7 s | 1.52 times as long |
| Sana, Mac 1 | 3.7 s | 5.5 s | 5.5 s | 5.5 s | 1.50 times as long |
| Sana, Mac 2 | 4.0 s | 5.9 s | 5.9 s | 5.9 s | 1.46 times as long |

*Typical (median) time for one image. FLUX and Sana were split between two Macs.*

The split prompt takes about one and a half times as long, because the model makes three predictions per step instead of two.

## 6. What we expected, and what we found

- **Hypothesis 1: a stronger push helps base Stable Diffusion, and the LoRA changes the style much more than s does. Yes.** Going from s = 3 to s = 10 adds 0.8 points of style; the LoRA adds 1.5 to 1.8. We had already noticed this by eye, so it is a confirmation, not a discovery.
- **Hypothesis 2: at least one split beats normal CFG. No.** None of them did.
- **Hypothesis 3: the split helps emotions and second characters most. No.** There was no improvement to share out.

**Future work**

- **Hypothesis 4: giving the full push to both A and B (the "sum" version) works better than sharing it, perhaps with a worse style or more defects. Not tested yet.** Those images exist for Stable Diffusion but have not been rated. After what we saw in section 3, this is the most interesting question left.

## 7. Keep in mind

- **There are few prompts.** With 20 prompts, a small effect can go unnoticed.
- **There are two raters, and one is an AI.** On the same 60 images they gave the same vote for 89% of the elements, but agreed about defects only 65% of the time. opus-5.5 also saw emotions about twice as often as Alessio (17% against 8%). Both sides of every comparison between CFG and split prompt were scored by the same rater, so this does not favor either one.
- **We tested one way of splitting, at one strength.** Other ways of dividing the prompt, or a stronger push, could behave differently.

## 8. Training Sana to draw emojis

In a separate experiment, we trained a small LoRA for **Sana 1.6B** on **192 OpenMoji images** for **200 updates** on an Apple M4 Pro. We compared 20 pairs of images before and after adaptation using the same prompts, seeds and standard guidance. Some shapes became simpler and outlines bolder, while the effect on complex prompts varied. The adapted octopus gained a third clear star, but the astronaut lost the planet it was holding. The adapted model averaged **8.1 seconds per image** after startup in a separate 90-image benchmark. [Sana experiment results](https://github.com/BettiM7/GenMoji/blob/b541f46/sana-emoji/experiment_results/README.md)
