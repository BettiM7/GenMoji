# Flow-matching emoji experiments

The project produced three locally trained OpenMoji adapters: Sana 0.6B, Sana 1.6B, and FLUX.2 Klein Base 4B. All three have generated 512×512 test images. **Independent review is pending**, so the figures illustrate tradeoffs and the project has no independently scored winner yet.

## Training and development findings

| Question | Result |
| --- | --- |
| Can we fine-tune locally? | The [corrected MPS smoke test](../TRAINING_FEASIBILITY.md) completed one Sana 0.6B update. The [192-image pilot](../pilot/PILOT_EXPERIMENT_REPORT.md) completed 200 updates and verified checkpoint restoration. The later [Sana 1.6B](../pilot/sana_1600m/config.yaml) and [Klein](../pilot/klein/README.md) pilots completed 200 and 32 updates respectively. |
| Did the full OpenMoji run learn the style? | Sana 0.6B completed 4,045 updates. Fixed validation flow-matching loss decreased from **0.36766 to 0.29444**. Visual inspection found bolder outlines and simpler shapes, along with some lost expressions. The loss measures the training objective. Style and prompt adherence are separate review criteria. [Full report](../full_training/FULL_TRAINING_EXPERIMENT_REPORT.md) · [Loss plot](figures/sana_validation_loss.png) |
| Did more candidates help? | For 0.6B at strength 0.35, one review found a clear pass on **13/30** prompts with one image, **18/30** with up to two, and **19/30** with up to three. Only **1/10** relationship prompts passed with three candidates. These are visual checks using the fixed seed order, with no automatic selector. [Review notes](../full_training/benchmark/candidate_batch_review.json) |
| Did descriptive captions fix actions? | Two Sana pilots used the same 32 images for 128 updates each and differed only in caption wording. In a single visual review, all conditions showed **8/12** actions clearly. Pretrained Sana already solved the four easier prompts at both seeds. The balloon handover and toaster reading a map remained unclear. [Training records](../pilot/composition/training_summary.json) · [Evaluation plan](../pilot/composition/eval_plan.json) |

## Benchmark results

| Comparison | Coverage | What we observed |
| --- | --- | --- |
| **Adapted Sana 0.6B vs. 1.6B** | 30 prompts × 3 seeds, **90 matched pairs** | 1.6B made some expressions and actions clearer, such as the frightened mushroom and the dinosaur holding the balloon. Some details disappeared, including headphones at one seed. Near-white corners passed for **84/90** on 0.6B and **81/90** on 1.6B. Warm generation averaged **3.8 s** and **8.1 s** per image, respectively. |
| **Klein before vs. after adaptation** | 20 pretrained images across two seeds. The adapted pilot repeated all 10 relationship prompts at **seed 42**. | Pretrained Klein showed clearer interactions on several prompts. Our adapter strengthened outlines, kept the cyclist holding the balloon, and lost one of the three stars in the octopus scene. Adapted generation averaged **97.3 s** per image. |

The Sana comparison uses the actual project candidates, **0.6B step 1,000 at strength 0.35** and **1.6B step 200 at strength 1.0**. Their training budgets differ. Klein uses a different runtime, precision, and sampler. Matching seed IDs across architectures aligns benchmark cases, while the starting noise may differ. The white-corner test is a background proxy. Read the [machine-readable measurements](metrics.json) alongside the images.

[Sana simple at 64 px](figures/sana_simple_64px.png) · [Sana attributes at 64 px](figures/sana_attributes_64px.png) · [Sana relationships at 64 px](figures/sana_relationships_64px.png) · [Labeled Klein comparison](figures/klein_relationship_comparison_seed42.png)

## Blind review

| Local ZIP | Use |
| --- | --- |
| `relationships-with-klein-adapted-42-blind.zip` | Start here. **30 images**, ten relationship prompts at seed 42 from each of the three adapted models. |
| `sana-full-blind.zip` | **180 images** for the full three-seed comparison of the two Sana adapters. |
| `relationships-with-klein-pretrained-blind.zip` | **60 images** to inspect pretrained Klein alongside both adapted Sana checkpoints at seeds 42 and 123. This is a diagnostic comparison. |

Local ZIPs and private keys are under `sana-emoji/pilot/runs/klein_base_4b_comparison/review_packages/`. Share only the ZIP. The reviewer extracts it, opens `review.html` offline, scores style at 64 px and each requested detail separately, then returns the exported JSON. A cup near a penguin is insufficient evidence of drinking.

With the matching local images available, rebuild the packages from the repository root:

```bash
sana-emoji/.venv/bin/python sana-emoji/pilot/klein/pack_review.py --mode relationships --klein adapted --seeds 42
sana-emoji/.venv/bin/python sana-emoji/pilot/klein/pack_review.py --mode sana-full
```

After review, run [the scoring script](../full_training/benchmark/score_review.py) with the exported JSON and its matching private key:

```bash
python3 sana-emoji/full_training/benchmark/score_review.py \
  /path/to/genmoji-review.json \
  sana-emoji/pilot/runs/klein_base_4b_comparison/review_packages/relationships-with-klein-adapted-42-private-key.json
```
