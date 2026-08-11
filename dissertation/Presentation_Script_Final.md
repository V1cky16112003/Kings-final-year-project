# Final Year Project: Video Presentation Script

**Vignesh Ram Sivakumar (K25033735) · Supervisor: Helen Yannakoudakis**
**Dissertation:** Multimodal Emotion Recognition on SEED-VII
**Target length:** 8 minutes · 16 slides · `FYP_Presentation.pptx`

Delivery notes. 1,326 spoken words, which is 8:43 at a normal conversational
152 words a minute. Timings in brackets are cumulative. Slide 14 is
the live demo, so part of that slot is the terminal running rather than you talking. Know the
beats and talk; don't read this off the screen.

---

## Slide 1: Title  *(0:00 to 0:16)*

Hi, I'm Vignesh Ram Sivakumar, and this is my MSc project, supervised by Helen
Yannakoudakis. It started out as a straightforward replication of a published
benchmark, and it turned into an investigation into why that benchmark number cannot
be reproduced at all.

## Slide 2: Outline  *(0:16 to 0:29)*

Quickly, where I'm going. The problem and what I set out to do, then the bulk of the
talk on results. Then a short demo, then what it all adds up to.

## Slide 3: Motivation  *(0:29 to 1:01)*

An emotion recognition system is only as good as the signal it reads. Self-report is
easy to bias, and facial expression only shows what somebody chooses to show.
Physiological signals are hard to control on purpose, which is what makes them
interesting. EEG picks up cortical activity tied to affective state, eye tracking
picks up pupil and gaze responses tied to arousal. Two different mechanisms, so fusing
them should beat either alone. All of that rests on the accuracy figures being real.

## Slide 4: The problem  *(1:01 to 1:41)*

Machine learning has a reproducibility problem, and a leading cause is data leakage.
Test information reaches training, the score inflates, and the code looks normal while
it happens.

Physiological data is unusually exposed. EEG is autocorrelated, and preprocessing
smooths it further, so two windows from the same segment end up nearly identical. A
split that ignores that puts near-duplicates on both sides, and the model scores well
by memorising.

My starting point was MAET on SEED-VII, which reports 71.28 percent. I copied the
architecture line for line from the official release, and could not get near it under
any careful protocol.

## Slide 5: Research question and hypothesis  *(1:41 to 2:16)*

So rather than write that up as a failed replication, I turned it into a question. Is
that accuracy reproducible under a leak-free protocol, and if not, how much leakage
accounts for the difference?

My hypothesis was that the gap is protocol-driven, not architecture-driven. Two
predictions follow: under an honest split better modelling shouldn't close the gap,
and a measured dose of within-clip leakage should reproduce the published number.

So, four objectives. Replicate faithfully, establish an honest baseline, quantify the
leakage, and test whether modern architectures recover the loss.

## Slide 6: Data and model  *(2:16 to 2:45)*

The setup. SEED-VII: twenty subjects, eighty video clips, seven emotions. EEG arrives
as differential entropy over 62 channels and five bands, so 310 dimensions per
four-second window, smoothed by a linear dynamical system. Eye tracking adds 33
features.

MAET embeds each modality into several views, runs two adaptive blocks and one mixture
block, then fuses the class tokens. I never modified it, so any effect I measure has
to come from the protocol.

## Slide 7: The honest baselines  *(2:45 to 3:22)*

My first run scored 39.3 percent, broken three ways at once: wrong cross-validation
scheme, z-scoring fitted before the split, early stopping on the test fold. All three
fixed.

Under the corrected protocol I get two legitimate numbers: 53.40 percent
paper-faithful, 48.20 fully isolated. The gap between them matters, because what
counts as honest depends on how strictly you define leak-free.

Two checks say this isn't a broken implementation. An oracle over the whole
hyperparameter grid only reaches 58.21, and on the paper's own matched condition they
report 52.86 against my 53.41. The gap lives elsewhere.

## Slide 8: The five-phase diagnosis  *(3:22 to 3:55)*

So I went looking for it, in five phases. Architecture moves accuracy by half a point.
The feature pipeline audits clean. The paper's own hyperparameter grid gives no
reliable gain.

That leaves the split, and phase four is where it broke open. Split the folds at window
level instead of clip level and accuracy goes to exactly 100 percent, every subject,
every fold. That isn't a good result. It's perfect memorisation, and it proves the
smoothed windows inside a clip are near-duplicate vectors.

## Slide 9: The leakage cliff  *(3:55 to 4:57)*

This is the core of the dissertation. Rather than test the two extremes, I swept the
leakage continuously: group windows into blocks of size b, then split on blocks. Large
b is honest, small b approaches window level.

The curve isn't a smooth ramp. It's a cliff. Between block size 44 and 64, accuracy
falls by 23 points.

And right on the edge of it, at b around 44, I get 71.45 percent. The paper reports
71.28. A match to within 0.17 of a point, which is about 176 seconds of leaked context
either side of each split.

The fragility is the point. If 71 percent were a real property of the model, you'd
reach it across a band of reasonable protocols. Instead it appears at one narrow,
undocumented setting and collapses in both directions. That's how an artefact behaves.
I'm not alleging anything about the original authors; an inadvertent split choice is
the likeliest explanation.

## Slide 10: Statistical validation  *(4:57 to 5:31)*

I tested this rather than eyeballing a curve. Paired Wilcoxon across the twenty
subjects, Bonferroni corrected: W of zero, p below two times ten to the minus six,
Cohen's d of 3.72. W of zero means all twenty subjects scored higher under the leaky
split.

Then this figure, my strongest single piece of evidence. Six models, one sweep
harness, and the inflation band spans just 2.53 points across models sharing almost
nothing architecturally. If the split drives the inflation, it shouldn't care which
model you use. It doesn't.

## Slide 11: Three convergent nulls  *(5:31 to 6:02)*

The other half of the hypothesis said better modelling shouldn't help. I tested three
approaches independent in mechanism: self-supervised pretraining, which adds unlabelled
data; DAMS-GCT, which adds spatial structure; and an intensity-aware MAET, which adds
label granularity.

All three come back null, between 42 and 48 percent, none reaching 53.40. One method
falling short could be my implementation. Three unrelated methods plateauing in the same
region is convergent evidence, and a positive finding rather than three failures.

## Slide 12: Per-class behaviour  *(6:02 to 6:22)*

Briefly, the honest model behaves sensibly. Macro F1 of 0.53, so nothing has collapsed
onto a majority class. Fear and surprise are strongest, which fits, since they're
high-arousal. Disgust is weakest. That ordering matches the EEG emotion literature, so
the honest number is a real measurement, not a degraded one.

## Slide 13: External validation  *(6:22 to 7:10)*

One dataset can't tell you whether you've found a property of the protocol or of
SEED-VII. So I repeated the sweep on MultiPhysio-HRC: different lab, 44 participants,
dry twelve-channel EEG, an industrial task instead of film clips, no smoothing.

The inflation reproduces, 13.81 points, so the mechanism travels. The shape doesn't.
No cliff, just a smooth ramp, which suggests smoothing amplifies leakage rather than
creating it.

The third finding worries me most. The honest result sits at the majority-class floor
and isn't significant, so the model has no signal at all. Split at window level and the
same model returns 77.69 percent, which anybody would read as a solid result. Leakage
there isn't exaggerating a real effect. It's manufacturing one from nothing.

## Slide 14: Demonstration  *(7:10 to 7:58)*

*[Switch to a terminal already sitting in the project root, with the command typed
but not run. Hit enter. It finishes in under four seconds, so let the output sit on
screen while you talk over it.]*

My argument is that a benchmark nobody can reproduce is worth little, so that standard
has to apply to my own work first. One command, CPU only, no dataset needed.

It builds both architectures, so anyone can check their install before spending A100
time. Then it loads a saved checkpoint with the exact z-score statistics it was trained
under and scores 838 held-out windows from clips it never saw. The accuracy it computes
live matches the accuracy recorded when that checkpoint was exported.

Then the cohort manifests: 53.42 percent honest against 71.74 at block size 44, all
twenty subjects higher under the leaky split. That single fold is one weak subject,
which is why the cohort figure is the one to read.

## Slide 15: Contributions  *(7:58 to 8:18)*

Five contributions. A reproducibility critique tracing the eighteen-point gap to
within-clip leakage and reproducing the published figure to 0.17 points. An honest
leak-free baseline. A robustness study where three independent methods all return
convergent nulls. Cross-dataset validation from a different laboratory. And a
reproducibility package making all of it checkable.

## Slide 16: Conclusion  *(8:18 to 8:43)*

To close. I set out to replicate 71.28 percent, couldn't, so I worked out why. The
honest ceiling here is 53 to 58 percent, and the published figure balances on a knife
edge.

The lesson is that the protocol mattered more than the model. Protocol choices moved my
results by tens of points; architecture moved them by fractions of one. Thank you for
watching.

---

## Timing summary

| Section | Slides | Time |
|---|---|---|
| Scope: problem, motivation, aims, objectives | 1 to 6 | 2:45 |
| Results and contributions | 7 to 13 | 4:24 |
| Demonstration | 14 | 0:48 |
| Contributions summary and conclusion | 15 to 16 | 0:45 |
| **Total** | **16** | **~8:43** |

Slides 7 to 15 plus the demo take about two thirds of the speaking time, close to the
brief's guidance of roughly 70 percent on the main body, and the whole thing leaves
comfortable headroom against the ten-minute cap.

## If you overrun

At 8:43 you have over a minute of headroom against the ten-minute cap, so this is
insurance rather than a plan. Cut slide 12 first, it's the least load-bearing part of
the argument and buys twenty seconds. Then trim the two sanity checks at the end of
slide 7 to one sentence. Do not cut beat 3 of the demo; the cohort numbers are what
stop the 36 percent on screen being misread.

## Likely examiner questions

- Why is 53.40 the headline and not 48.20? Different strictness of preprocessing, and
  53.40 is the paper-faithful one the leakage curve is measured against.
- Could the paper have used a different split you haven't tried? Possibly, but any
  such split would have to land in the same narrow band around b equals 44, which is
  the point about fragility.
- Why is a null a contribution? Because three independent mechanisms converging on
  the same ceiling is evidence about the features, not three failures.
- Does the cliff generalise? The inflation does, on MultiPhysio-HRC. The cliff shape
  doesn't, which is why I attribute it to LDS smoothing specifically.
- Why only subject-dependent? That's the paper's protocol, so it's the like-for-like
  comparison. Honest leave-one-subject-out is the first item of future work.
