# Marketing Output: Sinhala Voice Prototype
Generated: 2026-03-22

## Core Truth
You don't need a PhD or a data center to build something for your own people. You just need to care enough to start.

---

## Medium Article

**Title:** Sinhala speech recognition on a Quadro P620

I don't have an ML background. I have a personal laptop with a Quadro P620 — that's 4GB of VRAM, the kind of card nobody brags about — and Claude acting as my research partner. A few days ago I started wondering if I could get Sinhala speech recognition running on hardware that a normal person in Sri Lanka might actually own.

At DS we had this line — "country before self." Honestly it's one of those things you repeat as a kid without thinking about it, and then twenty years later you find yourself building something at midnight because of it. Most Lankans aren't sitting on gaming GPUs or cloud budgets. If voice AI only works on expensive machines, it doesn't work for us. Full stop.

I found OpenSLR 52, a Google-funded Sinhala speech corpus — free, no auth required. Started with Whisper-small as a baseline.

The baseline was brutal. 256% word error rate. The model just looped: `න්න්න්`, `කින් කින් කින්`, over and over. Whisper has basically no idea Sinhala exists.

I LoRA fine-tuned it on 200 samples. WER dropped to 153%. Still garbage — different garbage, but garbage. Scaled up to 2,000 samples, trained overnight. Nine hours on the P620, which I didn't expect it to survive, but it did. Peak memory: 1 gig out of 4.

74.3% WER. And for the first time, actual Sinhala words came out. Not good. But recognizable. The model wrote "ඔවෙ සන්නිවේ දන කුළුණු වලින්" when the answer was "ඔය සන්නිවේදන කුළුණු වලින්". I stared at that output for a while.

Then I had this moment reading about how babies learn language. It's stupid-obvious once you say it: babies don't learn from scratch. Their brains come pre-wired by millions of years of evolution. Pattern recognition is baked in before they hear a single word.

I'd been training from scratch the whole time.

Went hunting for pre-trained Sinhala models. Facebook's MMS-1b claims 1,162 languages — Sinhala isn't one of them. Tested it myself. Tried a Tamil adapter on Sinhala audio as a cross-lingual experiment. Phonetically it kind of worked, but the output was Tamil script. Wrong language, right sounds. I still don't fully know what to make of that one.

Then I found a community Whisper-Sinhala model. Same architecture I'd been using. Same whisper-small, 244M params, same memory on my P620.

13.6% WER.

My from-scratch LoRA got 74%. This community model — same card, same architecture — got 13.6%. The difference was more training data (Common Voice, ~11K samples vs my 2K) and full fine-tuning instead of LoRA.

So I tried to push it further. First attempt: use an LLM to post-correct the transcriptions. Detect non-words, fix them. Sounds reasonable.

It made things worse. 13.6% went to 20%. The LLM kept "correcting" perfectly valid Sinhala words — rare forms, archaic vocabulary, stuff that looked wrong to a model that doesn't really know the language. Three versions of this, each more conservative than the last. Each one still broke more than it fixed. The LLM just isn't reliable enough to tell the difference between a rare Sinhala word and an ASR mistake.

But the failed experiment taught me something useful. I dug into what that 13.6% WER actually consists of. Went through the errors sample by sample.

About a third of the "errors" weren't errors at all. Punctuation differences — a period in the reference, none in the hypothesis. Spacing mismatches. Annotation conventions, not ASR failures. Strip those out and the real WER drops to 10.46%. Free improvement. Didn't train anything, didn't change the model. Just measured more honestly.

The remaining errors break down into phonetically confusable syllables (similar-sounding Sinhala characters, vowel length marks), word boundary ambiguity (Sinhala agglutination makes splitting non-trivial), and vocabulary the model hasn't seen enough of.

Then I tried beam search. Instead of taking the model's top prediction at each step, let it consider 5 candidates and pick the best overall sequence. Cost: 2.5x slower inference and an extra 700MB of VRAM (1.6GB total, still well within 4GB). Six samples improved, two degraded, 192 unchanged.

Beam search + text normalization: **9.77% WER.**

We broke 10%. Zero training cost. Just better decoding and honest measurement.

The thing that keeps hitting me is the hardware. Everything I did — every training run, every inference pass, even beam search — fit inside 1.6GB of VRAM on a Quadro P620. A secondhand office PC could run this. That matters, because the whole point was making something that doesn't require hardware most Lankans can't afford.

There's a Phase 3 I haven't started yet. Streaming, maybe voice learning. But the idea I can't stop thinking about came from a dumb analogy.

Hyperparameter tuning is basically a hill-climbing problem. You're wandering around a landscape trying to find the lowest valley, except you can't see the landscape. You just feel the slope under your feet and take a step. That's gradient descent. Learning rate, batch size, LoRA rank — they all control how you walk.

And at some point I thought: if this is a landscape, why are we walking blind? Why don't we just... put a satellite up there?

Like, if the loss landscape is terrain on Google Maps, a satellite could map the whole thing first. Then you use something like A* to find the shortest path to the lowest point. Skip the wandering. You already know where to go.

Turns out this isn't as crazy as it sounds. Loss landscape visualization is a real field — Li et al. (2018) literally project high-dimensional loss surfaces onto 2D/3D plots. That's the satellite view. And Bayesian optimization with surrogate models (like Optuna's Tree Parzen Estimator) basically does the A* part: sample a few points, build a cheap map of the terrain, then pick the next step that's most likely to improve things.

The catch is dimensionality. Whisper-small has 244 million parameters. Mapping that space would take more samples than there are atoms in the universe. No satellite covers that.

But here's what got me excited: LoRA compresses the search into a tiny subspace. My LoRA config has maybe 1.8 million trainable parameters, and the low-rank constraint squeezes the effective space down even further. In that small subspace, you could actually map the terrain. Sample 20 configs, train each for one epoch, build a surrogate model, let the acquisition function pick the next move. Satellite + A* in a space small enough that it might actually work.

I don't know if anyone has studied loss landscape topology specifically in LoRA subspaces. Most landscape papers look at the full parameter space. If this is unexplored, it could explain things like why LoRA sometimes plateaus near optima, or why certain rank/alpha combinations work and others don't.

No idea if I'll get to it. But the thought of a kid in Colombo running a "satellite scan" of a LoRA loss landscape on a secondhand PC, then A*-ing straight to the best model — I don't know. That one keeps me up.

I'm not a researcher. I had Claude, a school motto, and more patience than sense.

---

## LinkedIn

I have no ML background.

A few days ago I got Sinhala speech recognition running on a personal laptop with a Quadro P620 — 4GB of VRAM, about the least impressive GPU you can train on.

Started from a place where Whisper produced zero coherent Sinhala. 256% word error rate, just repetition loops. After a few days of experimenting with LoRA fine-tuning and pre-trained models, I got it to 13.6% WER. Then I looked at what "13.6% errors" actually means — about a third were punctuation and spacing mismatches, not real ASR failures. Beam search + honest measurement brought it to 9.77%. Below 10%, zero training cost.

Everything fit inside 1.6GB of GPU memory on a Quadro P620.

Why? At school we learned "country before self." Most Sri Lankans don't have access to expensive hardware. If voice AI only runs on big machines, it doesn't count.

The thing that surprised me most: a community Whisper-Sinhala model already existed. Same architecture I was using. Most people just don't know about it. And a third of reported "errors" in speech recognition aren't errors — they're just how you count.

I did this with Claude as my research partner. No ML training, just hypotheses and stubbornness.

The next idea I'm chasing: if hyperparameter tuning is a hill-climbing problem, and LoRA compresses the search space to ~1.8M parameters, could you "satellite map" the loss landscape in that small subspace and then A* your way to the best model instead of walking blind? Turns out Bayesian optimization with surrogate models is basically this. The question is whether anyone's studied it specifically in LoRA subspaces.

Research log is public if you want to follow along.

---

## Threads

got Sinhala speech recognition running on a personal laptop. Quadro P620, 4GB VRAM — the kind of card nobody talks about.

no ML background. just Claude + stubbornness + a school motto that wouldn't let go of me

256% word error rate (literal garbage loops) down to 9.77% — broke below 10% with zero training cost, just beam search + measuring honestly

a third of "errors" in speech recognition aren't errors. they're punctuation mismatches. nobody tells you that

most Sri Lankans can't access expensive hardware. everything I ran fit in 1.6GB of VRAM. a secondhand PC could do this

next idea: if LoRA shrinks the search space enough, could you map the loss landscape like a satellite and A* straight to the best model instead of walking blind?

research log is public

---

## X (Twitter)

**Main post:**
Sinhala speech recognition below 10% WER on a Quadro P620 (4GB VRAM, personal laptop). No ML background.

256% WER → 13.6% (pre-trained model) → 9.77% (beam search + honest measurement). Zero training cost for the last jump.

A third of reported "errors" were punctuation mismatches, not real mistakes. Everything fit in 1.6GB of VRAM.

**Thread:**

1/ Whisper-small out of the box on Sinhala: 256% WER. Just repetition loops. The model doesn't know Sinhala exists.

2/ LoRA fine-tuned on 2K samples from OpenSLR 52. Trained 9 hours overnight on a Quadro P620. Got it to 74% WER — first time actual Sinhala words came out.

3/ Then I read about how babies learn language. They don't learn from scratch — their brains are pre-wired by evolution. I'd been training from scratch the whole time.

4/ Found a community Whisper-Sinhala model. Same architecture, same GPU memory. 13.6% WER. The difference was training data, not hardware.

5/ Tried LLM post-correction to push further. It made things worse — kept "fixing" valid rare Sinhala words. Three attempts, all degraded.

6/ But the failure was useful. Dug into what 13.6% WER actually means. A third of "errors" were punctuation mismatches — not real ASR failures. Strip those out: 10.46%.

7/ Beam search (5 candidates instead of 1) + text normalization: 9.77% WER. Below 10%. Zero training cost. Just better decoding and honest measurement.

8/ Next idea that won't leave me alone: LoRA compresses the search to ~1.8M params. Small enough to "satellite map" the loss landscape and A* to the best model instead of walking blind.

9/ No PhD. No lab. A personal laptop with a P620 (1.6GB peak VRAM), Claude as my research partner, and a school motto — "country before self."

---

## Changes from first draft
- Removed all "work laptop" references — now "personal laptop" with specs (Quadro P620, 4GB VRAM) stated explicitly
- Removed "Here's what happened" clickbait title pattern
- Removed numbered takeaways list (too assembled) — wove insights into narrative instead
- Removed copula avoidance ("serves as") and significance inflation
- Removed em dashes where commas work fine
- Reduced rule-of-three patterns
- Made the DS school motto part feel more personal, less rehearsed ("you repeat as a kid without thinking about it")
- Cut "so yeah" closer — ends on a line that sounds like a person, not a landing
- Added the "I stared at that output for a while" moment — specificity over summary
- Varied paragraph length more (some one-liners between longer blocks)
