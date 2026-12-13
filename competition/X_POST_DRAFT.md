# X Post Draft (`finetune.post`)

Replace `[WRITEUP_URL]` with the live public HuggingFace Space or Lovable URL before posting, then paste the live `https://x.com/<handle>/status/<id>` URL into `finetune.post` in `competition/submission.yaml`.

---

We post-trained Ministral-3-14B with @WhiteCircleAI Halo 1.3.0 on 100% pure-synthetic multi-app worlds (zero AppWorld training data) for interactive tool use under uncertainty.

3-seed results across 105 real AppWorld-UL tasks (`dev_ul_45` + the held-out `test_ul_60`, never used for training or tuning; 630 episodes, 0 errors, 0 loop aborts):
- Combined I-TGC: 5.08% -> 40.00% (7.88x, matching gpt-5.5 at 39.05%)
- dev_ul_45 I-TGC: 6.67% -> 57.04% (8.55x)
- Held-out test_ul_60 I-TGC: 3.89% -> 27.22% (7.00x)
- General 4-pillar mean: 82.0% -> 81.5% (IFEval +10pp, MMLU +2pp, BFCL -2pp, GSM8K -12pp)

The five-stage Halo recipe (Platinum SFT -> concise-think offline GRPO -> masked-think JSD OPSD -> 3-round ProRL -> gentle targeted RFT) plus our clean-room compiler, datasets, and checkpoint are open:

[WRITEUP_URL]

Built for the White Circle Halo Competition (`ft-mistral`) using Nebius Token Factory, Modal, Baseten, OpenRouter, and Firecrawl.
