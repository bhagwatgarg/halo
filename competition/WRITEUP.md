# Teaching a 14B model when to ask and when to act

White Circle Halo Competition · Mistral post-training track (ft-mistral)

Team lead: @bhagwatgarg

## Why we chose AppWorld-UL
At Living Weights we wanted to understand why enterprises hesitate to automate workflows where code already handles much of the work. In one of our training examples a user asks for a receipt because they think the bill has been settled. The expense app says it is open. The agent can check the bill itself. Only the user can decide whether to proceed.

We chose AppWorld-UL for three reasons. First, a user can leave out information and supply it later. Second, the agent has to judge when to inspect the data, when to ask and when to let Python do the work. Third, even the best code agent in the paper solved only 48.6% of tasks. We wanted to see how far we could specialise a dense 14B model on the Mistral track.

The original AppWorld paper describes how an agent uses Python to work across apps and how tests check the resulting state. AppWorld-UL, published at ICML 2026, adds a user who knows things the agent needs to find out. Figures 1 and 2 of that paper illustrate how changing an instruction changes the interaction.

## Method
We fixed the task lists with seed 42 before generating interactions. For development we took 45 public AppWorld tasks from its development and training splits, 15 at each difficulty. For testing we took 60 from its normal and challenge test splits, with ten easy, 20 medium and 30 hard. The two lists cover 37 and 60 scenarios respectively and share no scenario. The second list is the held-out test set (test_ul_60), never used for training or tuning; its seed-0 results were used once to choose between two final candidates. The word "train" in AppWorld's split name refers to where some of our evaluation tasks came from. We trained our agent on separately generated SQLite environments.

We removed a detail, introduced a false assumption, required approval or combined those conditions. We kept clear requests to penalise unnecessary questions. We checked for leaked answers, ran original solutions on development, checked test tasks loaded and tested a refusal that required zero writes. These checks do not prove every rewritten task solvable.

As a rough check, we ran GPT-5.5 through our harness. It passed 41 of 105 tasks (39.05%) on one seed. The paper's code agent scored 41.8%. The two numbers are close, but our result combines development and test. The paper used 516 tasks, a different mix of interactions and GPT-5.5 as its default user. We used DeepSeek-V4.1-Flash-1017 and penalised unnecessary questions on clear requests. We take the comparison as a check on the broad level of difficulty. It does not establish equivalent evaluations.

## Training on synthetic worlds
We built 72 SQLite worlds. For each task, the generator wrote a reference program. We ran it, changed the hidden answer and ran it again. For a missing detail to matter, both choices had to work and produce different outcomes. A second model checked whether the wording gave the answer away. The mix builders screened task IDs and eight-word prompt overlaps. We do not have complete overlap reports for every mix.

We trained rank-32 rsLoRA adapters with Halo 1.3.0, merging each into the weights before the next stage. Each stage's original configuration is in projects/appworld_ul/configs/champion, with only the model, data and output paths made relative.

| Stage | Training data | Settings |
|---|---|---|
| 1 Supervised finetuning | 535 agent conversations, 3,462 general rows | one epoch, learning rate 5e-5 |
| 2 Offline RL | 168 groups of 8 attempts with mixed outcomes | one epoch, token-normalised loss, drift penalty 0.05, learning rate 4e-6 |
| 3 Self-distillation | 365 failed attempts with hints | one epoch, learning rate 3e-6 |
| 4 RL, three rounds | three sets of 60 tasks (24, 37 and 34 groups) | one epoch each, sequence-normalised loss, drift penalty 0.05, learning rate 4e-6 |
| 5 Teacher rejection fine-tuning | 81 teacher traces, 990 general rows | one epoch, learning rate 5e-6 |

We made two changes to Halo. First, we kept tool output and user replies in context but restricted offline group relative policy optimisation (GRPO) loss and normalisation to the agent's turns. Second, we gave the teacher a first-turn hint and trained only on visible responses and code using generalised Jensen-Shannon divergence with equal weighting and no supervised term.

Supervised fine-tuning took development from 4 to 20 of 45 on seed 0. We then sampled eight attempts on each of 300 tasks. Only 168 gave us both successes and failures to compare. We retained all 58 never-solved tasks for self-distillation. In one comparison, including answers in hints cut required-question recall from 93.8% to 68.8%. We changed the hint builder to describe what was missing. A later audit still found partial answers in 11 of 365 hints.

For the next three rounds we sampled fresh attempts and reset the reference model and optimiser each time. Development rose from 23 to 27 of 45. Further rounds regressed in two training runs. We ended with teacher demonstrations on hard failures. Development stayed at 27, while test seed 0 went from 16 to 19 of 60.

## Results
Task goal completion checks the outcome. Interaction-aware completion (I-TGC) also checks the questions, evidence, approval order and applicable side-effect rules.

On the 45 development tasks, interaction-aware completion rose from 6.67% to 57.04%. On the 60 test tasks, it rose from 3.89% to 27.22%. GPT-5.5 scored 53.33% on development and 28.33% on test in its single run. Across the two splits together, the base model scored 5.08%, our trained model 40.00% and GPT-5.5 39.05%. The pooled score includes development.

Now take just the test attempts that reached the correct outcome. Our model reached it 58 times in 180 attempts across three seeds. GPT-5.5 reached it 27 times in 60 attempts. How often did each also follow every interaction rule? We divided full passes by goal passes, pooling counts across seeds for Ministral. The models did not necessarily complete the same tasks.

GPT-5.5 reached the goal more often. Our model kept a larger share of its successes once we applied the interaction checks, 49 of 58 compared with 17 of 27. The 84.5% answers a question about those 58 attempts. It cannot tell us which model handles an arbitrary request better.

On seeds 0, 1 and 2 the base passed 8, 3 and 5 of 105 tasks. Our model passed 46, 39 and 41. Test counts alone were 4, 1 and 2 against 19, 13 and 17. The 630 episodes had no infrastructure errors or loop aborts.

We compared five finalists on test seed 0 after the last two stages tied on development. Their scores were 19, 18, 16, 13 and 13 out of 60. Our choice used the first result, so this was not an untouched test. On seeds 1 and 2, the trained model passed 30 of 120 attempts (25.0%) and the base passed 3 (2.5%). These are different attempts on the same tasks.

On 200 general checks the mean fell from 82.0% to 81.5%. IFEval rose from 64% to 74% and MMLU from 74% to 76%. GSM8K fell from 94% to 82% and BFCL from 96% to 94%. UltraChat perplexity fell from 3.919 to 2.505. Measured collateral damage rose from 7.41% to 11.11% on development and fell from 15.56% to 13.33% on test. The same model supplied demonstrations and simulated the user.

## What we learnt
Keep multiple attempts together. A task the model occasionally solves gives GRPO a useful comparison. Eight failures call for another source of feedback. For the next round we want to run the same workflow with and without the missing fact. If the model writes the wrong records even with the answer in hand, train it to check the write before adding more examples of clarification.

## How to reproduce
Use the competition fork of Halo 1.3.0 with the project's extensions, AppWorld 0.2.0.dev0 at 42b5bcf3cd334fee33f0c37c02070a9f5807add5 and vLLM 0.32.0 on one H200 (141 GB). The run used a 131,072-token context, up to 4,096 new tokens per turn, 30 turns, temperature 0.6, top-p 0.95 and retained reasoning history. The simulator was DeepSeek-V4.1-Flash-1017 on Nebius. The extra check on simulated replies used in data generation was off during scoring, except in the base model's earlier dev_ul_45 seed-0 run, whose logs are in the evals dataset.

From the fork root, with access to the checkpoint, livingweights/appworld-ul-halo-evals and NEBIUS_API_KEY in the environment, serve each model in the upstream vLLM image and score it from the Halo image (public.ecr.aws/whitecircle/halo:hopper-1.3.0). Scoring takes about an hour per model on the reported hardware for three seeds and both splits, plus about five minutes to install AppWorld on first use.

```
docker run --gpus all --ipc=host --network host \
  vllm/vllm-openai@sha256:befccf0e7e4089aa23926bb6f887a85c0d46c2a99e6de5c5ffdf5cb7957c5b34 \
  livingweights/ministral-3-14b-appworld-ul --revision 20de203b1127e7fc07c79704590772eb4d62e9d5 \
  --config-format mistral --tokenizer-mode mistral \
  --max-model-len 131072 --gpu-memory-utilization 0.90 --enable-prefix-caching --port 8000

bash projects/appworld_ul/scripts/reproduce_eval.sh \
  --model livingweights/ministral-3-14b-appworld-ul --vllm-url http://127.0.0.1:8000/v1 \
  --user-sim-provider nebius --max-workers 16 --seeds 0,1,2 --splits dev_ul_45,test_ul_60 \
  --output-dir /tmp/appworld_ul_eval --report_to=none
```

Repeat both commands with mistralai/Ministral-3-14B-Instruct-2512-BF16 for the base. Without --vllm-url the wrapper starts vLLM itself. Use --dry-run --gpu-spec H200:141 to inspect the plan. Add --run-general for the general checks at seed 42. Omitting the simulator provider starts Qwen3.8-27B-FP8 locally. Treat that as a separate experiment. The wrapper retries infrastructure failures and invalidates the score if any remain.

To repeat training, run `bash projects/appworld_ul/scripts/champion_recipe/train_chain.sh /tmp/appworld_ul_chain --report_to=none` in the Halo image. It downloads the stage data from livingweights/appworld-ul-halo-train, trains the seven runs in order (Stage 4 is three rounds) and merges each adapter into the next stage's base. The last stage specifies seed 42, one example per device and eight gradient accumulation steps.

The task lists live in projects/appworld_ul/configs/eval_manifests.json. The training entry points are documented in projects/appworld_ul/scripts/champion_recipe/README.md. Use the fork's assistant-only offline loss and masked self-distillation extensions for stages 2 to 4. Fresh model weights require fresh attempts. The evaluation command scores saved weights. It does not reconstruct five training runs.

## Third-party materials
We built on White Circle Halo, AppWorld, the two benchmark papers named above and Ministral-3-14B-Instruct-2512-BF16.

Our replay records list UltraChat 200k, Hermes function calling, Tülu 3 instruction data and GSM8K. General checks used separate evaluation items from GSM8K, IFEval, MMLU, BFCL and UltraChat. The project lists the evaluation sources in configs/general_canary_sources.yaml under projects/appworld_ul.

## Platforms used

| Platform | What ran there and why | Recorded usage |
|---|---|---|
| Nebius Token Factory | DeepSeek-V4.1-Flash-1017 generated worlds and demonstrations and played the user during evaluation. | $33.48 for the initial pool, $3.54 for the last teacher pass, $0.52 for preference pairs and $0.03 to $0.09 per evaluated split |
| Modal | We trained stages 1 to 3 on a B200 and served evaluations on an H100 with parallel CPU workers. | About $328 across early experiments |
| Baseten | We ran reference models and used DeepSeek-V4-Pro-0813 and DeepSeek-V4.1-Flash-1017-Fast for later teacher experiments. | $5.02 for those teacher runs, excluding reference evaluations |
| OpenRouter | Liquid D1.3 Ultra checked simulated replies for unintended disclosures during generation. | Configured cap of $0.042 per million input tokens. Aggregate usage was not recorded in the write-up. |
| Firecrawl | We collected API and policy examples for the generator's domain blueprints. We have not traced their use to the final training rows. | 22 API documents and three runbooks, three billed credits and 22 cache hits |
| Hugging Face Jobs | H200s ran stages 4 and 5, the rebuild and three-seed verification. | About $148 in credits |

The $37.02 for the initial and final teacher data excludes training, evaluation and the other experiments.
