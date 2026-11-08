# RL Triage: Receipt-Gated Diagnosis and Patch Validation for Robot Reinforcement Learning

Working manuscript, 2026-11-08. Intended category: AGENT 2027 short tool/experience paper. This Markdown source has not been typeset or submitted. It reports existing development measurements; the proposed follow-up study is outside its results.

## Abstract

Robot reinforcement learning programs can complete training and maintain long episodes while learning policies that ignore commands. Repairing such programs requires evidence at several levels: the proposed source change must be admissible, the learning implementation must satisfy a relevant check, and the resulting policy must meet a behavioral evaluation. We present RL Triage, an agent system that connects evidence-based check selection, restricted patch generation, CPU feedback, approved training, and fixed policy evaluation through bound execution receipts. In a development experiment on two faulty PPO configuration adapters, one initial patch passed CPU validation; one registered feedback revision brought the total to two. The host preserved two healthy adapters by stopping patch generation after normal CPU checks. A recorded revised patch was subsequently evaluated in two Go2 training seeds. Tracking RMSE changed from 1.176 and 1.177 m/s to 0.145 and 0.145 m/s, respectively, matching the corresponding healthy controls. A separate six-case comparison found full cause confirmation in two cases for every evaluated selection method. These observations demonstrate a bounded repair workflow and expose its evaluation requirements; they do not establish agent superiority or generalization to independent faults.

## 1. Problem and contribution

A failed robot policy does not always crash or fall. In our configuration-omission experiment, faulty policies survived the complete evaluation horizon without tracking commanded velocity. Training completion, episode length, and source-level test success therefore answer different questions from policy recovery.

RL Triage investigates recorded failures using training facts, configuration, available source code, and registered checks. The model proposes a check or a restricted source change. A host controller validates evidence references and execution authority, runs an approved operation, and records its outcome. The model's proposal alone grants no execution permission. An unsupported or persistently invalid proposal ends in HOLD.

This paper contributes (1) a receipt-gated workflow connecting diagnosis, source repair, implementation checks, and behavioral evaluation; (2) a reproducible development case in which CPU feedback revised a generated patch and the recorded revision was validated in robot training; and (3) an accounting of healthy-input protection, non-recovery, and diagnostic baselines that constrains claims about the agent's utility. The evaluation is an experience report on known fault families. It is not an estimate of performance on unseen repositories.

## 2. Relation to prior work

RLExplorer monitors DRL training traces and runs diagnosis routines to produce fault warnings and possible remedies [R1]. DRLinter studies static detection of faults in DRL programs [R2]. These systems establish RL debugging as a software-engineering problem. Our evaluated workflow additionally binds a proposed code change to implementation checks, a training execution, and a resulting policy evaluation. We have not run these tools as matched baselines and make no comparative accuracy claim against them.

RepairAgent already combines LLM tool use, information gathering, feedback, and program repair [R3]. Accordingly, tool-using patch generation and feedback are not our novelty claim. Work on DL fault localization and repair also motivates evaluation beyond one designated reference patch [R4]. The real-fault-derived mutation operators in muPRL [R5] provide another relevant direction for independently grounded evaluation cases. Our focus is the engineering of a restricted robot-learning repair path in which admission, implementation consistency, and learned behavior are recorded separately.

## 3. Workflow and execution boundary

The workflow has five stages.

1. **Bind evidence.** Record the source revision, protocol, configuration, checkpoint lineage, and available observations. Evidence IDs refer to this packet rather than free-form descriptions of nonexistent measurements.
2. **Select and confirm.** The model chooses a registered check and cites fact IDs. The host supplies the executable arguments and expected values. It returns a receipt identifying the operation and the evidence it produced.
3. **Propose and inspect a patch.** An abnormal confirmation can open a restricted patch request. In this study the generated code consists of `build_algorithm_kwargs(config)`. The AST contract admits supported dictionary operations and rejects imports, file or network access, shell execution, loops, and arbitrary calls. CPU tests execute the actual RSL-RL PPO path with tensor fixtures and check several configurations, including an omitted setting.
4. **Apply a bounded feedback policy.** A rejected CPU candidate may receive one recorded revision request. A normal baseline check stops patch generation. Passing CPU validation admits a candidate for a separately registered training stage; it does not label the robot recovered.
5. **Train and evaluate.** The host checks approval and source bindings, executes training, and evaluates the resulting checkpoint with the same fixed behavioral protocol and healthy reference. Requests and receipts are consumed under the controller's recorded execution rules.

For the generated-patch path, recovery requires an admissible model source, implementation consistency, a passing policy evaluation, and preserved healthy-control source and task definitions. Infrastructure failure, invalid model output, unsupported repair, partial confirmation, and behavioral non-recovery remain distinct outcomes. These controls are implementation boundaries; this study does not establish general resistance to adversarial programs or prompt injection.

## 4. Existing development evidence

### 4.1 CPU diagnosis and feedback

The CPU experiment contains two faulty adapters in a known PPO configuration fault family and two healthy adapters. It uses four configurations and three updates per configuration. The requested model was `nvidia/nemotron-3.5-super-vl-120b-a12b`; the response reported provider alias `private/nvidia/nemotron-3.5-super-120b-a12b`. Inputs were text. This measurement does not isolate a visual-input effect or a model-version advantage.

One of two initial patches passed the four configurations. The other raised an exception when the epoch setting was omitted. After one CPU-feedback revision, both faulty cases had admitted patches. The healthy adapters both triggered model-requested inspections; normal results stopped the host before patch generation. This is host protection in 2/2 cases, rather than successful model abstention.

A historical feedback request was evaluated separately: the model returned HOLD with six invalid evidence identifiers, giving no valid revision in that one request. Across the CPU experiment there were nine transmissions: eight semantic responses, of which seven were contract-valid, and one HTTP 502 followed by an infrastructure retry. Historical feedback, healthy checks, and fresh faulty adapters have different denominators.

### 4.2 Behavioral validation of the recorded revision

The revised source with SHA-256 prefix `02fa206f` copied the configuration dictionary and returned it. The original faulty source has prefix `c4c710f1`. The exact recorded revision was reused without another model request in the GPU validation. For each development seed, healthy, faulty, and patched arms trained from scratch for 300 iterations with 4,096 environments. Fixed26 evaluated 26 conditions using 1,040 environments and 1,000 steps.

| Training seed | Healthy RMSE, m/s | Faulty RMSE, m/s | Patched RMSE, m/s | Faulty / patched optimizer steps per update |
| --- | ---: | ---: | ---: | ---: |
| 5753 | 0.145369 | 1.176277 | 0.145369 | 4 / 20 |
| 5754 | 0.145229 | 1.177175 | 0.145229 | 4 / 20 |

Patched policies had zero falls and mean survival of 20 seconds. The recorded policy tensor-state hashes matched their healthy controls within each seed. Faulty policies also had zero falls and survived 20 seconds; their tracking error revealed the failure. The generated revision was admitted on CPU, implementation counts were restored, and both patched policies passed the registered fixed evaluation.

The omission changed more than epoch count: effective epochs were 1 instead of 5, gamma was 0.998 instead of 0.99, and entropy coefficient was 0 instead of 0.01. The revision restored the omitted settings together. We therefore attribute this result to configuration restoration, not to an isolated epoch intervention. This is one revised patch validated across two training seeds, not two independent repair solutions. The failed initial patch was not evaluated on GPU.

### 4.3 Diagnostic comparison and negative outcomes

A separate development study compared four check-selection methods on six cases: two actuator faults, two compound reward/epoch faults, and two physics faults. Each method fully confirmed the cause set in 2/6 cases. The cases, controller, and available runtime checks differ from the generated-adapter study; the studies are not pooled.

| Selection method | Full cause confirmation | Diagnostic-stage wall sum, s | SDK launches | Model calls |
| --- | ---: | ---: | ---: | ---: |
| Fixed sequence | 2/6 | 517.09 | 14 | 0 |
| Explicit rule | 2/6 | 452.27 | 12 | 0 |
| Single model plan | 2/6 | 526.44 | 14 | 6 |
| Iterative agent | 2/6 | 496.74 | 13 | 15 |

These are descriptive stage totals from one campaign. Different execution paths, including HOLD, used different numbers of operations. Device power samples include other loads; provider GPU time and actual billing are unavailable. Smaller totals do not establish a quality-matched cost advantage.

A balanced recovery record contained 16 planned method/case rows: 15 completed non-recoveries and one diagnosis HOLD without a recovery attempt. Seven new epoch corrections restored measured update counts but did not recover behavior; the injected reward-frame fault was retained. Remaining fault scope is therefore an explanation that must be considered. This experiment does not show that fully corrected programs were prevented from recovering by loss of plasticity. Repeated method arms share source lineages and are not independent faults.

## 5. Lessons and validity

Three engineering lessons follow from these records. First, healthy-input protection must be attributed to the component that enforces it: a normal CPU check stopped the host even when the model requested investigation. Second, implementation checks and behavioral evaluation need separate receipts and verdicts. Third, source lineage, fault scope, and shared costs determine the scientific denominator. A revision, a training seed, an evaluation condition, and a distinct bug are different units.

All faults in the main example belong to a designer-known family, and the adapter repair surface is small. The final function copies a dictionary; this case does not establish arbitrary repository repair. Some host protections were added after earlier development failures. Source/protocol registration before a later measurement does not erase that design exposure. Two seeds cannot support a population-level recovery estimate. The retrospective 1/2 to 2/2 CPU progression shows one useful feedback episode, not a controlled estimate of feedback's effect. Healthy/patched equality is an internal consistency observation, not evidence of broad robustness.

The next evaluation should select fault origins independently of the repair author, freeze a common repair surface, and compare a rule path, generation without test feedback, and generation with one feedback revision under matched candidate budgets. It should report false admission, false rejection, healthy modifications, conditional behavioral recovery, and intended-task success including HOLD and infrastructure outcomes. That study is proposed work, not a result of this paper.

## 6. Conclusion

RL Triage connects evidence-based investigation and restricted source generation to CPU confirmation and robot policy evaluation. Existing development records show an admitted feedback revision that restored command tracking across two training seeds, while a separate diagnostic comparison found no full-confirmation advantage over simpler methods. The resulting artifact supports a scoped experience report and a reproducible basis for an independent comparison.

## Artifact and references

Repository: <https://github.com/mmporong/rl-triage-agent>. The adjacent `evidence-manifest.json` binds reported observations to committed JSON and exact field paths. `verify_evidence.py` checks those bindings without a model API, simulator, or GPU. It validates stored evidence, not a fresh rerun of PPO training. The accompanying Korean research plan separates completed evidence from proposed experiments.

- [R1] Bouchoucha et al. *Toward Debugging Deep Reinforcement Learning Programs with RLExplorer*. ICSME 2024. <https://arxiv.org/abs/2410.04322>.
- [R2] Nikanjam et al. *Faults in deep reinforcement learning programs: a taxonomy and a detection approach*. Automated Software Engineering, 2022. <https://doi.org/10.1007/s10515-021-00313-x>.
- [R3] Bouzenia, Devanbu, and Pradel. *RepairAgent: An Autonomous, LLM-Based Agent for Program Repair*. <https://arxiv.org/abs/2403.17134>.
- [R4] Kim et al. *Fault Localisation and Repair for DL Systems: An Empirical Study with LLMs*. <https://arxiv.org/abs/2506.03396>.
- [R5] Thomas et al. *muPRL: A Mutation Testing Pipeline for Deep Reinforcement Learning Based on Real Faults*. ICSE 2025. <https://arxiv.org/abs/2408.15150>.

## AI assistance disclosure for author review

Codex assisted with repository evidence extraction and drafting this manuscript. The evaluated software uses model-generated diagnoses and patches as described above. This working text has not yet received human author verification of all technical claims, authorship, citations, and the complete historical development-tool disclosure. Those checks and the venue's current AI policy must be resolved before submission. No AI system is listed as an author.
