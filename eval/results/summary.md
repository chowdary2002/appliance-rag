# Evaluation results

Questions: 50 (45 answerable, 5 unanswerable) · generator: `llama3.1:8b` · judge: `qwen2.5:7b`

## Baseline vs RAG (answerable questions unless noted)

| Metric | Baseline (LLM only) | RAG |
|---|---|---|
| Fully correct (score 2) | 6.7% | 71.1% |
| At least partially correct (score >= 1) | 95.6% | 97.8% |
| Wrong answers (score 0) | 4.4% | 2.2% |
| Mean correctness (0-2) | 1.02 | 1.69 |
| Unanswerable questions correctly declined | 0.0% | 100.0% |
| Avg latency (s) | 13.9 | 52.3 |

## RAG-only metrics

| Metric | Value |
|---|---|
| Retrieval hit@5 | 97.8% |
| Mean reciprocal rank (MRR) | 0.844 |
| Answers citing a correct page | 95.6% |
| Faithfulness (judge, 0-1) | 0.978 |
| Fully supported answers | 97.8% |
| Answers with unsupported claims | 2.2% |
| Answerable questions wrongly declined | 2.2% |

## By category (fully correct %)

| Category | n | Baseline | RAG |
|---|---|---|---|
| error_code | 5.0 | 0.0% | 100.0% |
| how_to | 15.0 | 6.7% | 86.7% |
| maintenance | 5.0 | 0.0% | 60.0% |
| spec | 9.0 | 11.1% | 55.6% |
| troubleshooting | 11.0 | 9.1% | 54.5% |
| unanswerable | 5.0 | 0.0% | 100.0% |

## By manual

| Manual | n | Hit@5 | Baseline fully correct | RAG fully correct |
|---|---|---|---|---|
| LG air conditioner | 8 | 100.0% | 0.0% | 50.0% |
| GE microwave | 8 | 100.0% | 12.5% | 50.0% |
| LG refrigerator | 9 | 100.0% | 11.1% | 66.7% |
| Netgear router | 10 | 90.0% | 10.0% | 80.0% |
| Samsung washer | 10 | 100.0% | 0.0% | 100.0% |

## Questions where RAG was not fully correct

| ID | Question | RAG score | Hit@5 | Judge reason |
|---|---|---|---|---|
| Q11 | My LG refrigerator is not cooling. What should I check? | 1 | yes | Misses the defrost cycle and recent installation considerations. |
| Q12 | My new LG refrigerator's icemaker is not making ice. Why? | 1 | yes | Misses the part about checking the icemaker ON/OFF switch and cleaning the ice detecting sensor. |
| Q18 | Water is dispensing slowly from my LG refrigerator. What should I do? | 1 | yes | The answer misses the step to check water pressure and includes an additional step about dispensing water to remove air  |
| Q22 | How do I set the clock on my GE microwave? | 0 | yes | refused |
| Q23 | What does the Add 30 Sec button do on my GE microwave? | 1 | yes | The answer misses the part about the oven starting immediately and the wording is not as clear. |
| Q25 | My GE microwave makes a dull thumping noise while defrosting. Is that a problem? | 1 | yes | The answer mentions the key fact about the dull thumping noise being normal, but it incorrectly states that the oven is  |
| Q26 | Can I use an oven cleaner to clean the inside of my GE microwave? | 1 | yes | The answer misses the important detail about using a damp or sudsy cloth, baking soda and water, and unplugging the micr |
| Q28 | How often should I clean the air filter on my LG air conditioner? | 1 | yes | The assistant's answer includes the correct frequency of checking the air filter but states a different cleaning frequen |
| Q29 | What does the Clean Filter light on my LG air conditioner mean and how do I turn it off? | 1 | yes | The answer misses the specific time (250 hours) before the light turns on and the specific method to turn it off (pressi |
| Q32 | Can I use an extension cord with my LG window air conditioner? | 1 | yes | The assistant's answer does not explicitly state the need for a 125V, 3-wire grounding wall receptacle rated 15A with a  |
| Q35 | What battery does the LG air conditioner remote use? | 1 | yes | The answer correctly states that the battery is non-rechargeable, but it does not specify the exact type (AAA 1.5V) as i |
| Q39 | How long can the WiFi password be on my Netgear router? | 1 | no | The answer states that the WiFi password can be up to 30 characters, which is a key fact, but it does not specify the fu |
| Q45 | What is the default IP address of my Netgear router? | 1 | yes | Misses the main point that the default IP address is 192.168.1.1. |

_Definitions_: correctness is judged by an LLM against the reference answer from the manual (2 correct, 1 partial, 0 wrong). Faithfulness is judged by an LLM against the retrieved excerpts (1 all claims supported, 0.5 partly, 0 not supported). Hit@5 = a top-5 retrieved chunk comes from a correct manual page. Page numbers are PDF page numbers.