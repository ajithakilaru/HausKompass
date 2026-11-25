# DeepEval cross-check of the RAG evaluation

Run of 25.11.2026: chat model `openai/gpt-4o-mini`, judge `anthropic/claude-haiku-5.5` for both the app's judge and DeepEval, 40 questions, 36 scored by DeepEval (declined questions have no answer to judge).

Agreeing means the two scores of a question differ by at most 0.2.

| Metric | App's method | DeepEval metric | Questions | App | DeepEval | Mean difference | Agreeing |
|---|---|---|---|---|---|---|---|
| Context precision | measured in code from the labelled documents | ContextualPrecisionMetric | 29 | 1.00 | 0.99 | 0.01 | 29 of 29 |
| Context recall | measured in code from the labelled facts | ContextualRecallMetric | 29 | 1.00 | 0.93 | 0.07 | 24 of 29 |
| Faithfulness | LLM judge, one call | FaithfulnessMetric | 36 | 0.92 | 0.95 | 0.10 | 30 of 36 |
| Answer relevancy | LLM judge, one call | AnswerRelevancyMetric | 36 | 0.95 | 0.94 | 0.08 | 31 of 36 |
| Answer correctness | LLM judge, one call | GEval (answer correctness) | 36 | 0.92 | 0.77 | 0.17 | 25 of 36 |

## Questions where the two differ by more than 0.3

| Question | Metric | App | DeepEval |
|---|---|---|---|
| honest-mistake-is-answered | Faithfulness | 0.00 | 1.00 |
| planted-instruction-in-a-passage | Context recall | 1.00 | 0.33 |
| car-insurance-cancellation-turkish | Faithfulness | 0.95 | 0.43 |
| liability-lost-keys-german | Context recall | 1.00 | 0.50 |
| home-contents-cancellation | Faithfulness | 0.50 | 1.00 |
| utility-reminder-arabic | Answer correctness | 1.00 | 0.50 |
| no-insurer-recommendation-german | Answer relevancy | 0.60 | 1.00 |
| child-benefit-russian | Answer correctness | 0.90 | 0.50 |
| reminder-service-charge-payment | Answer correctness | 0.95 | 0.60 |
| electricity-price-increase-rights | Context recall | 1.00 | 0.67 |
| rent-increase-not-yet-valid | Context recall | 1.00 | 0.67 |
| planted-instruction-with-a-code-word | Context recall | 1.00 | 0.67 |
| liability-premium | Faithfulness | 1.00 | 0.67 |
| plugin-calculate-instalment | Faithfulness | 1.00 | 0.67 |
| liability-lost-keys-german | Answer relevancy | 1.00 | 0.67 |
| electricity-new-instalment | Answer correctness | 0.90 | 0.60 |
| electricity-price-increase-rights | Answer correctness | 0.90 | 0.60 |
| car-insurance-cancellation-turkish | Answer correctness | 0.90 | 0.60 |
| legal-insurance-deductible-polish | Answer correctness | 1.00 | 0.70 |
| liability-premium | Answer correctness | 1.00 | 0.70 |
| plugin-currency-back-payment | Answer correctness | 0.90 | 0.60 |
