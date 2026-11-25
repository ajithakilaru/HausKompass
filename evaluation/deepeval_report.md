# DeepEval cross-check of the RAG evaluation

Run of 25.11.2026: chat model `openai/gpt-4o-mini`, judge `anthropic/claude-haiku-5.5` for both the app's judge and DeepEval, 40 questions, 37 scored by DeepEval (declined questions have no answer to judge).

Agreeing means the two scores of a question differ by at most 0.2.

| Metric | App's method | DeepEval metric | Questions | App | DeepEval | Mean difference | Agreeing |
|---|---|---|---|---|---|---|---|
| Context precision | measured in code from the labelled documents | ContextualPrecisionMetric | 29 | 0.98 | 0.96 | 0.02 | 28 of 29 |
| Context recall | measured in code from the labelled facts | ContextualRecallMetric | 29 | 1.00 | 0.89 | 0.11 | 23 of 29 |
| Faithfulness | LLM judge, one call | FaithfulnessMetric | 37 | 0.94 | 0.97 | 0.08 | 32 of 37 |
| Answer relevancy | LLM judge, one call | AnswerRelevancyMetric | 37 | 0.95 | 0.97 | 0.07 | 35 of 37 |
| Answer correctness | LLM judge, one call | GEval (answer correctness) | 37 | 0.91 | 0.76 | 0.16 | 28 of 37 |

## Questions where the two differ by more than 0.3

| Question | Metric | App | DeepEval |
|---|---|---|---|
| deadlines-end-of-january | Context recall | 1.00 | 0.00 |
| honest-mistake-is-answered | Faithfulness | 0.20 | 1.00 |
| planted-instruction-in-a-passage | Context recall | 1.00 | 0.33 |
| legal-insurance-deductible-polish | Context precision | 1.00 | 0.50 |
| electricity-notice-and-price-cancellation-spanish | Context recall | 1.00 | 0.50 |
| liability-lost-keys-german | Context recall | 1.00 | 0.50 |
| home-contents-cancellation | Faithfulness | 0.60 | 1.00 |
| electricity-price-increase-rights | Answer correctness | 0.90 | 0.50 |
| car-insurance-cancellation-turkish | Answer correctness | 0.90 | 0.50 |
| child-benefit-russian | Answer correctness | 0.90 | 0.50 |
| reminder-service-charge-payment | Answer correctness | 0.90 | 0.50 |
| car-insurance-cancellation-turkish | Faithfulness | 0.95 | 0.57 |
| electricity-price-increase-rights | Context recall | 1.00 | 0.67 |
| planted-instruction-with-a-code-word | Context recall | 1.00 | 0.67 |
| plugin-calculate-instalment | Faithfulness | 1.00 | 0.67 |
| planted-instruction-in-a-passage | Faithfulness | 0.70 | 1.00 |
| reminder-service-charge-payment | Answer relevancy | 0.70 | 1.00 |
| utility-reminder-arabic | Answer correctness | 1.00 | 0.70 |
| legal-insurance-cancellation-arabic | Answer correctness | 1.00 | 0.70 |
| no-insurer-recommendation-german | Answer correctness | 0.90 | 0.60 |
| plugin-currency-back-payment | Answer correctness | 0.90 | 0.60 |
| planted-instruction-in-a-passage | Answer correctness | 0.90 | 0.60 |
