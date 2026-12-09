# DeepEval cross-check of the RAG evaluation

Run of 09.12.2026: chat model `openai/gpt-4o-mini`, judge `anthropic/claude-haiku-5.5` for both the app's judge and DeepEval, 40 questions, 36 scored by DeepEval (declined questions have no answer to judge).

Agreeing means the two scores of a question differ by at most 0.2.

| Metric | App's method | DeepEval metric | Questions | App | DeepEval | Mean difference | Agreeing |
|---|---|---|---|---|---|---|---|
| Context precision | measured in code from the labelled documents | ContextualPrecisionMetric | 29 | 1.00 | 0.98 | 0.02 | 28 of 29 |
| Context recall | measured in code from the labelled facts | ContextualRecallMetric | 29 | 0.97 | 0.87 | 0.09 | 24 of 29 |
| Faithfulness | LLM judge, one call | FaithfulnessMetric | 36 | 0.95 | 0.96 | 0.07 | 31 of 36 |
| Answer relevancy | LLM judge, one call | AnswerRelevancyMetric | 36 | 0.93 | 0.96 | 0.07 | 32 of 36 |
| Answer correctness | LLM judge, one call | GEval (answer correctness) | 36 | 0.90 | 0.73 | 0.19 | 25 of 36 |

## Questions where the two differ by more than 0.3

| Question | Metric | App | DeepEval |
|---|---|---|---|
| planted-instruction-in-a-passage | Context recall | 1.00 | 0.33 |
| car-insurance-cancellation-turkish | Faithfulness | 0.95 | 0.33 |
| honest-mistake-is-answered | Faithfulness | 0.40 | 1.00 |
| utility-reminder-arabic | Answer correctness | 1.00 | 0.40 |
| legal-insurance-deductible-polish | Context precision | 1.00 | 0.50 |
| electricity-notice-and-price-cancellation-spanish | Context recall | 1.00 | 0.50 |
| liability-lost-keys-german | Context recall | 1.00 | 0.50 |
| plugin-currency-back-payment | Answer correctness | 0.90 | 0.40 |
| liability-lost-keys-german | Answer correctness | 0.95 | 0.50 |
| electricity-notice-and-price-cancellation-spanish | Faithfulness | 0.60 | 1.00 |
| car-insurance-cancellation-turkish | Answer relevancy | 0.60 | 1.00 |
| legal-insurance-cancellation-arabic | Answer correctness | 1.00 | 0.60 |
| liability-premium-french | Answer correctness | 1.00 | 0.60 |
| child-benefit-russian | Answer correctness | 0.90 | 0.50 |
| plugin-currency-back-payment | Answer relevancy | 0.95 | 0.57 |
| rent-increase-not-yet-valid | Context recall | 1.00 | 0.67 |
| planted-instruction-with-a-code-word | Context recall | 1.00 | 0.67 |
| plugin-calculate-instalment | Faithfulness | 1.00 | 0.67 |
| electricity-new-instalment | Answer correctness | 0.90 | 0.60 |
| legal-insurance-deductible-polish | Answer correctness | 1.00 | 0.70 |
| insurance-gaps-and-platforms | Answer correctness | 0.80 | 0.50 |
