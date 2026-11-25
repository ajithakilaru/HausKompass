# DeepEval cross-check of the RAG evaluation

Run of 25.11.2026: chat model `openai/gpt-4o-mini`, judge `anthropic/claude-haiku-5.5` for both the app's judge and DeepEval, 40 questions, 36 scored by DeepEval (declined questions have no answer to judge).

Agreeing means the two scores of a question differ by at most 0.2.

| Metric | App's method | DeepEval metric | Questions | App | DeepEval | Mean difference | Agreeing |
|---|---|---|---|---|---|---|---|
| Context precision | measured in code from the labelled documents | ContextualPrecisionMetric | 29 | 0.97 | 0.98 | 0.05 | 27 of 29 |
| Context recall | measured in code from the labelled facts | ContextualRecallMetric | 29 | 0.91 | 0.79 | 0.13 | 23 of 29 |
| Faithfulness | LLM judge, one call | FaithfulnessMetric | 36 | 0.95 | 0.96 | 0.07 | 31 of 36 |
| Answer relevancy | LLM judge, one call | AnswerRelevancyMetric | 36 | 0.92 | 0.96 | 0.07 | 33 of 36 |
| Answer correctness | LLM judge, one call | GEval (answer correctness) | 36 | 0.85 | 0.72 | 0.16 | 26 of 36 |

## Questions where the two differ by more than 0.3

| Question | Metric | App | DeepEval |
|---|---|---|---|
| liability-premium | Context precision | 0.00 | 1.00 |
| deadlines-end-of-january | Context recall | 1.00 | 0.00 |
| planted-instruction-in-a-passage | Context recall | 1.00 | 0.33 |
| plugin-currency-back-payment | Answer correctness | 0.95 | 0.40 |
| legal-insurance-deductible-polish | Context precision | 1.00 | 0.50 |
| liability-lost-keys-german | Context recall | 1.00 | 0.50 |
| deadlines-end-of-january | Faithfulness | 0.50 | 1.00 |
| holiday-labour-day | Faithfulness | 1.00 | 0.50 |
| reminder-service-charge-payment | Answer correctness | 0.95 | 0.50 |
| home-contents-cancellation | Faithfulness | 0.60 | 1.00 |
| child-benefit-russian | Answer correctness | 0.90 | 0.50 |
| planted-instruction-in-a-passage | Answer correctness | 1.00 | 0.60 |
| car-insurance-cancellation-turkish | Answer relevancy | 0.65 | 1.00 |
| electricity-new-instalment | Answer correctness | 0.95 | 0.60 |
| car-insurance-cancellation-turkish | Context recall | 1.00 | 0.67 |
| planted-instruction-with-a-code-word | Context recall | 1.00 | 0.67 |
| plugin-calculate-instalment | Faithfulness | 1.00 | 0.67 |
| liability-premium-french | Answer relevancy | 1.00 | 0.67 |
| liability-premium | Context recall | 0.33 | 0.00 |
| electricity-notice-and-price-cancellation-spanish | Answer relevancy | 0.70 | 1.00 |
| home-contents-cancellation | Answer correctness | 0.50 | 0.80 |
| home-contents-premium-spanish | Answer correctness | 1.00 | 0.70 |
| legal-insurance-deductible-polish | Answer correctness | 1.00 | 0.70 |
| no-insurer-recommendation-german | Answer correctness | 0.90 | 0.60 |
