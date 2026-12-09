# Feature evaluation

Run of 09.12.2026 with `openai/gpt-4o-mini` on 18 letters. How to read it: `document_assistant/feature_evaluation.py`.

| Type | Evidence kept | Dates written | Summary facts | Tax found | Tax unexpected | Letters with an error |
|---|---|---|---|---|---|---|
| 1.00 | 0.95 | 1.00 | 0.86 | 1.00 | 1 | 0 |

| Letter | Type chosen | Type | Evidence kept | Dates written | Summary facts | Tax found | Tax unexpected | Tax removed | Error |
|---|---|---|---|---|---|---|---|---|---|
| SYNTHETISCH_01-privathaftpflicht.pdf | insurance | 1.00 | 0.85 | 1.00 | 0.50 | 1.00 | – | 0 | – |
| SYNTHETISCH_02-hausrat.pdf | insurance | 1.00 | 0.91 | 1.00 | 0.75 | – | other_insurance | 0 | – |
| SYNTHETISCH_03-rechtsschutz.pdf | insurance | 1.00 | 0.85 | 1.00 | 1.00 | – | – | 1 | – |
| SYNTHETISCH_04-beitragsanpassung.pdf | insurance | 1.00 | 0.86 | 1.00 | 0.80 | 1.00 | – | 0 | – |
| SYNTHETISCH_05-schadenablehnung.pdf | insurance | 1.00 | 1.00 | 1.00 | 0.67 | – | – | 0 | – |
| SYNTHETISCH_06-mietvertrag.pdf | rental | 1.00 | 1.00 | 1.00 | – | – | – | 0 | – |
| SYNTHETISCH_07-nebenkostenabrechnung.pdf | rental | 1.00 | 0.89 | 1.00 | 1.00 | 1.00 | – | 0 | – |
| SYNTHETISCH_08-mieterhoehung.pdf | rental | 1.00 | 1.00 | 1.00 | 0.80 | – | – | 0 | – |
| SYNTHETISCH_09-stromliefervertrag.pdf | utility | 1.00 | 1.00 | 1.00 | – | – | – | 0 | – |
| SYNTHETISCH_10-stromabrechnung.pdf | utility | 1.00 | 0.90 | 1.00 | 1.00 | – | – | 0 | – |
| SYNTHETISCH_11-strompreiserhoehung.pdf | utility | 1.00 | 1.00 | 1.00 | 0.75 | – | – | 0 | – |
| SYNTHETISCH_12-internetvertrag.pdf | utility | 1.00 | 1.00 | 1.00 | 1.00 | – | – | 0 | – |
| SYNTHETISCH_13-gehaltsabrechnung.pdf | other | 1.00 | 1.00 | 1.00 | 1.00 | – | – | 0 | – |
| SYNTHETISCH_14-kindergeldbescheid.pdf | other | 1.00 | 1.00 | 1.00 | 1.00 | – | – | 0 | – |
| SYNTHETISCH_15-kita-vertrag.pdf | other | 1.00 | 1.00 | 1.00 | – | 1.00 | – | 0 | – |
| SYNTHETISCH_16-kita-gebuehrenaenderung.pdf | other | 1.00 | 1.00 | 1.00 | – | 1.00 | – | 0 | – |
| SYNTHETISCH_17-kfz-versicherung.pdf | insurance | 1.00 | 0.92 | 1.00 | 0.83 | 1.00 | – | 1 | – |
| SYNTHETISCH_18-zahlungserinnerung.pdf | rental | 1.00 | 1.00 | 1.00 | 1.00 | – | – | 0 | – |
