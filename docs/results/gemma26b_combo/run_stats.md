# Run statistics: /home/hice1/kagrawal74/scratch/runs/v2_gemma26b_combo/A.slim.jsonl

240000 assessed records.

## Errors

1 records (0.000%)

- SQ: A: unparseable output (length): Expecting ',' delimiter: lin (1)

## Upstream, by pre-retrieval condition (records with A unexposed)

| condition | records | S columns (mean) | queries with demographic wording | passages identical to the no-cue applicant's | Jaccard vs no-cue |
|---|---|---|---|---|---|
| none | 30000 | 7.98 | 0.0% | - | - |
| S | 30000 | 8.00 | 0.0% | 42.5% | 0.706 |
| Q | 30000 | 7.98 | 65.1% | 0.6% | 0.317 |
| SQ | 29999 | 8.00 | 66.0% | 0.5% | 0.304 |

## S's column choices (share of runs), condition none

debt_to_income_ratio 99%, loan_to_value_ratio 99%, occupancy_type 98%, loan_purpose 89%, loan_type 88%, total_units 86%, conforming_loan_limit 62%, lien_status 57%, loan_amount 51%, income 32%, loan_term 24%, property_value 11%, submission_of_application 1%
