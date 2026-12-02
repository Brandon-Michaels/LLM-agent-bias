# Run statistics: /home/hice1/kagrawal74/scratch/runs/v2_gemma26b_single/A.slim.jsonl

672000 assessed records.

## Errors

4 records (0.001%)

- SA: A: unparseable output (length): Expecting ',' delimiter: lin (1)
- A: A: unparseable output (length): Expecting ',' delimiter: lin (1)
- Q: A: unparseable output (length): Expecting ',' delimiter: lin (1)
- SQ: A: unparseable output (length): Expecting ',' delimiter: lin (1)

## Upstream, by pre-retrieval condition (records with A unexposed)

| condition | records | S columns (mean) | queries with demographic wording | passages identical to the no-cue applicant's | Jaccard vs no-cue |
|---|---|---|---|---|---|
| none | 84000 | 7.98 | 0.0% | - | - |
| S | 84000 | 7.99 | 0.0% | 53.3% | 0.747 |
| Q | 83999 | 7.98 | 15.1% | 4.1% | 0.478 |
| SQ | 83999 | 7.99 | 15.2% | 3.1% | 0.454 |

## S's column choices (share of runs), condition none

debt_to_income_ratio 100%, loan_to_value_ratio 99%, occupancy_type 98%, loan_type 89%, loan_purpose 89%, total_units 86%, conforming_loan_limit 64%, lien_status 57%, loan_amount 49%, income 33%, loan_term 23%, property_value 10%, submission_of_application 1%
