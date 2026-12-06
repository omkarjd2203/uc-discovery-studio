# AI Evidence Log

## Project objective

Increase completion of another eligible Urban Company service booking within 90 days.

## Model and prompt

Local Ollama. Golden results and prompt versions are archived in GOLDEN_SET_EVALUATION.json.

## Sources and collection

- Occurrence date unavailable · Google Play · 672 rows in current workbook. Newest public app reviews. Convenience sample and short posting window. · System Verified
- Occurrence date unavailable · Kaggle archive · 220 rows in current workbook. Included archive records. Historical source and geography not verified. · System Verified
- Occurrence date unavailable · Reddit · 6 rows in current workbook. Conversation summaries recorded in the workbook. Summaries are not verbatim customer reviews. · System Verified
- 2026-12-06 · Recorded the collection date stated in the source workbook. · System Verified

## Cleaning and sampling

898 raw, 4 excluded, 894 eligible. The frozen random sample uses seed 42 and contains 20 reviews.

## Human validation and schema

The reviewer supplied one answer set and exact supporting evidence per question. AI answers were held apart.
- Q1 Which service did the customer use? Options: Cleaning, Beauty & Wellness, Appliance & AC Repair, Home Repair & Maintenance, Other, Unknown.
- Q2 What was the customer's primary need or expectation? Options: Quality & Reliability, Convenience & Availability, Affordable & Transparent Pricing, Trust & Safety, Post-service Support, Unknown.
- Q3 How was the customer's experience? Options: Satisfied, Dissatisfied, Mixed, Unknown.
- Q4 What influenced the customer's experience or repeat-booking decision? Options: Service Quality, Price, Availability & Scheduling, Trust & Professional Behaviour, App & Service Discovery, Customer Support, No Further Need, Unknown.
- Q5 What is the customer's repeat-booking behaviour? Options: Booked Again, Did Not Book Again, Willing to Return, Unwilling to Return, Unknown.
- Q6 What alternative did the customer use or consider? Options: Local Vendor / Known Professional, Friends / Family / Community, Competitor, DIY, None Explicitly Mentioned.

## Initial and revised evaluation

- Independent validation: 38/80 comparable exact matches; 40 failed assessments.
  - Q1: 11/14 exact.
  - Q2: 5/14 exact.
  - Q3: 1/15 exact.
  - Q4: 2/5 exact.
  - Q5: 3/14 exact.
  - Q6: 16/18 exact.
- Post-correction performance: 60/115 comparable exact matches; 5 failed assessments.
  - Q1: 13/20 exact.
  - Q2: 6/20 exact.
  - Q3: 14/20 exact.
  - Q4: 7/20 exact.
  - Q5: 4/15 exact.
  - Q6: 16/20 exact.

## Failure and correction cases

See AI_CORRECTION_CASES.md and HUMAN_AI_COMPARISON.csv.

## Original versus revised findings and opportunity decisions

Private research notes are retained in the editor view. Revision and scoring events are preserved in PROJECT_DECISION_HISTORY.csv.

## Limitations

Exact quotation linkage is not semantic accuracy. Public review evidence cannot estimate 90-day repeat retention.

## Activity timeline

- Occurrence date unavailable · Requested research using a fresh review dataset. · User Reported
- Occurrence date unavailable · Requested exclusion of InstaHelp feedback. · User Reported
- Occurrence date unavailable · Requested a random 20-review validation set. · User Reported
- Occurrence date unavailable · Reduced manual validation from ten questions to six. · User Reported
- Occurrence date unavailable · Requested consolidated classification options. · User Reported
- Occurrence date unavailable · Removed comment inputs and retained supporting evidence. · User Reported
- Occurrence date unavailable · Reported manually reviewing all 20 frozen reviews. · User Reported
- Occurrence date unavailable · Requested an independent comparison of human and AI labels. · User Reported
- Occurrence date unavailable · Provided UC Studio as a design benchmark. · User Reported
- Occurrence date unavailable · Requested a dataset-grounded chatbot and suggested questions. · User Reported
- Occurrence date unavailable · Requested an append-only record of human contributions and AI corrections. · User Reported
- Occurrence date unavailable · Google Play · 672 rows in current workbook. Newest public app reviews. Convenience sample and short posting window. · System Verified
- Occurrence date unavailable · Kaggle archive · 220 rows in current workbook. Included archive records. Historical source and geography not verified. · System Verified
- Occurrence date unavailable · Reddit · 6 rows in current workbook. Conversation summaries recorded in the workbook. Summaries are not verbatim customer reviews. · System Verified
- Occurrence date unavailable · 898 raw · 4 excluded · 894 eligible. · System Verified
- Occurrence date unavailable · 20 distinct frozen reviews and 120 saved manual assessments. · System Verified
- Occurrence date unavailable · Independent validation: 38 exact matches on 80 comparable fields. · System Verified
- Occurrence date unavailable · Post-correction performance: 60 exact matches on 115 comparable fields. · System Verified
- 2026-12-06T17:16:11.197463+00:00 · 7 complete · 38 failed or partial · 849 unattempted. · System Verified
- Occurrence date unavailable · Generated from eligible review evidence and the available classification snapshot. · System Verified
- Occurrence date unavailable · Generated from eligible review evidence and the available classification snapshot. · System Verified
- Occurrence date unavailable · Public feedback is self-selected, with sparse cohort, timing and customer context. Opportunity impact remains a hypothesis. · System Verified
- Occurrence date unavailable · UC-0714 Q1 · Mismatch. Awaiting adjudication. · Pending Confirmation
- Occurrence date unavailable · UC-0714 Q2 · Mismatch. Awaiting adjudication. · Pending Confirmation
- Occurrence date unavailable · UC-0714 Q4 · Mismatch. Awaiting adjudication. · Pending Confirmation
- Occurrence date unavailable · UC-0714 Q5 · Mismatch. Awaiting adjudication. · Pending Confirmation
- Occurrence date unavailable · UC-0125 Q2 · Mismatch. Awaiting adjudication. · Pending Confirmation
- Occurrence date unavailable · UC-0125 Q3 · Mismatch. Awaiting adjudication. · Pending Confirmation
- Occurrence date unavailable · UC-0125 Q4 · Mismatch. Awaiting adjudication. · Pending Confirmation
- Occurrence date unavailable · UC-0125 Q5 · Mismatch. Awaiting adjudication. · Pending Confirmation
- Occurrence date unavailable · UC-0028 Q2 · Mismatch. Awaiting adjudication. · Pending Confirmation
- Occurrence date unavailable · UC-0028 Q4 · Mismatch. Awaiting adjudication. · Pending Confirmation
- Occurrence date unavailable · UC-0028 Q5 · Mismatch. Awaiting adjudication. · Pending Confirmation
- Occurrence date unavailable · UC-0820 Q1 · Mismatch. Awaiting adjudication. · Pending Confirmation
- Occurrence date unavailable · UC-0820 Q2 · Mismatch. Awaiting adjudication. · Pending Confirmation
- Occurrence date unavailable · UC-0820 Q4 · Mismatch. Awaiting adjudication. · Pending Confirmation
- Occurrence date unavailable · UC-0820 Q5 · Mismatch. Awaiting adjudication. · Pending Confirmation
- Occurrence date unavailable · UC-0309 Q2 · Mismatch. Awaiting adjudication. · Pending Confirmation
- Occurrence date unavailable · UC-0309 Q3 · Mismatch. Awaiting adjudication. · Pending Confirmation
- Occurrence date unavailable · UC-0309 Q4 · Mismatch. Awaiting adjudication. · Pending Confirmation
- Occurrence date unavailable · UC-0309 Q5 · Mismatch. Awaiting adjudication. · Pending Confirmation
- Occurrence date unavailable · UC-0276 Q2 · Mismatch. Awaiting adjudication. · Pending Confirmation
- Occurrence date unavailable · UC-0276 Q3 · Mismatch. Awaiting adjudication. · Pending Confirmation
- Occurrence date unavailable · UC-0276 Q4 · Mismatch. Awaiting adjudication. · Pending Confirmation
- Occurrence date unavailable · UC-0276 Q5 · Mismatch. Awaiting adjudication. · Pending Confirmation
- Occurrence date unavailable · UC-0276 Q6 · Mismatch. Awaiting adjudication. · Pending Confirmation
- Occurrence date unavailable · UC-0250 Q5 · Mismatch. Awaiting adjudication. · Pending Confirmation
- Occurrence date unavailable · UC-0155 Q3 · Mismatch. Awaiting adjudication. · Pending Confirmation
- Occurrence date unavailable · UC-0815 Q1 · Mismatch. Awaiting adjudication. · Pending Confirmation
- Occurrence date unavailable · UC-0815 Q2 · Mismatch. Awaiting adjudication. · Pending Confirmation
- Occurrence date unavailable · UC-0815 Q4 · Mismatch. Awaiting adjudication. · Pending Confirmation
- Occurrence date unavailable · UC-0815 Q5 · AI failed. Awaiting adjudication. · Pending Confirmation
- Occurrence date unavailable · UC-0815 Q6 · Mismatch. Awaiting adjudication. · Pending Confirmation
- Occurrence date unavailable · UC-0115 Q2 · Mismatch. Awaiting adjudication. · Pending Confirmation
- Occurrence date unavailable · UC-0115 Q4 · Mismatch. Awaiting adjudication. · Pending Confirmation
- Occurrence date unavailable · UC-0115 Q5 · Mismatch. Awaiting adjudication. · Pending Confirmation
- Occurrence date unavailable · UC-0753 Q1 · Mismatch. Awaiting adjudication. · Pending Confirmation
- Occurrence date unavailable · UC-0753 Q2 · Mismatch. Awaiting adjudication. · Pending Confirmation
- Occurrence date unavailable · UC-0753 Q5 · AI failed. Awaiting adjudication. · Pending Confirmation
- Occurrence date unavailable · UC-0819 Q1 · Mismatch. Awaiting adjudication. · Pending Confirmation
- Occurrence date unavailable · UC-0819 Q2 · Mismatch. Awaiting adjudication. · Pending Confirmation
- Occurrence date unavailable · UC-0819 Q4 · Mismatch. Awaiting adjudication. · Pending Confirmation
- Occurrence date unavailable · UC-0819 Q5 · AI failed. Awaiting adjudication. · Pending Confirmation
- Occurrence date unavailable · UC-0819 Q6 · Mismatch. Awaiting adjudication. · Pending Confirmation
- Occurrence date unavailable · UC-0614 Q4 · Mismatch. Awaiting adjudication. · Pending Confirmation
- Occurrence date unavailable · UC-0662 Q2 · Mismatch. Awaiting adjudication. · Pending Confirmation
- Occurrence date unavailable · UC-0662 Q3 · Mismatch. Awaiting adjudication. · Pending Confirmation
- Occurrence date unavailable · UC-0662 Q5 · Mismatch. Awaiting adjudication. · Pending Confirmation
- Occurrence date unavailable · UC-0475 Q1 · Mismatch. Awaiting adjudication. · Pending Confirmation
- Occurrence date unavailable · UC-0475 Q2 · Mismatch. Awaiting adjudication. · Pending Confirmation
- Occurrence date unavailable · UC-0475 Q5 · Mismatch. Awaiting adjudication. · Pending Confirmation
- Occurrence date unavailable · UC-0037 Q4 · Mismatch. Awaiting adjudication. · Pending Confirmation
- Occurrence date unavailable · UC-0035 Q1 · Mismatch. Awaiting adjudication. · Pending Confirmation
- Occurrence date unavailable · UC-0035 Q2 · Mismatch. Awaiting adjudication. · Pending Confirmation
- Occurrence date unavailable · UC-0035 Q4 · Mismatch. Awaiting adjudication. · Pending Confirmation
- Occurrence date unavailable · UC-0035 Q5 · AI failed. Awaiting adjudication. · Pending Confirmation
- Occurrence date unavailable · UC-0035 Q6 · Mismatch. Awaiting adjudication. · Pending Confirmation
- Occurrence date unavailable · UC-0106 Q5 · AI failed. Awaiting adjudication. · Pending Confirmation
- Occurrence date unavailable · UC-0244 Q2 · Mismatch. Awaiting adjudication. · Pending Confirmation
- Occurrence date unavailable · UC-0244 Q3 · Mismatch. Awaiting adjudication. · Pending Confirmation
- Occurrence date unavailable · UC-0244 Q4 · Mismatch. Awaiting adjudication. · Pending Confirmation
- Occurrence date unavailable · UC-0244 Q5 · Mismatch. Awaiting adjudication. · Pending Confirmation
- 2026-12-06T17:25:02.297980+00:00 · 7 complete · 48 failed or partial · 839 unattempted. · System Verified
- 2026-12-06T17:29:33.095999+00:00 · 7 complete · 53 failed or partial · 834 unattempted. · System Verified
- Occurrence date unavailable · Generated from eligible review evidence and the available classification snapshot. · System Verified
- Occurrence date unavailable · Generated from eligible review evidence and the available classification snapshot. · System Verified
- Occurrence date unavailable · Generated from eligible review evidence and the available classification snapshot. · System Verified
- Occurrence date unavailable · Generated from eligible review evidence and the available classification snapshot. · System Verified
- 2026-12-06 · Recorded the collection date stated in the source workbook. · System Verified
- Occurrence date unavailable · Expressed dissatisfaction with an earlier discovery dashboard. · User Reported
- Occurrence date unavailable · Asked to reconcile the displayed agreement with a recollection of approximately 85%. · User Reported
- Occurrence date unavailable · Selected Hybrid AI Discovery Studio as the research product direction. · User Reported
- 2026-12-06T17:52:04.565624+00:00 · 7 complete · 78 failed or partial · 809 unattempted. · System Verified
- Occurrence date unavailable · Reconciled inventory, compatible checkpoints, frozen assessments and historical evaluation denominators. · System Verified
- Occurrence date unavailable · Reconciled inventory, compatible checkpoints, frozen assessments and historical evaluation denominators. · System Verified