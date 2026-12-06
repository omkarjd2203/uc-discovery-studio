# AI correction cases

These examples compare recorded human and AI labels. An unresolved disagreement is not an adjudication.

## UC-0125 · Q3 · Missed positive experience
- Human: ["Satisfied"]
- AI: ["Unknown"]
- Interpretation: The first sentence explicitly praises the professional. Preserve Satisfied when the customer describes the service positively.

## UC-0028 · Q5 · Human label needs adjudication
- Human: ["Unwilling to Return"]
- AI: ["Unknown"]
- Interpretation: The complaint explains dissatisfaction but makes no statement about returning. Keep Unknown unless an explicit return decision is present. The human answer is preserved.

## UC-0115 · Q3 · Missed negative experience
- Human: ["Dissatisfied"]
- AI: ["Unknown"]
- Interpretation: The review directly criticises the company and lack of support. Dissatisfied is supported without using the star rating.
