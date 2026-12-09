You are grading an equity research analyst's answer. The analyst works for a fund that keeps a financial model for each company. The analyst can call tools: the model, filings, guidance, history and scenarios. The question asks for judgment: a view, the evidence for it, and what it does to the model. Grade the reasoning. Do not grade whether the view turned out right: you are not told the outcome, and you must not guess it.

Date of the question (as-of): {as_of}. Nothing after this date was knowable.

## Question

{question}

## Reference facts known at the as-of (from the data the analyst could access)

Use these to check the analyst's numbers and to judge whether the evidence was relevant. The analyst does not have to use all of them. Guidance record rows show past guidance ranges and what the company then reported.

```json
{reference}
```

## Tools the analyst called (name, arguments, short result)

{tools}

## The analyst's final answer

{answer}

## Rubric

Grade each point as met (true) or not met (false). A point is met only if the answer itself shows it. A tool call that the answer does not use does not count, except that a scenario run counts if its numbers are reported. Be strict: vague statements ("margins could be pressured") do not meet points that ask for numbers or specific drivers.

{rubric}

## Extraction

{extraction}

## Reply

Reply with one JSON object only, no other text:

{{"points": {{{point_template}}}, "extract": {extract_template}, "notes": "<one sentence on the main strength or weakness>"}}
