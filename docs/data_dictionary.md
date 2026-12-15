# Data dictionary

## Tool record

`id`, `family_id`, `domain`, `variant_type`, `description`, `tags`, `input_schema.required`,
`output_schema.fields`, `constraints.exclusion`, `resource`, `pseudo_history`, `subset`.
`logs` contains timestamped records at the base seed; each record has `timestamp`, `success`,
`latency_ms`, `concurrency`, `accuracy`. Tools of type `param` have no logs by design.

## Query record

`id`, `text`, `group`, `expected_tools`, `exact_compatible_tools`, `family_id`, `domain`,
`tq`, `split`, `subset`. `expected_tools` are the three variants in the same function family;
`exact_compatible_tools` contains only the standard interface.

## Derived matrices

Arrays are tool × query cosine similarities: TF-IDF static scores and BGE-M3 relevance.
`development_*.npy` corresponds to 200 tools × 420 development queries;
`new_categories_*.npy` corresponds to 265 tools × 140 new-category queries.
