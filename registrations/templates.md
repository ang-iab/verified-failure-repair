# Rephrased VAL templates — shown before inference

Prepared 2026-11-03T04:39:38Z. This probe has not run. The counting-range
question is unresolved; all other reviewer-response work can proceed.

| Type | Surface 1 | Surface 2 |
|---|---|---|
| object_existence | Does this image contain {entity}? | Can {entity} be seen in this image? |
| attribute_swap | Does this image contain {article}{color} {object}? | Can {article}{color} {object} be seen in this image? |
| spatial_relation | Does this image show {entity1} {relation} {entity2}? | Can {entity1} {relation} {entity2} be seen in this image? |
| negation_discourse | Is it true that {proposition}? | Is this statement correct about the image: {proposition}? |

Counting uses the owner's exact surface:
`Is the number of {plural_noun} in the image exactly {n}?`

Entity articles and lexemes come from resolved metadata, not guessed
pronunciation. Attribute modifiers remain inside the question's noun phrase;
these are questions, not corrective assertions. Negation propositions preserve
the operator's asked entity/value and affirmative/negated polarity, including
absent distractors; there is no source-fact subject substitution. Overlapping
uses a grammatical verb proposition rather than an identity lexeme map.
Each pair's two cells use the same seeded surface. Check both instantiated
surfaces against TRAIN questions before locking the probe.

VAL's 300 counting pairs have true counts 1:236, 2:33, 3:7, 4:10, 5:8, 6:1,
7:5. A false draw from 1--9 would therefore make 8/9 negative-only cues. The
owner has been asked whether to keep the requested range and disclose this,
or restrict it to 1--7. Neither choice removes the unequal numeral-frequency
prior. No question, label or frozen artifact has been changed.
