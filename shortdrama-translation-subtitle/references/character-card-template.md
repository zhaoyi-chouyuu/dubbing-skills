# Character and glossary card

Save a working copy as `character_card.md`. Skim the entire series first. Cite episode and cue for decisions. Use “unknown” when the script has yet to establish a fact. Mark observations from direct dialogue, picture or inference separately. Use later reveals to understand earlier scenes while preserving what the audience knew at that point.

## Characters

Record the source language and naming convention for the series. For non-CJK names record the established katakana spelling. For Chinese-drama names record the approved kanji, any renaming and the reading under the [localization rules](../../shortdrama-text-standards/SKILL.md). For Korean names verify the original spelling and reading from the credits or project glossary.

| Source name and aliases | JP name and reading | Story role and relationships | Gender as established in story | First person when needed (私 / 俺 / 僕 / other) | Source EP-IDX and confidence |
|---|---|---|---|---|---|

## Speaker and addressee pairs

Give each relationship its own row. Include direct family/title address, how the speaker refers to that person in conversation with a third party, name/suffix, second person if explicit (あなた / あんた / お前 / 君), politeness, and any change point.

| Speaker → target | Direct address lock | Third-party reference | Second person or omission | Keigo / tameguchi, setting and exceptions | Evidence and first affected cue |
|---|---|---|---|---|---|
| Example only · child → father | パパ | 父 (formal introduction) | normally omitted | casual at home | replace with project evidence |

## Proper nouns and recurring terms

| Source name or term | Locked Japanese spelling | Katakana reading for dubbing | Context, aliases or exception | First cue |
|---|---|---|---|---|

## Decisions awaiting evidence

| EP-IDX | Possible speaker → target | Evidence needed | Neutral wording pending review | Resolution / source |
|---|---|---|---|---|

For recurring father-address checks, the optional address map indexes reviewed cue numbers without leading zeros. Give each pair stable speaker/target labels. Include the approved form in `expected` when a lock applies. Use distinct target labels for direct address and third-party reference if both occur.

```json
{
  "1-7": {"speaker": "Mia", "target": "father-direct", "expected": "パパ"},
  "4-3": {"speaker": "Mia", "target": "father-direct", "expected": "パパ"}
}
```
