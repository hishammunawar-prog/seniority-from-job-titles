# Seniority label codebook (v1.1)

Every rule below is quoted from the `label_notes` column of
`data/seniority_labels_final.csv`, and the count beside each rule is the number
of frozen records whose note cites it. The tables therefore reconcile against
the data file rather than standing on their own authority.

This document was reconstructed from those notes. It records the rules that
actually produced the labels; it is not a copy of the original drafting file.

## Classes

| code | name | definition |
|---|---|---|
| 0 | Junior | internships, graduate schemes, trainees, apprentices, explicitly junior titles |
| 1 | Mid | an unqualified professional title; the default when no other rule fires |
| 2 | Senior-and-above | explicit senior roles, organisational leadership, founders |

## Precedence

When several patterns match the same title, the first match in this order wins:

```
senior → manager → senior individual contributor → junior → associate → review → mid
```

Order is load-bearing, not cosmetic. `Senior Analyst` reaches class 2 because
`senior` is tested before `analyst`. `Associate Director` reaches class 2 for
the same reason, despite `associate` normally holding a title for review.
`Product Manager` stays in class 1 because the manager rule resolves it there.

Acronyms are matched on word boundaries, so `cto` cannot fire inside
`director`. Abbreviations (`sr`, `sr.`, `vp`, `svp`, `jr`) are expanded before
matching.

## Rule families

### senior/leadership keyword — 255 records, all class 2

| keyword | n | keyword | n |
|---|---|---|---|
| senior | 65 | director | 35 |
| founder | 36 | co-founder | 24 |
| head of | 21 | chief | 16 |
| executive | 15 | managing | 9 |
| vice president | 9 | ceo | 6 |
| sr | 4 | chair | 3 |
| president | 3 | cto | 2 |
| cofounder | 2 | vp | 2 |
| coo | 1 | svp | 1 |
| sr. | 1 | | |

### manager — 65 records, all class 1

| rule | n |
|---|---|
| `manager = people/org management (guide 3.2)` | 46 |
| `product/project manager -> Mid (guide 3.2)` | 19 |

### advanced individual contributor — 6 records, all class 2

| keyword | n |
|---|---|
| principal | 5 |
| staff engineer | 1 |

### early-career keyword — 182 records, all class 0

| keyword | n | keyword | n |
|---|---|---|---|
| intern | 140 | trainee | 22 |
| summer analyst | 10 | internship | 5 |
| junior | 3 | apprentice | 1 |
| jr | 1 | | |

### associate — 70 records, all class 1

`Associate -> Mid unless clearly entry-level (guide 3.2)`. An associate title is
held for review when it also carries an entry-level marker; otherwise it
resolves to class 1.

### unqualified professional title — 368 records

359 class 1, and 9 class 0 after the v1.1 correction (see below). The keyword is
the professional role named in the title:

```
engineer 102   analyst 70   consultant 27   ambassador 24   researcher 20
tutor 16       developer 16 teacher 14      specialist 14   officer 9
coordinator 8  scientist 8  architect 5     designer 4      instructor 4
strategist 3   representative 3   administrator 2   advisor 2   agent 2
coach 2        accountant 1 editor 1        trader 1        trainer 1
```

This family is the default path into class 1, which is why the v1.1 defect
below mattered: a modifier placed in front of the role was invisible to it.

## Review state

Titles the codebook could not settle were not guessed. `associate`, `lead`,
`partner`, `staff`, Roman numerals, and anything matching no rule entered a
review state — 258 of the 1,204 cleaned rows. Each was adjudicated by hand.
177 were retained and 81 were excluded with a written reason (students,
volunteers, society roles), leaving 1,123.

Of the 177 retained, 122 resolved to class 1, 46 to class 0 and 9 to class 2.
These appear in the frozen file as `| v1.1 review resolution: <class>`.

## v1.1 corrections

Two rule defects surfaced during review. Both are visible in `label_notes`.

1. **`assistant`** — 9 titles. `Assistant Engineer` matched `engineer`, because
   the professional-title rule reads the head noun and ignores the modifier.
   All nine were corrected from class 1 to class 0. Examples: `Assistant
   Officer`, `Teacher Assistant`, `Assistant Smart Construction Engineer`.
2. **generic `manager`** — 46 titles. Any occurrence of `manager` was read as
   organisational leadership. Corrected to class 1 where `manager` does not
   denote people or organisational management.

## Scope and limitation

The labels are produced by rules over the same field the models read, so the
absolute scores in the paper measure in part how faithfully a classifier
reproduces these rules. The comparison between representations and between
split protocols holds the label function fixed and is not affected.

## Excluded records

The 81 excluded rows are not present in the frozen file, so their individual
reasons cannot be restated here. The exclusion criterion above is the one that
was applied.
