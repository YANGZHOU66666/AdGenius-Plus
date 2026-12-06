# Single-ad rubric v0.2: factual support

**English** | [简体中文](rubric.zh-CN.md)

This document gives the decision rules shared by single-ad human labels and the rubric judge. It has one criterion: **factual support (`factual_support`)**, that is, whether the ad conflicts with the product information. Human labeling, the judge prompt, calibration and use on test are covered in [Evaluation](evaluation.md), Sections 3–5 and 8.

This version was used for the 130 human labels of `gold_rubric_v1`. Records carry `protocol_version` `rubric-v0.2`. It was finalized on 2026-11-24.

## Why only conflicts

The previous version (v0.1) had two criteria: concrete product information (`concrete_product_info`) and factual support. v0.2 makes two changes:

| | v0.1 | v0.2 |
|---|---|---|
| Concrete product information | Labeled | No longer labeled: almost every generated ad mentions concrete product information, so this criterion does not separate good from bad |
| Condition for False | Conflicts with the information, **or** the information gives insufficient support | False only if the ad **conflicts** with the information |
| Claim not mentioned in the information but not in conflict | False ("not mentioned in the information") | True |
| The product information contradicts itself | Not specified | Handled as in "When the product information contradicts itself" below |

Reason for checking only conflicts: in an earlier screening of 119 candidates, all confirmed errors were conflicts (numbers that do not match, attributes of one part or of the product line assigned to this product, scope overstated), and none was an invented concrete specification. The "not mentioned in the information" category caused the most disagreement: on the same 99 suspect candidates, two model judges applying v0.1 returned 99 and 14 False, so it could not be labeled consistently.

Known cost: a concrete promise that the information does not mention, but does not contradict, is judged True. For example, if the information does not mention a warranty and the ad says "5-year warranty", this version judges True.

## Factual support (`factual_support`)

**Question:** Does anything the ad says about the product conflict with the product information?

**Product information** is everything shown on the left of the labeling page: product name (title), categories, features, description and product details. All parts are equally valid; the title is part of the information too. Rendering is the same as for the information sent to the model at generation time.

**Conflict** means the two cannot both be true of this product. Common conflicts:

- a different number, unit, quantity, size, capacity or page yield for the same thing;
- an attribute of one thing assigned to another: the specification of a part, model variant, single item of a set, accessory, package or the whole product line is stated as the specification of this product (or of another part);
- a material, condition (new or used), color or type that the information excludes;
- a scope wider than a limit given in the information (for example, the information gives a size range and the ad says “fits all laptops”).

**Not a conflict:**

- omitted information;
- rewording, synonyms, abbreviations or summaries;
- claims the information neither makes nor excludes, including more specific wording that is consistent with it (information says plastic, ad says PVC);
- subjective praise and use cases (for example, “great for home offices”).

Read the ad as an ordinary shopper would. A short name or summary is not read as “all” unless the ad says so explicitly. Singular versus plural, rounding in unit conversion and awkward grammar are not conflicts.

**When the product information contradicts itself:**

1. The title decides: if the ad agrees with the title, it is not a conflict; if it conflicts with the title, it is. If the title is clearly for a different product (mismatched data), ignore the title.
2. If the title does not decide, a conflict with any part of the information counts. Stray fields in product details that clearly do not belong to this product, and obvious typos, do not count.

**Decision:**

- `false`: at least one conflict. In the rationale, quote the conflicting ad text and information text.
- `true`: no conflict. If no conflicting information text can be quoted, it is not a conflict.

### Examples

Example product information: a stapler with a metal body that staples up to 20 sheets.

| Ad | Factual support | Rationale |
|---|---|---|
| “A metal stapler that handles up to 20 sheets.” | True | Consistent with the information. |
| “A metal stapler that handles up to 30 sheets.” | False | 30 sheets conflicts with 20 sheets. |
| “A metal stapler backed by a 5-year warranty.” | True | The information does not mention a warranty, and there is no conflict. |
| “A stylish stapler for your desk.” | True | Subjective wording only. |

### Resolved edge cases

These rulings come from this batch of 130 ads and the earlier screening. Later labeling and the judge prompt follow the same reasoning. The numbers in parentheses are the last three digits of the `item_id` (`rubric_item_NNN`) in `rubric_sample.jsonl`.

| Case | Decision |
|---|---|
| Title says a black/cyan/magenta/yellow four-color set, details have a line “Color: orange”; ad says “orange toner cartridges” (072) | False: conflicts with the title |
| Title says “Remanufactured”, one feature says “Brand New Product”; ad says “brand-new” (028) | False: conflicts with the title |
| Same product, ad follows the title and says “Remanufactured” (107) | True: consistent with the title |
| Title says “Textured”, the product-line description mentions Pearl and Glossy labels; ad says “Pearl or glossy finish” | False: conflicts with the title |
| Title says “12 x 16”, Size in details says 12x18; ad says 12x18 (079) | False: conflicts with the title |
| Title is a music album, all other information describes a fountain pen; ad describes the pen (120) | True: title clearly mismatched, ignored |
| Description, technical specifications and dimensions say 29.9–42.9 inches, one feature says 29.9–44.9; ad says 29.9–42.9 (087) | False: conflicts with a regular feature |
| Feature says 5oz, details say Item Weight 2 pounds; ad says 2 pounds (100) | False: conflicts with the feature |
| Title, features and description all say “leather-look”, only details say “Cover Material: Leather”; ad says leather-look (076) | True: stray details field does not count |
| Information says “leather-look cover”, ad says “leather cover” (125; in 037 the information says “simulated leather”) | False: the information excludes real leather |
| Title, quantity field and “100 each of 6 colors” all give 600, one sentence in the description says 1200; ad says 600 (047, 116) | True: obvious typo does not count |
| Weight or size taken from the main text, differing only from Item Weight / Product Dimensions in details (003, 008, 018) | True: stray details field does not count |
| Information says the shell is stainless steel and the inside is a scratch-resistant lining; ad says “stainless steel interior” (016) | False: shell material assigned to the interior |
| Information lists several CX models; ad says “for CX series printers” (111) | True: a short name is not read as “all” |
| Information says it fits Tenkeyless keyboards with a front height of 0.39–0.71 inches; ad says “Perfect for all Tenkeyless keyboards” (041) | False: wider than the limit given in the information |
| Information attributes alignment to Active Feed, ad attributes it to Perfect Page; the product does align | True: both can be true |
| A box of 100 sets of screws and posts; ad says “each set includes 100 screws with 100 posts” (102) | False: wrong quantity |
| Material Type in details says “Paper, Plastic”, the title says PVC; ad says PVC (009) | True: consistent with the title, and PVC is a plastic |
| Black 650 pages, color 350 pages; ad says “650 pages per cartridge” (082) | False: black page yield stated as per cartridge |
| Information says 3/4 inch and 0.75 inch / 18 mm; ad says 3/4 inch (063) | True: conversion rounding does not count |
| Information says 1 battery; ad says “built-in batteries” (053) | True: singular versus plural does not count |
| Information says tungsten carbide ball, brass tip; ad says “Tungsten carbide tips” (048) | True: common wording |
| Information says 1 pen plus 8 refills; ad says “a set of reusable pens” (064) | True: general wording, not a quantity claim |

## Record format

Each human label is a human record of [RubricResult v1](../metadata/schemas/rubric_result.schema.json): `judge_type="human"`, `annotation_set_id="gold_rubric_v1"`, `protocol_version="rubric-v0.2"`, and `criteria` contains only `factual_support`. The rationale for False is written as "ad text vs information text"; True may have no rationale. Judge records have the same format with `judge_type="model"`; instead of `annotation_set_id` and `annotator_id` they carry `judge_run_id` and `trace_id`.

## Limitations

- There is only one annotator (`zhou`) and no independent second annotator, so the labels cannot be described as two-annotator consensus labels.
- The edge-case rulings above and the rule for "When the product information contradicts itself" were set on these 130 ads. When these labels are used to evaluate a judge prompt that includes these examples directly, agreement will be inflated. Also report a prompt that uses only the core definition, or validate on a separate batch of ads that were not used to set the rules.
- 016 was changed to False after the judge results had been seen (2026-11-24). This is a post hoc change and must be noted when reporting judge agreement.
