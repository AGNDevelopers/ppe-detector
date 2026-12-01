# PPE Check: site test report

Fill in one copy per site and learning period. Testers fill in every section except the
gate decision, which only a Main Developer signs (see the
[playbook](../PPE_TESTING_AND_TRAINING_PLAYBOOK.md), §5).

Save a copy as `datasets\<site>-<yyyymm>\SITE_TEST_REPORT.md`, next to that site's
footage. Don't commit filled-in reports.

---

## Site details

| Field | Value |
|---|---|
| **Site name** | |
| **Camera ID / model** | (NX Witness camera id / make and model) |
| **Camera height and angle** | (e.g. 4 m, looking down ~30°) |
| **Typical worker size** | (share of picture height where they work, e.g. 1/5) |
| **Required gear at this site** | (hard hat, vest, ... as agreed with the client) |
| **Local PPE look** | (vest colours and stripes, hat colours, raincoats, ...) |
| **Dates covered** | |
| **Reviewer name** | |

**Tuning / holdout split** (playbook §2.4). Write this down **before** anyone tunes, and
don't change it afterwards.

| Set | Days |
|---|---|
| Tuning days | |
| Holdout days | |

---

## Daily review log

One row for every alert ("missing gear") and for every violation you saw that was **not**
alerted.

**Cause**, pick one: Real violation / Gear hidden by pose / Gear too small / Wrong worker
matched / Look-alike (orange shirt, white cap) / Night-IR / Weather / Other (explain).

| Date & time | Camera | Alert or missed? | Item | Real or false? | Cause | Clip / frame saved? | Notes |
|---|---|---|---|---|---|---|---|
| | | | | | | | |
| | | | | | | | |

---

## Stress-test matrix coverage (playbook §3)

| # | Condition | Clip / frames saved (file names) | Result |
|---|---|---|---|
| 1 | Orange vest with lime stripes | | |
| 2 | Plain orange / yellow clothes | | |
| 3 | White hard hat | | |
| 4 | White cap / towel | | |
| 5 | Bent-over / crouching | | |
| 6 | Far / small workers | | |
| 7 | Groups standing close | | |
| 9 | Noon sun / glare | | |
| 10 | Rain / raincoats | | |
| 11 | Night / IR | | |

---

## Evaluation runs

| Run folder (`outputs\eval\...`) | Data set | Model | Zoom | Hard hat AP50 | Vest AP50 | Person AP50 | Notes |
|---|---|---|---|---|---|---|---|
| | | | | | | | |

---

## Main Developer handoff

What the testers suggest changing, and why (with run folders as evidence):

-

## Gate decision (Main Developer only)

- [ ] Merge gate (playbook §4.5) passed. Evidence linked above.
- Decision: approve / request changes / drop  ·  Name: ________  ·  Date: ________
