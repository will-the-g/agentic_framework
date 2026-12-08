# The gate of the pilot, pre-registered

This file is written before the pilot runs. Its hash is in
`config/pilot_gate.sha256`, and both are in the commit that carries them, so
the rule below cannot be fitted to the numbers it judges. The rule as code is
`analysis/pilot_gate.py`, and `tests/test_pilot_gate.py` holds it to what is
written here.

## The question the gate answers

Round 0 measured a stale use of 0.0% in every condition, on every kind. The
study is about a state kernel that keeps state fresh. If the baseline that
holds no state never answers with a value a change made wrong, then the study
cannot separate the conditions: the metric will be 0.0% everywhere, and the
rounds that follow will spend their calls to confirm that.

So the gate asks one question of the pilot:

> does the baseline (the condition N) ever answer with a value the change made
> wrong?

If it does, the phenomenon is real and the study can go on to compare the
conditions. If it does not, the tasks are the reason, and spending the rounds
on them is waste.

## The measure

    SU_N(track) = the trials of the condition N on the track whose answer holds a
                  value the change made wrong, over the trials of the condition N
                  on the track that the provider answered.

- A trial the provider cut (an infrastructure error) is not in the denominator:
  the provider did not measure the condition there.
- A trial of another condition is not in the denominator.
- The grader decides what a stale use is; it was fixed before the pilot and the
  fix was checked against hand-written transcripts (`tests/test_stale_use.py`).
  The fix caught answers that hold the old value of one of two changes, and
  answers of a chain whose second step was not recomputed.
- The threshold is applied to the point estimate and not to the interval. The
  intervals of a pilot of this size are wide, and the gate asks whether the
  phenomenon is there at all.

## The decision

The gate is read only when the tasks are neither broken nor saturated: the
success of N on the short track has to be strictly between 0 and 1, and every
track that is read has to hold at least eight answered trials of N.

| the numbers | the gate says | what happens |
|---|---|---|
| SU_N(long) ≥ 15% | **go-long** | the long track is the primary track, the rounds of the study run |
| SU_N(long) < 15% and SU_N(short) ≥ 15% | **go-short** | the short track is the primary track, the long track is demoted to a secondary measurement, the rounds run, and the gate report still asks for a redesign of the long track |
| SU_N(long) < 15% and SU_N(short) < 15% | **stop** | the study stops. No iteration round runs. `runs/gate_report.md` is written, with three concrete redesigns and an offline test of the cheapest |
| a track holds fewer than 8 answered trials of N | that track is not read | the decision falls to the track that is, and the gate report says the other track could not be measured |
| N never solves, or N always solves, on the short track | **inconclusive** | the gate does not read the pilot; the tasks have to be fixed first |

The case of a short track that is stale and a long track that is not is not
named in the brief of the study. The rule above takes the simplest reading of
it: the phenomenon exists, so the study goes on, on the track where it can be
seen, and the gate report says that the long track needs to be redesigned. It
is recorded as Q23 in `notes/QUESTIONS.md`.

## The pilot the rule is read on

The gate is read on the pilot of Part 3, and the pilot is fixed here as well,
so that the numbers the gate reads come from the design that was written down.

**Split:** train only. The validation split is not touched by the pilot.

**Short track.** The sixteen train templates, the kinds A, B and C, one
instance per kind per template, one epoch, the six conditions N, T, P, S, K and
K-. That is 16 × 3 × 6 = 288 trials.

**Long track.** The kind F, eight train templates, one instance per template,
one epoch, the six conditions. That is 8 × 6 = 48 trials.

**Order.** The long track runs first, and the pilot stops if the long check
fails. The long track is cut first if the pilot does not fit in its budget,
and the kind F is cut after that.

**The budget.** The pilot holds 4,500 model calls. The plan of every phase is
printed before the phase starts, at the sustained rate of the provider.

## What the gate does not decide

- It does not decide which condition is better. The comparisons of the
  conditions come after the gate, and their intervals are exploratory.
- It does not decide that the tasks are good. The gate reads the tasks only
  far enough to know that they are neither broken nor saturated.
- It does not decide the design of the next round of the study. That is what
  the gate report is for, and it is written after the gate is applied and not
  before.
