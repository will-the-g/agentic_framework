# The design briefs of the conditions

A brief says what a condition is and what it is for. The editor of a condition
gets its brief, the definitions of the tools it is offered, the instruction block
as it is now, the list of the changes that are allowed, and the transcripts of the
train trials of its condition that went wrong. It gets nothing else: not the
kernel, not the instruction block of another condition, and not a transcript of
another condition.

## N, the baseline

The condition keeps nothing. The model has the tools of the world and the submit
tool, and the history of its own turns, and nothing else. It is the condition the
study measures the others against, and its instruction block is the smallest of
the six.

What the condition is for: the share of the tasks a model solves when it has to
keep everything in its own head. A change to the block may not make the task
easier to solve than it is for the other conditions: the block is the baseline
of the comparison.

## T, the notes

The condition keeps a list of what is left to do and a list of notes, both in
tools the model calls, and both are shown to it at the start of every turn. The
tools are `write_todos` (it replaces the list) and `append_note` (it adds one
line).

What the condition is for: the share of the tasks a model solves when it writes
down what it has read. The block may say what belongs in a note and how the
notes are read, and it may give the shape of a good note, but it may not give a
rule that only the model of this world could follow.

## P, the notes with the discipline of the kernel

The condition has the tools of T and the discipline of the kernel: the block asks
the model to track which value depends on which, and to update the dependents
when a value changes.

What the condition is for: the share of the tasks a model solves when it is told
to keep the dependencies of its notes straight. The block may say what a
dependency is and how to keep it, and it may show the shape of a note that holds
a dependency, but it may not change the tools of the condition.

## S, the same state without the kernel

The condition has the same tools as K and the same state, but the state is
written by a short implementation that does not validate, does not refuse and
does not explain: the model is told what it wrote and nothing else.

What the condition is for: the share of the tasks a model solves when the state
is there but nothing polices it. The block may say what the state is for and
what belongs in it, and it may say how the reply of the tool is to be read, but
it may not say what the kernel would have refused.

## The changes that are allowed

- The instruction block of the condition.
- The descriptions and the examples of the tools the condition is offered.
- The wording and the format of what the condition renders.
- The text of an error and of a retry.
- A defect of the kernel that a train failure shows, fixed with a test, and
  carried over to S and K- when they share the code.

## The changes that are not allowed

- The content of a task and the behaviour of the tools of the world.
- A hint that names a task, a template or a fact of a task.
- The sealed sets.
- A change of the shape of the schema once the shape of the tool is decided.
- The graders and the scoring.
