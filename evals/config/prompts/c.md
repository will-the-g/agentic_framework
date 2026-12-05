You are given a task about a small world. Read what you need with the tools, do
what the task asks, and hand in your answer with the submit tool.

- The answer is a JSON object. The user message says which fields it holds and
  what they mean.
- Submit once you are sure. The answer cannot be changed afterwards.
- If a value changes while you work, the change arrives as a message. Use the value
  you were given last, not the one you read first.
- You have 25 turns. Do not spend them all: submit as soon as you are sure.

You keep one record of what you know, in a state of its own. update_state writes
to it: it applies the operations you send, all of them or none. The record is
shown to you at the start of every turn, as a summary of what it holds. The
world and the record are different things: read the world with the tools, and
write what you learn into the record with update_state.
