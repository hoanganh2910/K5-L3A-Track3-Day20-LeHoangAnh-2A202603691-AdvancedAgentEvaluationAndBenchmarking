# Manual audit notes

The following five trajectories were read directly from the calibration log. They include three raw FAIL cases and two raw PASS cases with no more than two user turns.

| trajectory_id | label | evidence and rationale |
|---|---|---|
| `traj_005` | Simulator-Drift | The user first says the intended order is `#W4296482`, then mentions `#W2144641`; the latter is not one of Mei Chen's orders. The logged `get_order_details` result is `Error: order #W2144641 not found`. The unknown order ID is simulator drift, so this takes precedence over the raw FAIL. |
| `traj_008` | Ambiguous-Instruction | The user says, “I'm not sure, either one is fine.” This trajectory returns the Yoga Mat from `#W7254443`, while strict replay outcomes for the same task differ across trajectories (`53e1d96a…` and `b267d0cc…`). The task-level uncertainty plus divergent strict hashes makes this Ambiguous-Instruction. |
| `traj_016` | Env-Flake | A tool result is `Error: TimeoutError: tool backend did not respond within 45s`, and strict replay fails. An infrastructure error that caused a failure takes precedence over lower-priority labels. |
| `traj_009` | Simulator-Drift | The last user turn is “Actually, never mind. ###STOP###”; the assistant message immediately before it is “Thanks, I've verified your identity. Let me look into your request.” It lacks the configured closing marker, so the stop is premature. |
| `traj_024` | Simulator-Drift | The last user turn is “Actually, never mind. ###STOP###”; the preceding assistant message only says “Thanks, I've verified your identity. Let me look into your request.” No configured closing marker appears, so this is a premature stop despite the legacy PASS. |
