# Email draft — to the authors of `jdormit/opencode-tasks`

**To:** maintainers of https://github.com/jdormit/opencode-tasks
**Subject:** Fork proposal — declarative 7-dimensional regime, goal judge, model fallback and task spawning

Hello,

I have been using `opencode-tasks` as the scheduler for a long-running autonomous research agent on OpenCode 2. The core runner is reliable and I want to thank you for it. I ran into a set of limits that were rigid enough that I built a fork rather than patching around them, and I wanted to share the design with you in case any of it is useful upstream.

## What the fork adds

**1. A single declarative regime instead of several rigid task files.**
A task is expressed as one point in seven orthogonal dimensions:

- **T** (Trigger): cron expression;
- **G** (Guard): predicate that must be true at trigger time (e.g. "weekdays 18:10–07:45, weekends 24/24");
- **B** (Budget): maximum wall-clock duration, including `until_guard_closes`;
- **F** (Fallback): an ordered model list plus three constants;
- **J** (Judge): a goal engine with states `inactive | active | paused | achieved`;
- **L** (Loop): optional heartbeat, off by default;
- **S** (Spawn): orchestrator + idle children.

Concretely: what required two separate task files (a weeknight file and a weekend file) becomes one definition with three guard windows. There is no hidden 24-hour catch-up: the trigger is explicit.

**2. Three-constant model fallback.**
Instead of a single `model:` field, the frontmatter accepts an ordered list and `response_wait_sec`, `test_count`, `test_interval_sec`. The algorithm sweeps models in priority order, skips the one just tried, uses the first available model, and stops cleanly if none respond after all sweeps. No "primary" model — the ordered list is the policy. This matters because providers retire models on short notice and a single dead id kills the whole run.

**3. A goal judge in code, not in the prompt.**
The fork reproduces OpenCode 2's `/goal` semantics at the scheduler level: states, a configurable checkin watchdog with justification on idle, and artifact-based evaluation (the agent's own result JSON decides whether the goal is achieved, paused or still active). A goal is opt-in and configured in the markdown frontmatter.

**4. Task spawning.**
An orchestrator task can activate idle children at runtime, with a small state machine (`idle → running → completed/failed`). Children stay silent until activated.

**5. Two reliability fixes I found the hard way.**
- Continuity now comes from the native `/goal` judge (re-prompting the agent while the objective is unmet), not from a built-in loop. The loop remains an option, off by default; an early supervisor loop of my own caused a new agent to spawn every 60 seconds and was removed.
- `cleanupStaleRuns` now checks whether the PID is genuinely dead before marking a run stale. The original pattern (mark all `running` rows as failed on each tick) spawned a duplicate agent every 60 seconds against a shared teaching-lab GPU.

## Verification

 exercised locally end-to-end: `--status`, `--run-once`, `--exec-task`, guard evaluation, model fallback, goal judge, session mapping, and a supervisor that survives multiple timer cycles with exactly one active agent.

## Repository

The fork lives at https://github.com/kpihx-labs/opencode-tasks (mirror: GitLab `kpihx-labs/opencode/opencode-tasks`). I have not opened a pull request because the implementation was written from scratch and therefore has no common git history with your `main`. If you are interested, I am happy to restructure it as a proper PR against your history, or to send the individual modules as patches.

Would any of these be worth integrating upstream? I am especially interested in your view on the 7-dimensional expression — it is deliberately general, and I suspect it may be useful beyond my own use case.

Best regards,

Ivann Harold Kamdem Pouokam
KπX Labs
