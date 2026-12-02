# Arm

The algorithms of the library each say something about a sample: a detector says that it is far from the others, a drift detector that the level has moved, a guard that a limit is crossed, a classifier how surprised it is. Arming is putting them to work together. `Armor` takes an algorithm and hands it to `Orca`, which reads the opinions of all of them, gives one label to each sample and proposes what to do about it, and never changes your data.

That is why this section is a tab of its own and not a part of detection: the other tabs are the algorithms, and this one is where they are put together. Start from [Armor](armor.md) to arm one, and from [Orca](orca.md) to see what comes out.

## The map of Arm

Click a page to open it, or the job on the left (or the button at the top) to go back to the [map of the library](../index.md#the-library-folder-by-folder).

<object type="image/svg+xml" data="../assets/maps/protect.svg" style="width:100%"></object>

## Pages

- **[Orca](orca.md)** — the orchestrator: it connects the tools of the library with a graph, gives one label for each sample (`clean`, `limit`, `deviating`, `spike`, `regime`, `unknown`), proposes what to do about it, and never changes your data. It labels a stream, a series and a model; its Arbiter functions, `classify_segments` and `route_and_correct`, read all the opinions of the graph.
- **[Orca on finance](../finance/orca_finance.md)** — wrong prints and changes of volatility, measured against BOCPD alone.
- **[Orca on a robot](orca_robot.md)** — a joint velocity with a collision and a step, several channels, a safe command, a model that adapts.
- **[AdviceNode](advice.md)** — what to do about a verdict: replace a spike, tell a model to adapt on a regime, reject an order or command a safe velocity on a limit; it proposes and never applies.
- **[Adaptive engine](engine.md)** — follows a signal that drifts slowly, keeps updating what it considers normal and pulls the signal gently toward it, so that a slow drift is not mistaken for a glitch.
- **[Armor](armor.md)** — arms an algorithm: a detector, a classifier, a regressor or a limit goes into Orca, which reads it with the others.
