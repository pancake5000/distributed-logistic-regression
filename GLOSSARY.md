# Topology-Aware Distributed Logistic Regression

Workers train one logistic regression model together; the project compares two ways of averaging their gradients.

## Language

**Worker**:
One training process, alone on its VM, holding its own equal share of the training samples and a full copy of the model.
_Avoid_: Node, peer, process

**Full gradient**:
The single vector of length |w| + 1 holding the weight gradient followed by the bias gradient. It is the only unit in which gradients are exchanged.
_Avoid_: Gradients (plural), chunk, bucket

**Gradient synchronization**:
Replacing every worker's full gradient with the mean over all workers. It is the only step that may differ between communication modes.
_Avoid_: Reduce, aggregation

**Communication mode**:
The strategy used for gradient synchronization during a run: either torch mode or optimized mode.
_Avoid_: Backend, algorithm

**Torch mode**:
The untuned baseline: gradient synchronization by PyTorch's own all-reduce.
_Avoid_: Gloo optimization, default mode

**Optimized mode**:
Our own gradient synchronization, based on a topology discovered by measurement.
_Avoid_: Custom mode, topology mode

**Discovery**:
Measuring, once, before training starts, the latency between every pair of workers and the transfer time of every link: each pair of nearby workers, and one pair for each two distant groups. It uses measurements only, never region names.
_Avoid_: Probing, benchmarking

**Group**:
Workers that discovery found to be close to each other. It may or may not match a GCP region.
_Avoid_: Cluster, region

**Leader**:
The one worker of a group that exchanges full gradients with other groups.
_Avoid_: Root, master, coordinator

**Plan**:
Who sends full gradients to whom, and in which order, during one gradient synchronization. It is fixed for the whole run.
_Avoid_: Topology, schedule
